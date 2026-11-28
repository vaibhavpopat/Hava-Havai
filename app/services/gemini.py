from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from app.config import Settings
from app.engine.crowdfunding import build_crowdfunding_fallback_draft
from app.engine.guardrails import (
    LANGUAGE_SCRIPT_INSTRUCTIONS,
    SYSTEM_GUARDRAIL,
    detect_medical_advice_request,
)

logger = logging.getLogger(__name__)

VISION_PROMPT = """You are reading an Indian medical prescription, diagnostic lab report, discharge summary, or hospital cost quotation.
Extract ONLY what is explicitly visible in the image. Do not guess or invent numbers.
Return ONLY valid JSON with these exact keys:
{
  "readable": true,
  "document_type": "prescription | quotation | lab_report | discharge_summary | other",
  "diagnosis_or_procedure": "short plain English name or null",
  "procedures": ["list of procedures/surgeries mentioned, empty if none"],
  "quoted_amount_inr": 250000,
  "medicines": ["list of medicine brand or salt names written"],
  "hospital_or_city": "hospital name and/or city if visible, else null",
  "patient_age": null,
  "raw_summary_en": "1-2 sentence neutral factual summary of what the document says"
}
If the image is completely blurry, dark, or not a medical document, set "readable": false and explain briefly in "raw_summary_en".
Use null (not string "null") when a field is absent."""

SLOT_EXTRACT_PROMPT = """Extract any patient profile details explicitly mentioned in the user message below.
Return ONLY valid JSON with keys (use null if not mentioned):
{
  "patient_age": integer_or_null,
  "state": "Karnataka | Maharashtra | Gujarat | Other Indian State name or null",
  "district": "city or district name or null",
  "has_ration_card": true_or_false_or_null,
  "has_ayushman_card": true_or_false_or_null,
  "asking_about_unknown_or_new_policy": true_or_false
}"""


def _get_client(settings: Settings) -> genai.Client:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env")
    return genai.Client(api_key=settings.gemini_api_key)


def _safe_json_loads(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    return json.loads(text)


def extract_medical_document(
    img_bytes: bytes,
    mime_type: str,
    settings: Settings,
) -> Dict[str, Any]:
    """Parses prescription, lab report, or hospital quotation photo into structured JSON."""
    client = _get_client(settings)
    resp = client.models.generate_content(
        model=settings.gemini_model,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type=mime_type or "image/jpeg"),
            VISION_PROMPT,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    return _safe_json_loads(resp.text)


def extract_user_slots_llm(user_query: str, settings: Settings) -> Dict[str, Any]:
    """Uses Gemini to parse multilingual age, state/district, ration card, and new-policy intent."""
    if not user_query or len(user_query.strip()) < 3:
        return {}
    try:
        client = _get_client(settings)
        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=f"{SLOT_EXTRACT_PROMPT}\n\nUser Message: {user_query}",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        return _safe_json_loads(resp.text)
    except Exception as exc:
        logger.warning("LLM slot extraction failed, using heuristic slots only: %s", exc)
        return {}


def search_live_gov_policy(user_query: str, state: Optional[str], settings: Settings) -> Optional[Dict[str, Any]]:
    """Layer 3 freshness fallback: live Google Search grounding strictly focused on Indian govt health portals."""
    try:
        client = _get_client(settings)
        state_clause = f" in {state}" if state else ""
        prompt = (
            f"Search official Indian central and state government healthcare portals "
            f"(site:gov.in OR site:nic.in OR myscheme.gov.in OR nha.gov.in OR pib.gov.in) "
            f"for recent or state-specific government medical scheme information relevant to: "
            f"'{user_query}'{state_clause}. "
            "Summarize ONLY verified official facts in 3 concise bullet points and include the official URL(s). "
            "Do not give medical advice."
        )
        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.1,
            ),
        )
        summary = (resp.text or "").strip()
        if not summary:
            return None
        return {
            "source_type": "LIVE_GOV_SEARCH_FALLBACK",
            "disclaimer": "Pulled from a recent official government web search (not yet in our pre-verified local DB).",
            "summary": summary,
        }
    except Exception as exc:
        logger.warning("Live government policy search fallback skipped: %s", exc)
        return None


def generate_grounded_reply(
    *,
    user_query: str,
    lang_code: str,
    doc_data: Optional[Dict[str, Any]],
    audit_result: Dict[str, Any],
    eligibility_result: Dict[str, Any],
    history: List[Dict[str, str]],
    live_gov_notes: Optional[Dict[str, Any]],
    crowdfunding_kit: Optional[Dict[str, Any]],
    settings: Settings,
) -> Dict[str, str]:
    """Generates paired spoken_reply (TTS-ready native script) and whatsapp_text (structured summary)."""
    client = _get_client(settings)
    is_med_advice = detect_medical_advice_request(user_query)
    lang_instruction = LANGUAGE_SCRIPT_INSTRUCTIONS.get(
        lang_code, LANGUAGE_SCRIPT_INSTRUCTIONS["hi-IN"]
    )

    verified_facts = {
        "uploaded_document": doc_data,
        "deterministic_cost_audit": audit_result,
        "deterministic_scheme_eligibility": eligibility_result,
        "crowdfunding_kit_generated": bool(crowdfunding_kit),
        "live_gov_search_notes": live_gov_notes,
        "medical_advice_warning_triggered": is_med_advice,
    }

    prompt = f"""Target Language Code: {lang_code}
Target Script Rule: {lang_instruction}

Recent Conversation Turns:
{json.dumps(history[-4:], ensure_ascii=False)}

Current User Message:
{user_query}

VERIFIED_FACTS (GROUND TRUTH — DO NOT INVENT NUMBERS BEYOND THIS):
{json.dumps(verified_facts, ensure_ascii=False)}

Instructions:
- If medical_advice_warning_triggered is true, clearly state first that you cannot give medical or dosage advice and only a doctor can decide treatment, then help with plain-language info, cost benchmarks, schemes, and doctor questions.
- If uploaded_document has readable=false, politely ask for a clearer, well-lit photo of the prescription or hospital estimate.
- Mention exact verified PM-JAY benchmark ranges or Jan Aushadhi savings when matched.
- If Ayushman Vay Vandana (70+) is matched, emphasize it warmly—most families don't know 70+ seniors get ₹5L free regardless of income!
- If live_gov_search_notes is present, explicitly mention that the extra policy detail comes from a newly fetched government notice.
- If crowdfunding_kit_generated is true, let them know their ready-to-use English Milaap/Ketto fundraiser draft is included below.
- Return ONLY JSON with keys "spoken_reply" and "whatsapp_text"."""

    resp = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_GUARDRAIL,
            response_mime_type="application/json",
            temperature=0.25,
        ),
    )

    try:
        parsed = _safe_json_loads(resp.text)
        spoken = (parsed.get("spoken_reply") or "").strip()
        wa_text = (parsed.get("whatsapp_text") or spoken).strip()
        if not spoken:
            spoken = wa_text[:450]
        return {"spoken_reply": spoken, "whatsapp_text": wa_text}
    except Exception:
        fallback_text = (resp.text or "").strip()
        return {"spoken_reply": fallback_text[:450], "whatsapp_text": fallback_text}


def generate_crowdfunding_kit(
    *,
    user_story: str,
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
    settings: Settings,
) -> Dict[str, Any]:
    """Converts a family's vernacular spoken story + hospital estimate into an English crowdfunding pack."""
    fallback = build_crowdfunding_fallback_draft(doc_data, slots, audit_result)
    try:
        client = _get_client(settings)
        prompt = f"""Turn this Indian family's spoken medical situation and verified document details into a compassionate, transparent, factual English crowdfunding draft ready for Milaap, Ketto, or ImpactGuru.
Do NOT invent patient names or fake facts—use placeholders like [Patient Name] where unknown.
Return ONLY valid JSON:
{{
  "campaign_title": "Compelling 8-12 word English headline",
  "english_story": "Empathetic 120-160 word English fundraiser story clearly stating the diagnosis/procedure, estimated cost, hospital/city, and why public support is needed.",
  "whatsapp_share_text": "Short, heartfelt WhatsApp forward message (< 350 chars) with [Campaign Link] placeholder."
}}

Family's Spoken Context: {user_story}
Document Data: {json.dumps(doc_data, ensure_ascii=False)}
Profile Slots: {json.dumps(slots, ensure_ascii=False)}
Cost Audit: {json.dumps({"procedure": (audit_result.get("matched_procedure") or {}).get("name"), "quoted_amount_inr": audit_result.get("quoted_amount_inr")}, ensure_ascii=False)}"""

        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.35,
            ),
        )
        parsed = _safe_json_loads(resp.text)
        return {
            **fallback,
            "campaign_title": parsed.get("campaign_title") or fallback["campaign_title"],
            "english_story": parsed.get("english_story") or fallback["english_story"],
            "whatsapp_share_text": parsed.get("whatsapp_share_text") or fallback["whatsapp_share_text"],
        }
    except Exception as exc:
        logger.warning("LLM crowdfunding draft failed; using deterministic template: %s", exc)
        return fallback
