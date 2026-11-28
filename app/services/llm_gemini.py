"""Gemini (google-genai) LLM & Vision layer for Raahat's Hybrid Architecture:
  1. First-pass structured request parser (parse_request) on GEMINI_PARSER_MODEL (gemini-3.5-flash-lite -> GEMINI_MODEL fallback)
  2. Vision OCR extraction (extract_medical_document_gemini) on GEMINI_MODEL (gemini-4-hydrogen, low thinking)
  3. Grounded healthcare reply generation (generate_healthcare_reply) on GEMINI_MODEL (low thinking)
  4. Hard-gated non-navigation reply generation (generate_non_navigation_reply) with zero scheme/doc leakage
  5. Crowdfunding kit generation & optional live .gov.in Search Grounding
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.config import Settings
from app.engine.crowdfunding import build_crowdfunding_fallback_draft
from app.engine.guardrails import (
    LANGUAGE_SCRIPT_INSTRUCTIONS,
    SYSTEM_GUARDRAIL,
    detect_medical_advice_request,
    get_language_glossary,
)
from app.services.sarvam import (
    LANGUAGE_DISPLAY_NAMES,
    SUPPORTED_LANGS,
    clean_spoken_for_tts,
    detect_script_language,
)

logger = logging.getLogger(__name__)


# ---------- PYDANTIC STRUCTURED OUTPUT SCHEMAS ----------


class ParsedRequest(BaseModel):
    intent: Literal[
        "healthcare_navigation",
        "doc_followup",
        "medical_advice",
        "greeting",
        "out_of_scope",
        "unclear_or_gibberish",
    ]
    language_code: Literal["hi-IN", "kn-IN", "mr-IN", "gu-IN", "en-IN"]
    normalized_procedure: Optional[str] = None
    quoted_amount_inr: Optional[float] = None
    patient_age: Optional[int] = None
    state: Optional[str] = None
    district: Optional[str] = None
    medicines: List[str] = Field(default_factory=list)


class ExtractedMedicalDoc(BaseModel):
    readable: bool = True
    document_type: Literal["prescription", "quotation", "lab_report", "discharge_summary", "other"] = "other"
    diagnosis_or_procedure: Optional[str] = None
    procedures: List[str] = Field(default_factory=list)
    quoted_amount_inr: Optional[float] = None
    medicines: List[str] = Field(default_factory=list)
    hospital_or_city: Optional[str] = None
    patient_age: Optional[int] = None
    raw_summary_en: str = ""


class DualReply(BaseModel):
    spoken_reply: str
    whatsapp_text: str


class CrowdfundingDraft(BaseModel):
    campaign_title: str
    english_story: str
    whatsapp_share_text: str


# ---------- INTERNAL CLIENT & TRANSIENT-ERROR RETRY HELPER ----------


def _get_client(settings: Settings) -> genai.Client:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env")
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=18000),
    )


def _is_transient_gemini_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__} {exc}".upper()
    return any(
        code in msg
        for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "TIMEOUT", "TIMED OUT")
    )


def _generate_with_model_fallback(
    *,
    client: genai.Client,
    models: List[str],
    contents: Any,
    config: types.GenerateContentConfig,
) -> Any:
    last_exc: Optional[Exception] = None
    seen: List[str] = []
    for model_name in models:
        if not model_name or model_name in seen:
            continue
        seen.append(model_name)
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            if _is_transient_gemini_error(exc) or "404" in str(exc) or "NOT_FOUND" in str(exc):
                logger.warning("Gemini model '%s' failed (%s); trying next fallback model...", model_name, str(exc)[:140])
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _low_thinking_config(budget: int = 256) -> types.ThinkingConfig:
    return types.ThinkingConfig(thinking_budget=budget)


def _safe_json_loads(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


# ---------- 1. FIRST-PASS REQUEST PARSER (GEMINI_PARSER_MODEL) ----------


PARSER_SYSTEM_INSTRUCTION = """You are the strict first-pass intent router and multilingual slot parser for "Raahat", an Indian healthcare cost-transparency & government scheme navigator.

Classify EVERY incoming user message into EXACTLY ONE intent:
1. "healthcare_navigation":
   - Checking hospital bills/quotations/estimates, asking about a medical procedure/diagnosis in simple terms, medicine/Jan Aushadhi costs, Indian government health schemes (PM-JAY, Ayushman Bharat, Ayushman Vay Vandana 70+, AB-ArK, MJPJAY, PMJAY-MA, RAN), empanelled hospitals, required documents, or medical crowdfunding (Milaap/Ketto).
2. "doc_followup":
   - Follow-up questions or profile answers referring to an active medical case/uploaded document in the session summary (e.g., providing patient age/city/ration card, asking "which hospitals near Hubli?", "what docs do we need?", "explain the medicines", or tapping a quick-reply button about schemes/hospitals).
3. "medical_advice":
   - Asking for clinical diagnosis, treatment choices, whether surgery is needed, or starting/stopping/changing prescribed medicines or dosages (e.g., "Should I stop taking Clopilet?", "Which tablet should I take for chest pain?", "Is surgery necessary?").
4. "greeting":
   - Pure greetings, pleasantries, or thank-you messages with no question ("hi", "hello", "namaste", "thanks", "ok").
5. "out_of_scope":
   - Anything NOT about a patient's medical costs, diagnosis clarity, medicine prices, health schemes, or medical crowdfunding — EVEN IF it mentions words like "hospital", "doctor", or "clinic"!
   - Examples of out_of_scope: "My brother needs a job in a hospital", "Doctor ki naukri chahiye", "What is the weather?", "Book a train ticket", "Write code", "Who won the cricket match?".
6. "unclear_or_gibberish":
   - Random keystrokes, keyboard mash, meaningless fragments, or unintelligible noise ("asdfg", "asdfg gibberish", "xxxx", "???").

LANGUAGE DETECTION RULES (CRITICAL):
- Detect "language_code" strictly from the CURRENT user message (ignore any prior session language if the user switched!):
  * "kn-IN" for Kannada (native Kannada script OR Romanized Kannada)
  * "gu-IN" for Gujarati (native Gujarati script OR Romanized Gujarati)
  * "mr-IN" for Marathi (Marathi Devanagari like आहे/माझे/माझ्या/मध्ये/सांगितला/ळ OR Romanized Marathi)
  * "hi-IN" for Hindi (Hindi Devanagari OR Romanized Hinglish)
  * "en-IN" for English
- If the message is completely empty or pure gibberish ("asdfg") with no clear Indian language, use "en-IN" (or session's previous language if non-Latin).

SLOT EXTRACTION RULES:
- Normalize medical procedures into clean English names when mentioned (e.g., "angioplasty" -> "Coronary Angioplasty", "motiyabind" -> "Cataract Surgery", "dialysis" -> "Hemodialysis", "bypass" -> "CABG").
- Convert Indian lakh/crore numbers to numeric INR (e.g., "2.8 lakh" -> 280000, "2.5 lakh" -> 250000, "18 lakhs" -> 1800000).
- Extract patient_age (integer), state (e.g., "Karnataka", "Maharashtra", "Gujarat"), district/city (e.g., "Hubli", "Pune", "Nagpur", "Ahmedabad"), and medicines list ONLY if explicitly mentioned in the message.
- For out_of_scope, greeting, or unclear_or_gibberish, keep clinical/financial slots null/empty."""


def parse_request(
    *,
    user_text: str,
    session_summary: Dict[str, Any],
    settings: Settings,
    stt_lang_code: Optional[str] = None,
    has_image: bool = False,
) -> ParsedRequest:
    """First-pass structured intent, language, and slot parser on GEMINI_PARSER_MODEL."""
    clean_text = (user_text or "").strip()

    # Fast path: image uploaded with zero caption text -> definitely healthcare_navigation
    if has_image and not clean_text:
        fallback_lang = session_summary.get("previous_lang") or "hi-IN"
        if fallback_lang not in SUPPORTED_LANGS:
            fallback_lang = "hi-IN"
        return ParsedRequest(
            intent="healthcare_navigation",
            language_code=fallback_lang,  # type: ignore[arg-type]
        )

    client = _get_client(settings)
    payload = {
        "current_user_message": clean_text,
        "has_attached_image": has_image,
        "audio_stt_detected_lang": stt_lang_code,
        "minimal_session_summary": {
            "has_active_medical_case": bool(session_summary.get("has_active_case")),
            "has_uploaded_doc": bool(session_summary.get("has_doc")),
            "active_procedure": session_summary.get("active_procedure"),
            "previous_lang": session_summary.get("previous_lang"),
            "known_slots": session_summary.get("known_slots") or {},
        },
    }

    resp = _generate_with_model_fallback(
        client=client,
        models=[settings.gemini_parser_model, settings.gemini_model, settings.gemini_fallback_model],
        contents=json.dumps(payload, ensure_ascii=False),
        config=types.GenerateContentConfig(
            system_instruction=PARSER_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=ParsedRequest,
            temperature=0.0,
            thinking_config=_low_thinking_config(128),
        ),
    )

    if getattr(resp, "parsed", None) is not None and isinstance(resp.parsed, ParsedRequest):
        parsed = resp.parsed
    else:
        parsed = ParsedRequest.model_validate(_safe_json_loads(resp.text))

    # Reconcile language_code with unambiguous script / STT certainty
    final_lang = parsed.language_code
    if stt_lang_code and stt_lang_code in SUPPORTED_LANGS:
        final_lang = stt_lang_code  # type: ignore[assignment]
    else:
        script_hint = detect_script_language(clean_text)
        if script_hint in {"kn-IN", "gu-IN"}:
            final_lang = script_hint  # type: ignore[assignment]
        elif script_hint == "mr-IN" and "ळ" in clean_text:
            final_lang = "mr-IN"

    # Safety net: explicit clinical/dosage pattern always classifies as medical_advice
    final_intent = parsed.intent
    if detect_medical_advice_request(clean_text) and final_intent not in {"out_of_scope", "unclear_or_gibberish"}:
        final_intent = "medical_advice"

    # Image uploaded alongside a greeting/empty-ish query still triggers document reading
    if has_image and final_intent in {"greeting", "unclear_or_gibberish"}:
        final_intent = "healthcare_navigation"

    if final_lang != parsed.language_code or final_intent != parsed.intent:
        parsed = parsed.model_copy(update={"language_code": final_lang, "intent": final_intent})

    logger.info(
        "Parsed request: intent=%s lang=%s proc=%s quote=%s age=%s state=%s district=%s",
        parsed.intent,
        parsed.language_code,
        parsed.normalized_procedure,
        parsed.quoted_amount_inr,
        parsed.patient_age,
        parsed.state,
        parsed.district,
    )
    return parsed


# ---------- 2. VISION OCR EXTRACTION (GEMINI_MODEL, low thinking) ----------


VISION_OCR_PROMPT = """You are reading an Indian medical prescription, diagnostic lab report, discharge summary, or hospital cost quotation photo.
Extract ONLY facts explicitly visible in the image. Never invent numbers or medicines.
- Convert INR total estimate to a clean numeric float (e.g., Rs. 2,80,000/- -> 280000).
- Set readable=false if the image is too blurry, dark, or clearly not a medical document, and explain briefly in raw_summary_en."""


def extract_medical_document_gemini(
    img_bytes: bytes,
    mime_type: str,
    settings: Settings,
) -> Dict[str, Any]:
    """Extracts structured medical document JSON via GEMINI_MODEL (gemini-4-hydrogen, low thinking)."""
    client = _get_client(settings)
    resp = _generate_with_model_fallback(
        client=client,
        models=[settings.gemini_model, settings.gemini_fallback_model],
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type=mime_type or "image/jpeg"),
            VISION_OCR_PROMPT,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractedMedicalDoc,
            temperature=0.1,
            thinking_config=_low_thinking_config(256),
        ),
    )
    if getattr(resp, "parsed", None) is not None and isinstance(resp.parsed, ExtractedMedicalDoc):
        return resp.parsed.model_dump()
    return ExtractedMedicalDoc.model_validate(_safe_json_loads(resp.text)).model_dump()


# ---------- 3. GROUNDED HEALTHCARE REPLY (healthcare_navigation / doc_followup ONLY) ----------


def generate_healthcare_reply(
    *,
    user_query: str,
    lang_code: str,
    doc_data: Optional[Dict[str, Any]],
    audit_result: Dict[str, Any],
    eligibility_result: Dict[str, Any],
    history: List[Dict[str, str]],
    live_gov_notes: Optional[Dict[str, Any]],
    crowdfunding_kit: Optional[Dict[str, Any]],
    disclaimer_shown: bool,
    previous_lang: Optional[str],
    settings: Settings,
) -> Dict[str, str]:
    """Generates strictly grounded native-script voice (<400 chars) + WhatsApp text via GEMINI_MODEL."""
    client = _get_client(settings)
    lang_instruction = LANGUAGE_SCRIPT_INSTRUCTIONS.get(
        lang_code, LANGUAGE_SCRIPT_INSTRUCTIONS["hi-IN"]
    )
    target_lang_name = LANGUAGE_DISPLAY_NAMES.get(lang_code, lang_code)
    switch_banner = (
        f"LANGUAGE SWITCH DETECTED: Prior turns were in {previous_lang}, "
        f"but the user has NOW switched to {lang_code} ({target_lang_name}). "
        if previous_lang and previous_lang != lang_code
        else ""
    )

    if not disclaimer_shown:
        disclaimer_directive = (
            "SHOW_ONCE_FIRST_TURN: This is the user's first healthcare turn in the session. "
            "Include ONE brief, warm, natural sentence (~10-14 words) in the user's language stating that "
            "Raahat helps with hospital costs and government schemes, not medical advice."
        )
    else:
        disclaimer_directive = (
            "OMIT_DISCLAIMER: The disclaimer was ALREADY given earlier in this session. "
            "DO NOT repeat 'I am not a doctor', 'not medical advice', 'do not give medical advice', "
            "or any disclaimer line in EITHER spoken_reply OR whatsapp_text. Answer directly and naturally."
        )

    verified_facts = {
        "uploaded_document": doc_data,
        "deterministic_cost_audit": audit_result,
        "deterministic_scheme_eligibility": eligibility_result,
        "crowdfunding_kit_generated": bool(crowdfunding_kit),
        "live_gov_search_notes": live_gov_notes,
        "disclaimer_already_shown_in_session": disclaimer_shown,
    }

    user_prompt = f"""Target Language Code: {lang_code}
Target Script Rule: {lang_instruction}

TARGET_LANGUAGE_GLOSSARY (FOLLOW STRICTLY FOR {lang_code}):
{get_language_glossary(lang_code)}

DISCLAIMER_DIRECTIVE (MUST FOLLOW STRICTLY):
{disclaimer_directive}

Recent Conversation Turns (context ONLY — ignore their language if different from {lang_code}):
{json.dumps(history[-4:], ensure_ascii=False)}

Current User Message:
{user_query}

VERIFIED_FACTS (GROUND TRUTH — NEVER INVENT NUMBERS OR SCHEMES OUTSIDE THIS JSON):
{json.dumps(verified_facts, ensure_ascii=False)}

Instructions:
- Follow DISCLAIMER_DIRECTIVE strictly in BOTH "spoken_reply" and "whatsapp_text".
- Even when OMIT_DISCLAIMER is active, never give clinical/treatment/dosage advice.
- If uploaded_document has readable=false, politely ask for a clearer, well-lit photo of the prescription or hospital estimate.
- Mention exact verified PM-JAY package ranges or Jan Aushadhi generic prices ONLY when matched in VERIFIED_FACTS.
- If Ayushman Vay Vandana (70+) is matched, highlight warmly that ALL 70+ citizens qualify for ₹5 lakh free cashless cover regardless of income (only Aadhaar eKYC needed).
- Mention 1-2 nearby empanelled hospitals if present in VERIFIED_FACTS.
- Keep "spoken_reply" CONCISE: TARGET 320-380 CHARACTERS (STRICT MAX 400 CHARACTERS), natural to speak aloud (no markdown, no asterisks, no URLs), in the user's native script so the WhatsApp voice note stays well under 512 KB.
- Make "whatsapp_text" crisp and structured with 2-3 specific anti-scam questions to ask the doctor/billing desk and official links (under 1100 characters, in the user's native script).

FINAL MANDATORY LANGUAGE OVERRIDE (HIGHEST PRIORITY):
{switch_banner}IGNORE the language and script used in any earlier conversation turns above.
You MUST write BOTH "spoken_reply" AND "whatsapp_text" EXCLUSIVELY in {lang_code} — {target_lang_name} — using its native script (keeping only medical/scheme names like Angioplasty, Stent, PM-JAY, Ayushman in English). Never reply in a previous turn's language."""

    resp = _generate_with_model_fallback(
        client=client,
        models=[settings.gemini_model, settings.gemini_fallback_model],
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_GUARDRAIL,
            response_mime_type="application/json",
            response_schema=DualReply,
            temperature=0.25,
            thinking_config=_low_thinking_config(256),
        ),
    )

    if getattr(resp, "parsed", None) is not None and isinstance(resp.parsed, DualReply):
        parsed = resp.parsed
    else:
        parsed = DualReply.model_validate(_safe_json_loads(resp.text))

    spoken = clean_spoken_for_tts(parsed.spoken_reply, max_chars=400)
    wa_text = (parsed.whatsapp_text or spoken).strip()
    if not spoken:
        spoken = clean_spoken_for_tts(wa_text, max_chars=400)
    return {"spoken_reply": spoken, "whatsapp_text": wa_text}


# ---------- 4. HARD-GATED NON-NAVIGATION REPLY (ZERO DOC / ZERO SCHEMES / ZERO PM-JAY) ----------


def generate_non_navigation_reply(
    *,
    intent: str,
    user_query: str,
    lang_code: str,
    settings: Settings,
) -> Dict[str, str]:
    """Generates clean 1-2 sentence replies for out_of_scope, greeting, unclear_or_gibberish, or medical_advice.
    Receives ZERO session documents and ZERO government scheme data so PM-JAY/Ayushman never leaks."""
    client = _get_client(settings)
    lang_instruction = LANGUAGE_SCRIPT_INSTRUCTIONS.get(
        lang_code, LANGUAGE_SCRIPT_INSTRUCTIONS["hi-IN"]
    )
    target_lang_name = LANGUAGE_DISPLAY_NAMES.get(lang_code, lang_code)

    intent_rules = {
        "out_of_scope": (
            "The user's request is OUT OF SCOPE for Raahat (for example, asking about a hospital job, weather, travel, etc.). "
            "Reply warmly and naturally in 1-2 short sentences directly addressing what the user actually asked "
            "(e.g., politely explain Raahat cannot help with hospital jobs / that topic, and can only help families understand hospital bills, medicine prices, and health coverage schemes). "
            "STRICT PROHIBITION: Do NOT mention PM-JAY, Ayushman Bharat, Ayushman Vay Vandana, ₹5 lakh, helpline phone numbers, or government portal links."
        ),
        "greeting": (
            "The user sent a greeting or thank-you. Reply warmly in 1-2 concise sentences welcoming them to Raahat "
            "and letting them know they can send a photo of a prescription/hospital bill or a voice note to check fair costs and health coverage options. "
            "STRICT PROHIBITION: Do NOT dump PM-JAY rates, ₹5 lakh figures, or helpline URLs."
        ),
        "unclear_or_gibberish": (
            "The user's message was unclear, random characters, or garbled audio. "
            "Politely let them know in 1-2 short sentences that you couldn't understand the message, "
            "and invite them to send a clear question, short voice note, or photo of a hospital bill/prescription. "
            "STRICT PROHIBITION: Do NOT mention PM-JAY, Ayushman, ₹5 lakh, or helpline links."
        ),
        "medical_advice": (
            "The user asked for clinical, diagnostic, treatment, or medicine/dosage advice. "
            "1) Politely decline giving medical or dosage advice and clarify that only a qualified doctor can advise on starting, stopping, or changing medicines or treatment. "
            "2) Suggest EXACTLY 2 specific, practical questions they can ask their doctor about their concern. "
            "STRICT PROHIBITION: Do NOT dump PM-JAY rates, Ayushman Bharat, ₹5 lakh coverage, or scheme lists unless the user explicitly asked about costs/schemes."
        ),
    }

    system_prompt = (
        'You are "Raahat", a warm, polite Indian healthcare navigation assistant. '
        "Never give medical advice. Return ONLY valid JSON matching the DualReply schema. "
        'Keep "spoken_reply" under 320 characters (no markdown, no asterisks, no URLs) and "whatsapp_text" clean and brief.'
    )

    user_prompt = f"""Intent: {intent}
Target Language Code: {lang_code}
Target Script Rule: {lang_instruction}

RULE FOR THIS INTENT:
{intent_rules[intent]}

User Message:
{user_query}

FINAL MANDATORY LANGUAGE OVERRIDE:
Write BOTH "spoken_reply" AND "whatsapp_text" EXCLUSIVELY in {lang_code} — {target_lang_name} — using its native script."""

    resp = _generate_with_model_fallback(
        client=client,
        models=[settings.gemini_model, settings.gemini_fallback_model],
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=DualReply,
            temperature=0.2,
            thinking_config=_low_thinking_config(128),
        ),
    )

    if getattr(resp, "parsed", None) is not None and isinstance(resp.parsed, DualReply):
        parsed = resp.parsed
    else:
        parsed = DualReply.model_validate(_safe_json_loads(resp.text))

    spoken = clean_spoken_for_tts(parsed.spoken_reply, max_chars=360)
    wa_text = (parsed.whatsapp_text or spoken).strip()
    if not spoken:
        spoken = clean_spoken_for_tts(wa_text, max_chars=360)
    return {"spoken_reply": spoken, "whatsapp_text": wa_text}


# ---------- 5. CROWDFUNDING KIT & LIVE .GOV.IN SEARCH GROUNDING ----------


def generate_crowdfunding_kit_gemini(
    *,
    user_story: str,
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
    settings: Settings,
) -> Dict[str, Any]:
    """Converts a family's vernacular story + hospital estimate into an English Milaap/Ketto pack."""
    fallback = build_crowdfunding_fallback_draft(doc_data, slots, audit_result)
    try:
        client = _get_client(settings)
        prompt = f"""Turn this Indian family's spoken medical situation and verified document details into a compassionate, transparent, factual English crowdfunding draft ready for Milaap, Ketto, or ImpactGuru.
Do NOT invent patient names or fake facts—use placeholders like [Patient Name] where unknown.
- campaign_title: Compelling 8-12 word English headline
- english_story: Empathetic 120-160 word English fundraiser story clearly stating the procedure, estimated cost, hospital/city, and why public support is needed.
- whatsapp_share_text: Short, heartfelt WhatsApp forward message (< 350 chars) with [Campaign Link] placeholder.

Family's Spoken Context: {user_story}
Document Data: {json.dumps(doc_data, ensure_ascii=False)}
Profile Slots: {json.dumps(slots, ensure_ascii=False)}
Cost Audit: {json.dumps({"procedure": (audit_result.get("matched_procedure") or {}).get("name"), "quoted_amount_inr": audit_result.get("quoted_amount_inr")}, ensure_ascii=False)}"""

        resp = _generate_with_model_fallback(
            client=client,
            models=[settings.gemini_model, settings.gemini_fallback_model],
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CrowdfundingDraft,
                temperature=0.35,
                thinking_config=_low_thinking_config(128),
            ),
        )
        parsed = (
            resp.parsed.model_dump()
            if getattr(resp, "parsed", None) is not None and isinstance(resp.parsed, CrowdfundingDraft)
            else _safe_json_loads(resp.text)
        )
        return {
            **fallback,
            "campaign_title": parsed.get("campaign_title") or fallback["campaign_title"],
            "english_story": parsed.get("english_story") or fallback["english_story"],
            "whatsapp_share_text": parsed.get("whatsapp_share_text") or fallback["whatsapp_share_text"],
        }
    except Exception as exc:
        logger.warning("Gemini crowdfunding draft failed; using deterministic template: %s", exc)
        return fallback


def search_live_gov_policy_gemini(
    user_query: str,
    state: Optional[str],
    settings: Settings,
) -> Optional[Dict[str, Any]]:
    """Layer 3 freshness fallback: live Google Search grounding strictly scoped to Indian govt health portals."""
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
        resp = _generate_with_model_fallback(
            client=client,
            models=[settings.gemini_model, settings.gemini_fallback_model],
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.1,
                thinking_config=_low_thinking_config(128),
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
