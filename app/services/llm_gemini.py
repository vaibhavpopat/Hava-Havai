"""Gemini (google-genai) LLM & Vision layer for Raahat's Hybrid Architecture:
  1. First-pass structured request parser (parse_request) on GEMINI_PARSER_MODEL
     (outputs canonical procedure_id, normalized_procedure, quoted_amount_inr, patient_age,
      state, district, is_opd_only, ration_card_type, occupation_group, has_ayushman_card,
      wants_crowdfunding, and structured medicines [{brand, generic_salt, dose}])
  2. Vision OCR extraction (extract_medical_document_gemini) on GEMINI_MODEL (low thinking)
  3. Stage-specific Structured Output reply generators (DualReply: voice_script <=320 chars + short-bullet whatsapp_text)
  4. Zero-bracket crowdfunding kit generation & sources.json-restricted live .gov.in Search Grounding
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
from app.engine.audit import PROCEDURES_DB
from app.engine.crowdfunding import (
    build_crowdfunding_fallback_draft,
    sanitize_crowdfunding_kit,
)
from app.engine.eligibility import (
    HOSPITALS_DB,
    SCHEMES_DB,
    get_crowdfunding_platform_names,
    get_handoff_links,
    get_live_search_disclaimer,
)
from app.engine.freshness import get_allowed_gov_source_domains
from app.engine.guardrails import (
    LANGUAGE_SCRIPT_INSTRUCTIONS,
    SYSTEM_GUARDRAIL,
    get_language_glossary,
)
from app.services.sarvam import (
    LANGUAGE_DISPLAY_NAMES,
    SUPPORTED_LANGS,
    clean_spoken_for_tts,
)

logger = logging.getLogger(__name__)


# ---------- PYDANTIC STRUCTURED OUTPUT SCHEMAS ----------


class ParsedMedicine(BaseModel):
    brand: Optional[str] = None
    generic_salt: Optional[str] = None
    dose: Optional[str] = None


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
    procedure_id: Optional[str] = None
    normalized_procedure: Optional[str] = None
    quoted_amount_inr: Optional[float] = None
    patient_age: Optional[int] = None
    state: Optional[str] = None
    district: Optional[str] = None
    is_opd_only: bool = False
    ration_card_type: Optional[Literal["BPL", "APL", "AAY"]] = None
    occupation_group: Optional[Literal["cooperative", "salaried_esic", "govt_defence", "construction"]] = None
    has_ration_card: Optional[bool] = None
    has_ayushman_card: Optional[bool] = None
    wants_crowdfunding: bool = False
    medicines: List[ParsedMedicine] = Field(default_factory=list)


class ExtractedMedicalDoc(BaseModel):
    readable: bool = True
    document_type: Literal["prescription", "quotation", "lab_report", "discharge_summary", "other"] = "other"
    is_opd_only: bool = False
    procedure_id: Optional[str] = None
    diagnosis_or_procedure: Optional[str] = None
    procedures: List[str] = Field(default_factory=list)
    quoted_amount_inr: Optional[float] = None
    medicines: List[ParsedMedicine] = Field(default_factory=list)
    hospital_or_city: Optional[str] = None
    state: Optional[str] = None
    district: Optional[str] = None
    patient_age: Optional[int] = None
    raw_summary_en: str = ""


class DualReply(BaseModel):
    voice_script: str = Field(
        description=(
            "Max 320 characters plain spoken text in the target language's native script. "
            "NO markdown, NO asterisks, NO bullets, NO URLs, NO emojis."
        )
    )
    whatsapp_text: str = Field(
        description=(
            "Clean WhatsApp message using short bullet points (max 5 bullets, 1-2 lines each) "
            "with *bold labels* and ZERO long walls of text."
        )
    )


class CrowdfundingDraft(BaseModel):
    campaign_title: str
    english_story: str
    whatsapp_share_text: str


# ---------- DYNAMIC CATALOG HELPERS (LOADED FROM data/*.json) ----------


def _format_procedure_catalog() -> str:
    return "\n".join(
        f"  - {p['id']}: {p.get('canonical_name') or p.get('name')}"
        for p in PROCEDURES_DB.get("procedures", [])
    )


def _format_scheme_names() -> str:
    return ", ".join(
        s.get("short_code") or s["name"] for s in SCHEMES_DB.get("schemes", [])
    )


def _format_state_scheme_codes() -> str:
    codes = [
        s.get("short_code") or s["name"]
        for s in SCHEMES_DB.get("schemes", [])
        if s.get("role") == "state_converged"
    ]
    return " / ".join(codes)


# ---------- INTERNAL CLIENT & TRANSIENT-ERROR FALLBACK HELPER ----------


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
    import time

    last_exc: Optional[Exception] = None
    seen: List[str] = []
    for model_name in models:
        if not model_name or model_name in seen:
            continue
        seen.append(model_name)
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                msg_upper = str(exc).upper()
                if attempt == 0 and ("503" in msg_upper or "UNAVAILABLE" in msg_upper):
                    logger.warning("Gemini model '%s' returned 503; retrying once in 1.5s...", model_name)
                    time.sleep(1.5)
                    continue
                if _is_transient_gemini_error(exc) or "404" in msg_upper or "NOT_FOUND" in msg_upper:
                    logger.warning("Gemini model '%s' failed (%s); trying next fallback model...", model_name, str(exc)[:140])
                    break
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


def _finalize_dual_reply(resp: Any) -> Dict[str, str]:
    if getattr(resp, "parsed", None) is not None and isinstance(resp.parsed, DualReply):
        parsed = resp.parsed
    else:
        parsed = DualReply.model_validate(_safe_json_loads(resp.text))

    voice_script = clean_spoken_for_tts(parsed.voice_script, max_chars=345)
    wa_text = (parsed.whatsapp_text or voice_script).strip()
    if not voice_script:
        voice_script = clean_spoken_for_tts(wa_text, max_chars=345)
    return {"voice_script": voice_script, "whatsapp_text": wa_text}


def _language_override_block(lang_code: str, previous_lang: Optional[str]) -> str:
    target_lang_name = LANGUAGE_DISPLAY_NAMES.get(lang_code, lang_code)
    switch_banner = (
        f"LANGUAGE SWITCH DETECTED: Prior turns were in {previous_lang}, "
        f"but the user has NOW switched to {lang_code} ({target_lang_name}). "
        if previous_lang and previous_lang != lang_code
        else ""
    )
    return (
        "FINAL MANDATORY LANGUAGE OVERRIDE (HIGHEST PRIORITY):\n"
        f"{switch_banner}IGNORE the language and script used in any earlier conversation turns above.\n"
        f'Write BOTH "voice_script" AND "whatsapp_text" EXCLUSIVELY in {lang_code} — {target_lang_name} — '
        "using its native script (keeping only medical/scheme proper nouns in English)."
    )


# ---------- 1. FIRST-PASS REQUEST PARSER (GEMINI_PARSER_MODEL) ----------


def _build_parser_system_instruction() -> str:
    return f"""You are the strict first-pass intent router and multilingual slot parser for "Raahat", an Indian healthcare cost-transparency & government scheme navigator.

Known catalog of government schemes: {_format_scheme_names()}
Known canonical procedure IDs (use EXACT procedure_id when the user's procedure/test clearly matches one, otherwise null):
{_format_procedure_catalog()}

Classify EVERY incoming user message into EXACTLY ONE intent:
1. "healthcare_navigation":
   - Starting or asking about hospital bills/quotations/estimates, medical procedures/diagnoses/scans, monthly/OPD prescription medicines or Jan Aushadhi/AMRIT prices, Indian government health schemes, empanelled hospitals, or medical crowdfunding.
2. "doc_followup":
   - Answering a pending intake question (check pending_slot in session_summary — e.g., user simply says "Maharashtra", "72", "Pune", "yes ration card"), OR asking a follow-up question referring to an active healthcare case/document in session_summary ("which hospitals?", "what questions to ask doctor?", "what documents needed?", "check medicines").
3. "medical_advice":
   - Asking for clinical diagnosis, treatment choices, whether surgery is needed, or starting/stopping/skipping/changing any prescribed medicine or dosage in ANY Indian language or English (e.g., "Should I stop taking Clopilet?", "dawai band kar du kya?", "Which tablet for chest pain?", "Is this surgery necessary?", "Do I have cancer?").
4. "greeting":
   - Pure greetings/thanks with no healthcare question ("hi", "hello", "namaste", "thanks").
5. "out_of_scope":
   - Anything NOT about a patient's medical costs, diagnosis clarity, medicine prices, health schemes, or medical crowdfunding — EVEN IF it mentions words like "hospital" or "doctor"!
   - Examples: "My brother needs a job in a hospital", "Doctor ki naukri chahiye", "Weather?", "Book cab", "Write code".
6. "unclear_or_gibberish":
   - Random keystrokes, keyboard mash, meaningless noise ("asdfg", "asdfg gibberish", "xxxx", "???").

LANGUAGE DETECTION RULES:
- Detect "language_code" strictly from the CURRENT user message (ignore prior session language if user switched):
  * "kn-IN" (Kannada), "gu-IN" (Gujarati), "mr-IN" (Marathi), "hi-IN" (Hindi / Hinglish), "en-IN" (English).
- Carefully distinguish Marathi ("mr-IN", e.g. आहे, माझ्या, पुण्यात, साठी, खर्च सांगितला, ळ) from Hindi ("hi-IN", e.g. है, मेरे, के लिए) even though both use Devanagari.
- AUDIO HINT: If "audio_stt_detected_lang" is provided (non-null) from Sarvam speech-to-text, strongly prefer it unless the transcript unmistakably uses a different supported language.
- If the message is just a bare number (like "72") or a bare state/city name answering pending_slot, preserve previous_lang from session_summary.
- If the message is pure English gibberish ("asdfg"), return "en-IN".

SLOT EXTRACTION RULES (EXTRACT ONLY FROM CURRENT MESSAGE):
- procedure_id: Exact canonical ID from the list above if matched, else null.
- normalized_procedure: Clean English medical procedure/diagnosis/scan name (normalize vernacular/colloquial Indian terms into standard English).
- quoted_amount_inr: Numeric INR float/int (convert spoken/regional lakhs & crores accurately, e.g., "2.5 lakh" / "अडीच लाख" / "ಎರಡೂವರೆ ಲಕ್ಷ" -> 250000).
- patient_age: Integer age in years (1..115) if stated.
- state & district: Normalize ANY Indian village, town, city, or district (in any script/spelling) to its canonical English Indian state name and district/city name (e.g., Hubli/Hubballi/ಹುಬ್ಬಳ್ಳಿ -> state="Karnataka", district="Hubli-Dharwad"; Pune/पुण्यात -> state="Maharashtra", district="Pune"; Ahmedabad/Amdavad/અમદાવાદ -> state="Gujarat", district="Ahmedabad").
- is_opd_only: true ONLY when the user is asking exclusively about routine monthly prescription pills, OPD tablets/inhalers/medicines, or pharmacy generic prices WITH NO surgery, hospitalization, admission, or inpatient hospital bill; otherwise false.
- ration_card_type: "BPL", "APL", or "AAY" if explicitly mentioned (e.g., "APL family" / "white ration card" -> "APL", "BPL" / "yellow ration card" -> "BPL", "Antyodaya" -> "AAY"); otherwise null.
- occupation_group: "cooperative" (co-operative society/SHG/Yeshasvini member), "salaried_esic" (ESIC insured/salaried factory/shop worker <=21k/mo), "govt_defence" (central govt/CGHS/ex-serviceman/ECHS), or "construction" (registered construction/BOCW worker); otherwise null.
- has_ration_card: true if user explicitly confirms having any ration card (BPL/APL/AAY/NFSA/Yellow/Orange/White); false if explicitly denied; otherwise null.
- has_ayushman_card: true if user explicitly confirms having an Ayushman/PM-JAY/state health card; false if explicitly denied; otherwise null.
- wants_crowdfunding: true ONLY if the user explicitly asks for crowdfunding/donations/fundraising/NGO help OR clearly expresses inability to afford treatment / financial distress ("paise nahi hai", "cannot afford", "help raise funds", etc.); otherwise false.
- medicines: List of structured objects {{"brand": str|null, "generic_salt": str|null, "dose": str|null}} for every medicine/implant mentioned, normalizing Indian brands to their canonical generic salt and exact unit dose (`mg`, `mcg`, `IU`, `ml` — e.g., "Atorva 20" -> {{"brand": "Atorva", "generic_salt": "Atorvastatin", "dose": "20mg"}}, "Telma 40" -> {{"brand": "Telma", "generic_salt": "Telmisartan", "dose": "40mg"}}).
- If pending_slot == "age" and the user writes just "72" or "75 saal", extract patient_age = 72 / 75 and classify as "doc_followup".
- If pending_slot == "state" and the user writes "Maharashtra" or "Pune", extract state = "Maharashtra" (and district = "Pune") and classify as "doc_followup".
- For out_of_scope, greeting, or unclear_or_gibberish, keep all clinical/financial slots null/empty and is_opd_only/wants_crowdfunding = false."""


def parse_request(
    *,
    user_text: str,
    session_summary: Dict[str, Any],
    settings: Settings,
    stt_lang_code: Optional[str] = None,
    has_image: bool = False,
) -> ParsedRequest:
    """First-pass structured parser receiving pending_slot, last 6 turns, and optional Sarvam STT lang hint."""
    clean_text = (user_text or "").strip()

    if has_image and not clean_text:
        fallback_lang = session_summary.get("previous_lang") or "hi-IN"
        if fallback_lang not in SUPPORTED_LANGS:
            fallback_lang = "hi-IN"
        return ParsedRequest(
            intent="healthcare_navigation",
            language_code=fallback_lang,  # type: ignore[arg-type]
        )

    client = _get_client(settings)
    stt_hint = stt_lang_code if (stt_lang_code in SUPPORTED_LANGS) else None
    payload = {
        "current_user_message": clean_text,
        "has_attached_image": has_image,
        "audio_stt_detected_lang": stt_hint,
        "session_summary": {
            "stage": session_summary.get("stage"),
            "pending_slot": session_summary.get("pending_slot"),
            "asked_slots": session_summary.get("asked_slots") or [],
            "has_uploaded_doc": bool(session_summary.get("has_doc")),
            "previous_lang": session_summary.get("previous_lang"),
            "known_slots": session_summary.get("known_slots") or {},
            "recent_history_last_6_turns": (session_summary.get("history") or [])[-12:],
        },
    }

    resp = _generate_with_model_fallback(
        client=client,
        models=[settings.gemini_parser_model, settings.gemini_model, settings.gemini_fallback_model],
        contents=json.dumps(payload, ensure_ascii=False),
        config=types.GenerateContentConfig(
            system_instruction=_build_parser_system_instruction(),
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

    # Only deterministic attachment safeguard: if user attached a medical photo with a short greeting caption
    if has_image and parsed.intent in {"greeting", "unclear_or_gibberish"}:
        parsed = parsed.model_copy(update={"intent": "healthcare_navigation"})

    logger.info(
        "Parsed request: intent=%s lang=%s proc_id=%s proc=%s quote=%s age=%s state=%s district=%s opd=%s rc=%s occ=%s cf=%s meds=%d",
        parsed.intent,
        parsed.language_code,
        parsed.procedure_id,
        parsed.normalized_procedure,
        parsed.quoted_amount_inr,
        parsed.patient_age,
        parsed.state,
        parsed.district,
        parsed.is_opd_only,
        parsed.ration_card_type,
        parsed.occupation_group,
        parsed.wants_crowdfunding,
        len(parsed.medicines),
    )
    return parsed


# ---------- 2. VISION OCR EXTRACTION (GEMINI_MODEL, low thinking) ----------


def _build_vision_ocr_prompt() -> str:
    return f"""You are reading an Indian medical prescription, diagnostic lab report, discharge summary, or hospital cost quotation photo.
Extract ONLY facts explicitly visible in the image. Never invent numbers or medicines.
- Convert INR total estimate to a clean numeric float (e.g., Rs. 2,80,000/- -> 280000).
- Set is_opd_only=true ONLY if this is purely an outpatient prescription of routine pills/tablets/inhalers with NO advised surgery, procedure, hospitalization, or inpatient cost quotation.
- If a diagnosis/procedure/scan matches one of these canonical IDs, set procedure_id accordingly (else null):
{_format_procedure_catalog()}
- Extract every prescribed medicine as {{"brand": str|null, "generic_salt": str|null, "dose": str|null}} with exact strength unit (mg, mcg, IU, ml).
- If a hospital city/address is visible, infer canonical Indian `state` and `district` (e.g., Hubli -> state="Karnataka", district="Hubli-Dharwad").
- Set readable=false if the image is too blurry, dark, or clearly not a medical document, and explain briefly in raw_summary_en."""


def extract_medical_document_gemini(
    img_bytes: bytes,
    mime_type: str,
    settings: Settings,
) -> Dict[str, Any]:
    """Extracts structured medical document JSON via GEMINI_MODEL (low thinking)."""
    client = _get_client(settings)
    resp = _generate_with_model_fallback(
        client=client,
        models=[settings.gemini_model, settings.gemini_fallback_model],
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type=mime_type or "image/jpeg"),
            _build_vision_ocr_prompt(),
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


# ---------- 3A. INTAKE STAGE REPLY (1 empathetic line + 1 slot question, ZERO schemes!) ----------


def generate_intake_reply(
    *,
    user_query: str,
    lang_code: str,
    previous_lang: Optional[str],
    known_slots: Dict[str, Any],
    next_slot_to_ask: Literal["state", "age"],
    disclaimer_shown: bool,
    settings: Settings,
) -> Dict[str, str]:
    """Generates a warm, ultra-concise intake turn asking ONLY ONE slot question with ZERO scheme dumps."""
    client = _get_client(settings)
    lang_instruction = LANGUAGE_SCRIPT_INSTRUCTIONS.get(
        lang_code, LANGUAGE_SCRIPT_INSTRUCTIONS["hi-IN"]
    )
    scheme_names = _format_scheme_names()

    slot_question_hint = (
        "Ask ONLY which Indian state the patient lives in (so we can check the exact right state & central schemes and nearby hospitals)."
        if next_slot_to_ask == "state"
        else "Ask ONLY the patient's age (e.g. under 60, 60-69, or 70+ — do NOT name any specific scheme yet!)."
    )

    disclaimer_rule = (
        "Include ONE ultra-short sentence (~8-12 words) stating Raahat helps with hospital costs and schemes, not medical advice."
        if not disclaimer_shown
        else "DO NOT include any medical-advice disclaimer (already shown earlier in this session)."
    )

    system_prompt = (
        'You are "Raahat", a calm, empathetic Indian healthcare navigation assistant in INTAKE mode. '
        "You MUST ask ONLY ONE short question right now before showing schemes or benchmarks. "
        f"STRICT PROHIBITION: Do NOT mention {scheme_names}, Ayushman Bharat, "
        "coverage caps, package rates, or helpline URLs during INTAKE. "
        "Return ONLY valid DualReply JSON (voice_script max 280 chars plain spoken text, whatsapp_text 2-3 short lines)."
    )

    user_prompt = f"""Target Language Code: {lang_code}
Target Script Rule: {lang_instruction}

TARGET_LANGUAGE_GLOSSARY:
{get_language_glossary(lang_code)}

DISCLAIMER_RULE:
{disclaimer_rule}

Known Patient Context So Far:
{json.dumps(known_slots, ensure_ascii=False)}

User's Latest Input:
{user_query}

TASK (INTAKE STAGE — STRICT):
1. Briefly acknowledge what the user just shared in 1 warm sentence (e.g., their father's procedure/quote or the state they just picked).
2. {slot_question_hint}
3. Ask ONLY that single question and invite them to tap a button below or reply by voice.
4. NEVER mention any specific government health scheme names, coverage amounts, or list schemes yet!
5. Keep voice_script under 280 characters (no markdown, no emojis, no URLs).
6. Keep whatsapp_text ultra-clean (2-3 short lines, bold key phrase, no walls of text).

{_language_override_block(lang_code, previous_lang)}"""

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
    return _finalize_dual_reply(resp)


# ---------- 3B. AUDIT STAGE REPLY (Max 5 short structured bullets + <320 char voice_script) ----------


def generate_audit_reply(
    *,
    user_query: str,
    lang_code: str,
    previous_lang: Optional[str],
    slots: Dict[str, Any],
    doc_data: Optional[Dict[str, Any]],
    audit_result: Dict[str, Any],
    eligibility_result: Dict[str, Any],
    history: List[Dict[str, str]],
    live_gov_notes: Optional[Dict[str, Any]],
    crowdfunding_kit: Optional[Dict[str, Any]],
    disclaimer_shown: bool,
    settings: Settings,
) -> Dict[str, str]:
    """Delivers the tailored cost audit & matched schemes (or OPD-only 3-channel medicine savings) in crisp bullets."""
    client = _get_client(settings)
    lang_instruction = LANGUAGE_SCRIPT_INSTRUCTIONS.get(
        lang_code, LANGUAGE_SCRIPT_INSTRUCTIONS["hi-IN"]
    )

    disclaimer_directive = (
        "SHOW_ONCE_FIRST_TURN: Include ONE ultra-short sentence stating Raahat helps with hospital costs and schemes, not medical advice."
        if not disclaimer_shown
        else "OMIT_DISCLAIMER: The disclaimer was ALREADY given earlier. DO NOT repeat 'not a doctor' or 'not medical advice' anywhere."
    )

    is_opd_only = bool(eligibility_result.get("is_opd_only") or audit_result.get("is_opd_only"))
    handoff = eligibility_result.get("handoff_links") or get_handoff_links()
    beneficiary_portal = str(handoff.get("beneficiary_portal", "")).replace("https://", "").rstrip("/")
    sarathi_wa = str(handoff.get("ayushman_sarathi_whatsapp", ""))
    state_scheme_codes = _format_state_scheme_codes()

    verified_facts = {
        "is_opd_only": is_opd_only,
        "patient_slots": slots,
        "uploaded_document": doc_data,
        "deterministic_cost_audit": audit_result,
        "deterministic_scheme_eligibility": eligibility_result,
        "crowdfunding_kit_generated": bool(crowdfunding_kit),
        "live_gov_search_notes": live_gov_notes,
    }

    if is_opd_only:
        formatting_rules = """FORMATTING RULES (OPD PRESCRIPTION ONLY — ZERO INPATIENT HOSPITAL SCHEMES):
1. "voice_script": MAX 310 CHARACTERS plain speech in native script (ZERO markdown/bullets/emojis/URLs). Share exact Jan Aushadhi / AMRIT / NPPA savings for the matched medicines and advise confirming exact salt & strength with the doctor/pharmacist.
2. "whatsapp_text": AT MOST 5 SHORT BULLETS (*Bold Labels:*).
   - STRICT PROHIBITION: Do NOT pitch inpatient PM-JAY, MJPJAY, AB-ArK, or hospital admission schemes for OPD pills!
   - List each matched medicine's exact salt & strength with Jan Aushadhi MRP vs branded MRP (and AMRIT Pharmacy / NPPA cap when applicable).
   - Include Jan Aushadhi Sugam app / toll-free `1800-180-8080` and 1 short line advising to confirm exact salt & strength with a licensed pharmacist or doctor before switching brands."""
    else:
        formatting_rules = f"""FORMATTING RULES (STRICT — NO WALLS OF TEXT):
1. "voice_script": MAX 310 CHARACTERS (plain natural speech in native script, ZERO markdown, ZERO bullets, ZERO emojis, ZERO URLs). Summarize the cost verdict + top 1-2 eligible schemes (or funding waterfall if >₹5L) from VERIFIED_FACTS warmly.
2. "whatsapp_text": Clean WhatsApp format using AT MOST 5 SHORT BULLET POINTS (each bullet 1-2 short lines max, starting with a *Bold Label:*). ZERO long paragraphs!
   - Bullet 1 (*Rate Check:*): Quoted cost vs indicative government package range from VERIFIED_FACTS (mention NPPA implant caps or govt-reserved/double-billing protection if present in VERIFIED_FACTS).
   - Bullet 2 (*Best Free Cover:*): Highlight matched schemes from VERIFIED_FACTS.deterministic_scheme_eligibility.eligible_schemes (senior 70+ universal cover, state scheme such as {state_scheme_codes}, APL co-pay/referral rules if APL, Section 41AA charity beds if Maharashtra). If `funding_waterfall` is present, show the 3-step waterfall (Primary Cover -> RAN/CMRF at Govt/RCC -> Remaining Gap). If `conditional_tier_c_check` is present, include that single brief check without dumping unrelated occupational schemes.
   - Bullet 3 (*Documents:*): Exact short doc list taken from matched schemes' `required_docs`.
   - Bullet 4 (*Next Step:*): Mention Ayushman Mitra desk + official portal (`{beneficiary_portal}` / WhatsApp `{sarathi_wa}`). If `live_gov_search_notes` is present, transparently note it was freshly checked from official `.gov.in` sources.
   - Do NOT ask again for State or Age (already collected!). Do NOT dump all doctor questions or full hospital list here (user has action buttons right below)."""

    user_prompt = f"""Target Language Code: {lang_code}
Target Script Rule: {lang_instruction}

TARGET_LANGUAGE_GLOSSARY:
{get_language_glossary(lang_code)}

DISCLAIMER_DIRECTIVE:
{disclaimer_directive}

Recent Conversation History (context ONLY):
{json.dumps(history[-12:], ensure_ascii=False)}

Current User Input:
{user_query}

VERIFIED_FACTS (GROUND TRUTH — NEVER INVENT NUMBERS OR SCHEMES):
{json.dumps(verified_facts, ensure_ascii=False)}

{formatting_rules}

{_language_override_block(lang_code, previous_lang)}"""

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
    return _finalize_dual_reply(resp)


# ---------- 3C. FOLLOW-UP STAGE REPLY (Focused ONLY on requested action / question) ----------


def generate_followup_reply(
    *,
    user_query: str,
    action_type: Optional[str],
    lang_code: str,
    previous_lang: Optional[str],
    slots: Dict[str, Any],
    audit_result: Optional[Dict[str, Any]],
    eligibility_result: Optional[Dict[str, Any]],
    history: List[Dict[str, str]],
    crowdfunding_kit: Optional[Dict[str, Any]],
    settings: Settings,
    playbooks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """Answers ONLY the follow-up action or question without re-dumping Turn 1 schemes or re-asking slots."""
    client = _get_client(settings)
    lang_instruction = LANGUAGE_SCRIPT_INSTRUCTIONS.get(
        lang_code, LANGUAGE_SCRIPT_INSTRUCTIONS["hi-IN"]
    )
    is_opd_only = bool(
        (eligibility_result or {}).get("is_opd_only")
        or (audit_result or {}).get("is_opd_only")
        or slots.get("is_opd_only")
    )
    handoff = (eligibility_result or {}).get("handoff_links") or get_handoff_links()
    hospitals_dir = str(
        handoff.get("hospitals_directory") or HOSPITALS_DB["metadata"]["source_url"]
    ).replace("https://", "").rstrip("/")
    ja_portal = str(handoff.get("janaushadhi_portal") or "https://pmbi.co.in/").replace("https://", "").rstrip("/")

    doctor_q_instruction = (
        "FOCUS EXCLUSIVELY ON SAFE OPD PHARMACIST / DOCTOR QUESTIONS: "
        "Give ONLY 3 concise, polite questions the patient can ask their doctor or pharmacist about switching to "
        "exact-salt, exact-strength Jan Aushadhi or AMRIT generic equivalents (mentioning the matched medicines if any). "
        "STRICT PROHIBITION: Do NOT mention inpatient PM-JAY/hospital admission schemes or re-ask age/state."
        if is_opd_only
        else (
            "FOCUS EXCLUSIVELY ON DOCTOR / BILLING DESK QUESTIONS & DOUBLE-BILLING PROTECTION: "
            "Give 3-4 concise, polite, practical questions from VERIFIED_CONTEXT.audit_result.doctor_questions "
            "AND explicitly add 1 short bullet highlighting key items from VERIFIED_CONTEXT.audit_result.package_inclusions "
            "that hospitals CANNOT double-bill separately (e.g., bed, OT, surgeon/anaesthetist fees, routine labs/meds) plus NPPA implant caps if present. "
            "DO NOT re-dump scheme summaries, DO NOT re-ask age or state, DO NOT repeat any medical-advice disclaimer."
        )
    )

    action_focus_map = {
        "doctor_questions": doctor_q_instruction,
        "hospitals": (
            "FOCUS EXCLUSIVELY ON NEARBY EMPANELLED, GOVT & RCC HOSPITALS: "
            "List ONLY the matched hospitals from VERIFIED_CONTEXT.eligibility_result.nearby_hospitals "
            "(name, facility_type like Government / Regional Cancer Centre / Charitable Trust, district, and explicitly tag "
            "'AMRIT Pharmacy' and/or 'Jan Aushadhi' where has_amrit_pharmacy / has_jan_aushadhi is true) plus 1 short line "
            f"on visiting their Ayushman Mitra desk / {hospitals_dir}. "
            "DO NOT re-dump all schemes, DO NOT re-ask age or state."
        ),
        "doc_checklist": (
            "FOCUS EXCLUSIVELY ON REQUIRED DOCUMENTS CHECKLIST: "
            "List ONLY the exact `required_docs` for the patient's matched schemes from VERIFIED_CONTEXT.eligibility_result.eligible_schemes "
            "(grouped concisely by scheme or deduplicated in <= 4 short bullets). "
            "Include 1 brief privacy reminder: carry originals/photocopies to the Ayushman Mitra desk — NEVER send Aadhaar or ID numbers in WhatsApp chat. "
            "DO NOT ask for Aadhaar/ration numbers, DO NOT re-dump cost rates or re-ask age/state."
        ),
        "refusal_playbook": (
            "FOCUS EXCLUSIVELY ON HOSPITAL REFUSAL COUNTER-SCRIPT & ESCALATION (FROM VERIFIED_CONTEXT.playbooks): "
            "Using ONLY VERIFIED_CONTEXT.playbooks, output at most 5 concise bold-labeled bullets covering: "
            "1) *What to Say at Desk:* polite, firm counter-script from `what_to_say_at_desk`; "
            "2) *Immediate Steps:* 2 key rights/steps (written denial slip / itemized receipt); "
            "3) *Escalation Helplines:* exact state SHA helpline + National `14555` (and Maharashtra Charity Commissioner `1800-222-270` if applicable); "
            "4) *Ready Grievance Message:* concise copy-ready complaint from `grievance_template` using actual hospital/city/procedure. "
            "STRICT RULE: ZERO square-bracket placeholders like [Hospital] or [Name]! Translate cleanly into the target language."
        ),
        "jan_aushadhi_finder": (
            "FOCUS EXCLUSIVELY ON FINDING JAN AUSHADHI & AMRIT STORES: "
            "Give concise, actionable steps in <= 4 bullets: "
            f"1) Download the *Jan Aushadhi Sugam* mobile app or visit `{ja_portal}` to locate the nearest PMBJP Kendra; "
            "2) Call the toll-free Jan Aushadhi helpline *1800-180-8080* for store locator & stock help; "
            "3) Mention nearest district/government hospital *AMRIT Pharmacy* counter (up to 50% off MRP even on private prescriptions, naming any nearby_hospitals with has_amrit_pharmacy/has_jan_aushadhi if available); "
            "4) Remind to confirm exact salt & strength with the pharmacist. "
            "STRICT PROHIBITION: Do NOT pitch inpatient PM-JAY or hospital admission schemes!"
        ),
        "medicines": (
            "FOCUS EXCLUSIVELY ON MEDICINE / JAN AUSHADHI / AMRIT / NPPA SAVINGS: "
            "If VERIFIED_CONTEXT.audit_result.matched_medicines has items, list their generic salt & exact strength with Jan Aushadhi MRP, AMRIT eligibility, or NPPA ceiling vs branded price, plus 1 line advising doctor/pharmacist confirmation. "
            "If matched_medicines is empty, warmly invite the user to send a photo of their prescription or speak/type the medicine names so Raahat can check generic prices. "
            "DO NOT re-dump hospital schemes or re-ask age/state."
        ),
    }

    focus_instruction = action_focus_map.get(
        action_type or "",
        (
            "ANSWER ONLY THE USER'S SPECIFIC FOLLOW-UP QUESTION using VERIFIED_CONTEXT. "
            "DO NOT re-dump Turn 1's full scheme list, DO NOT re-ask already filled slots (State/Age), "
            "and DO NOT repeat any medical-advice disclaimer."
        ),
    )

    verified_context = {
        "is_opd_only": is_opd_only,
        "patient_slots": slots,
        "audit_result": audit_result,
        "eligibility_result": eligibility_result,
        "crowdfunding_kit": crowdfunding_kit,
        "playbooks": playbooks,
    }

    user_prompt = f"""Target Language Code: {lang_code}
Target Script Rule: {lang_instruction}

TARGET_LANGUAGE_GLOSSARY:
{get_language_glossary(lang_code)}

DISCLAIMER_DIRECTIVE:
OMIT_DISCLAIMER (already shown earlier in this session — never repeat "not a doctor / not medical advice").

FOLLOW_UP_FOCUS (STRICT):
{focus_instruction}

Recent Conversation History (last 6 turns):
{json.dumps(history[-12:], ensure_ascii=False)}

User's Follow-Up Input:
{user_query}

VERIFIED_CONTEXT:
{json.dumps(verified_context, ensure_ascii=False)}

FORMATTING RULES (STRICT):
- "voice_script": MAX 310 CHARACTERS, natural spoken native script, ZERO markdown/bullets/emojis/URLs.
- "whatsapp_text": Max 5 short bullet points (1-2 lines each, *Bold Labels*), ZERO walls of text.

{_language_override_block(lang_code, previous_lang)}"""

    resp = _generate_with_model_fallback(
        client=client,
        models=[settings.gemini_model, settings.gemini_fallback_model],
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_GUARDRAIL,
            response_mime_type="application/json",
            response_schema=DualReply,
            temperature=0.2,
            thinking_config=_low_thinking_config(192),
        ),
    )
    pair = _finalize_dual_reply(resp)
    if action_type == "refusal_playbook":
        from app.engine.crowdfunding import sanitize_crowdfunding_text
        pair["whatsapp_text"] = sanitize_crowdfunding_text(
            pair["whatsapp_text"], slots=slots, audit_result=audit_result
        )
        pair["voice_script"] = clean_spoken_for_tts(
            sanitize_crowdfunding_text(pair["voice_script"], slots=slots, audit_result=audit_result),
            max_chars=345,
        )
    return pair


# ---------- 4. HARD-GATED NON-NAVIGATION REPLY (ZERO DOC / ZERO SCHEMES / ZERO PM-JAY) ----------


def generate_non_navigation_reply(
    *,
    intent: str,
    user_query: str,
    lang_code: str,
    settings: Settings,
) -> Dict[str, str]:
    """Generates clean 1-2 sentence replies for out_of_scope, greeting, unclear_or_gibberish, or medical_advice.
    Receives ZERO session documents and ZERO government scheme data so scheme details never leak."""
    client = _get_client(settings)
    lang_instruction = LANGUAGE_SCRIPT_INSTRUCTIONS.get(
        lang_code, LANGUAGE_SCRIPT_INSTRUCTIONS["hi-IN"]
    )
    scheme_names = _format_scheme_names()

    intent_rules = {
        "out_of_scope": (
            "The user's request is OUT OF SCOPE for Raahat (e.g., asking about a hospital job, weather, travel). "
            "Reply warmly in 1-2 short sentences directly addressing what the user actually asked "
            "(politely explain Raahat cannot help with that topic, and only helps families understand hospital bills, medicine prices, and health coverage schemes). "
            f"STRICT PROHIBITION: Do NOT mention {scheme_names}, Ayushman Bharat, ₹5 lakh, helpline phone numbers, or government portal links."
        ),
        "greeting": (
            "The user sent a greeting or thank-you. Reply warmly in 1-2 short sentences welcoming them to Raahat "
            "and inviting them to send a hospital estimate/prescription photo or a short voice note. "
            f"STRICT PROHIBITION: Do NOT dump {scheme_names}, coverage figures, or helpline URLs."
        ),
        "unclear_or_gibberish": (
            "The user's message was unclear, random characters, or garbled audio. "
            "Politely let them know in 1-2 short sentences that you couldn't understand the message, "
            "and invite them to send a clear question, short voice note, or photo of a hospital bill/prescription. "
            f"STRICT PROHIBITION: Do NOT mention {scheme_names}, Ayushman, ₹5 lakh, or helpline links."
        ),
        "medical_advice": (
            "The user asked for clinical, diagnostic, treatment, or medicine/dosage advice. "
            "1) Politely decline giving medical or dosage advice and clarify only a qualified doctor can advise on starting, stopping, or changing medicines or treatment. "
            "2) Suggest EXACTLY 2 short, practical bullet-point questions they can ask their doctor. "
            f"STRICT PROHIBITION: Do NOT dump {scheme_names}, Ayushman Bharat, ₹5 lakh coverage, or scheme lists."
        ),
    }

    system_prompt = (
        'You are "Raahat", a warm, polite Indian healthcare navigation assistant. '
        "Never give medical advice. Return ONLY valid DualReply JSON. "
        'Keep "voice_script" under 300 characters (plain speech, no markdown/emojis/URLs) and "whatsapp_text" super brief (max 3 short bullets/lines).'
    )

    user_prompt = f"""Intent: {intent}
Target Language Code: {lang_code}
Target Script Rule: {lang_instruction}

RULE FOR THIS INTENT:
{intent_rules[intent]}

User Message:
{user_query}

{_language_override_block(lang_code, None)}"""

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
    return _finalize_dual_reply(resp)


# ---------- 5. ZERO-BRACKET CROWDFUNDING KIT & LIVE .GOV.IN SEARCH GROUNDING ----------


def generate_crowdfunding_kit_gemini(
    *,
    user_story: str,
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
    settings: Settings,
) -> Dict[str, Any]:
    """Converts a family's vernacular story + hospital estimate into a ready-to-paste English fundraiser pack with ZERO [brackets]."""
    fallback = build_crowdfunding_fallback_draft(doc_data, slots, audit_result)
    platforms_text = ", ".join(get_crowdfunding_platform_names()) or "verified medical crowdfunding platforms"
    try:
        client = _get_client(settings)
        prompt = f"""Turn this Indian family's spoken medical situation and verified document details into a compassionate, transparent, factual English crowdfunding draft ready for {platforms_text}.
STRICT RULE: NEVER use square-bracket placeholders like [Patient Name], [Hospital], or [Campaign Link]. If a patient's name or exact hospital name is unknown, write natural phrases like "our family member" or "a hospital in <city>" so the text is immediately ready to publish.
- campaign_title: Compelling 8-12 word English headline (zero square brackets)
- english_story: Empathetic 120-160 word English fundraiser story clearly stating the procedure, estimated cost, city/hospital, and why public support is needed (zero square brackets).
- whatsapp_share_text: Short, heartfelt WhatsApp forward message (< 350 chars) ending naturally without square brackets.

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
        merged = {
            **fallback,
            "campaign_title": parsed.get("campaign_title") or fallback["campaign_title"],
            "english_story": parsed.get("english_story") or fallback["english_story"],
            "whatsapp_share_text": parsed.get("whatsapp_share_text") or fallback["whatsapp_share_text"],
        }
        return sanitize_crowdfunding_kit(merged, doc_data=doc_data, slots=slots, audit_result=audit_result)
    except Exception as exc:
        logger.warning("Gemini crowdfunding draft failed; using deterministic template: %s", exc)
        return fallback


def search_live_gov_policy_gemini(
    user_query: str,
    state: Optional[str],
    settings: Settings,
    *,
    reason: str = "non_focus_state",
) -> Optional[Dict[str, Any]]:
    """Layer 3 freshness / KB-miss fallback strictly scoped to official base_domain entries in data/sources.json."""
    try:
        client = _get_client(settings)
        state_clause = f" in {state}" if state else ""
        allowed_domains = get_allowed_gov_source_domains()
        domains_clause = " OR ".join(f"site:{d}" for d in allowed_domains)
        prompt = (
            f"Search ONLY official Indian government & statutory healthcare portals "
            f"({domains_clause}) "
            f"for verified healthcare scheme, package-rate, or medicine-cap information relevant to: "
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
            "reason": reason,
            "allowed_domains": allowed_domains,
            "disclaimer": get_live_search_disclaimer(),
            "summary": summary,
        }
    except Exception as exc:
        logger.warning("Live government policy search fallback skipped (reason=%s): %s", reason, exc)
        return None
