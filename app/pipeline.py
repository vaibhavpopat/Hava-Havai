"""Raahat Hybrid Conversational & Desk-Ready Pipeline:
  - Voice I/O: Sarvam AI (saaras:v4 STT + bulbul:v4-flash TTS on EVERY turn)
  - First-pass Conversational Router & Slot Parser: Gemini Structured Outputs
    with explicit `response_mode` (direct_conversation | collect_missing_context |
    run_or_update_audit | medical_advice | out_of_scope | greeting | unclear_or_gibberish)
  - Strict response_mode routing: NEVER hijacks direct user questions/challenges with
    canned audit templates or /card/ re-dumps
  - Deterministic hospital verification against data/hospitals.json (zero fabricated empanelment)
  - Provenance TTL Freshness Engine + Stale-While-Revalidate / KB-miss Live Official Search Fallback
  - Non-destructive SQLite session memory
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import Settings
from app.engine.audit import audit_medical_context
from app.engine.crowdfunding import should_generate_crowdfunding_kit
from app.engine.eligibility import (
    evaluate_eligibility,
    get_compact_policy_facts,
    get_crowdfunding_platform_names,
    get_focus_states,
    get_handoff_links,
    infer_location_from_coords,
    resolve_indian_pincode,
    verify_hospital_in_kb,
)
from app.engine.freshness import check_freshness
from app.engine.playbooks import PLAYBOOKS_DB, render_playbook
from app.engine.retriever import retrieve_conversational_kb_context
from app.engine.ui_copy import (
    get_action_buttons,
    get_location_request_copy,
    get_photo_nudge,
    get_reset_copy,
    get_section_header,
    get_slot_buttons,
    get_start_prompt_copy,
    get_welcome_buttons,
    get_welcome_copy,
)
from app.services.llm_gemini import (
    extract_medical_document_gemini,
    generate_audit_reply,
    generate_conversational_reply,
    generate_crowdfunding_kit_gemini,
    generate_followup_reply,
    generate_intake_reply,
    generate_non_navigation_reply,
    is_gemini_rate_limit_error,
    is_gemini_transient_error,
    parse_request,
    search_live_gov_policy_gemini,
    translate_welcome_kit_gemini,
)
from app.services.sarvam import SUPPORTED_LANGS, get_speaker_for_lang
from app.storage.card_codec import encode_card_token
from app.storage.sessions import SessionStore

logger = logging.getLogger(__name__)

# Derived declaratively from data/schemes.json
FOCUS_STATES = get_focus_states()

# True deterministic config constants (KEEP_IN_CONFIG)
RESET_COMMANDS = {"reset", "/reset", "restart", "clear", "new case"}
NON_NAV_MODES = {"medical_advice", "out_of_scope", "greeting", "unclear_or_gibberish"}
CORE_INTAKE_SLOTS = ("state", "age")
ACTION_TOPIC_MAP: Dict[str, str] = {
    "hospitals": "nearby_hospitals",
    "doc_checklist": "documents_checklist",
    "refusal_playbook": "hospital_refusal_playbook",
    "doctor_questions": "doctor_billing_questions",
    "jan_aushadhi_finder": "jan_aushadhi_stores",
    "medicines": "generic_medicines",
}
_PINCODE_COMPACT_RE = re.compile(r"\b([1-9]\d{5})\b")
_PINCODE_SPACED_RE = re.compile(r"\b([1-9]\d{2})\s+(\d{3})\b")
_PURE_PINCODE_RE = re.compile(r"^\s*([1-9]\d{2})\s?(\d{3})\s*$")

# Exact QR / onboarding trigger strings -> target language
QR_WELCOME_TRIGGER_LANGS: Dict[str, str] = {
    "hi raahat": "en-IN",
    "hello raahat": "en-IN",
    "hey raahat": "en-IN",
    "start raahat": "en-IN",
    "namaste raahat": "en-IN",
    "namaste raahat तुम मेरी कैसे मदद कर सकते हो": "hi-IN",
    "namaskar raahat": "en-IN",
    "नमस्ते राहत": "hi-IN",
    "नमस्कार राहत": "mr-IN",
    "ಹಲೋ ರಾಹತ್": "kn-IN",
    "ನಮಸ್ಕಾರ ರಾಹತ್": "kn-IN",
    "નમસ્તે રાહત": "gu-IN",
}


def _normalize_trigger(text: str) -> str:
    cleaned = re.sub(r"[!?.,।\"']+", " ", (text or "").strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_indian_pincode(text: Optional[str]) -> Optional[str]:
    raw = (text or "").strip()
    if not raw:
        return None
    m = _PINCODE_COMPACT_RE.search(raw)
    if m:
        return m.group(1)
    m2 = _PINCODE_SPACED_RE.search(raw)
    if m2:
        return f"{m2.group(1)}{m2.group(2)}"
    return None


def _has_specific_location(slots: Dict[str, Any], doc_data: Optional[Dict[str, Any]]) -> bool:
    if slots.get("lat") is not None and slots.get("lng") is not None:
        return True
    if slots.get("pincode"):
        return True
    if slots.get("district") or (doc_data or {}).get("district"):
        return True
    return False


def _build_session_memory(
    *,
    slots: Dict[str, Any],
    completed_actions: List[str],
    covered_topics: List[str],
    audit_delivered: bool,
    pending_action: Optional[str],
    case_notes: Optional[List[str]] = None,
    inactivity_hours: float = 0.0,
    recent_case_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    compact_slots = {
        k: v
        for k, v in slots.items()
        if v is not None and v != "" and v != [] and k != "pending_action"
    }
    mem: Dict[str, Any] = {
        "known_slots": compact_slots,
        "completed_actions": list(completed_actions),
        "covered_topics": list(covered_topics),
        "case_notes": list(case_notes or []),
        "audit_delivered": bool(audit_delivered),
        "pending_action": pending_action,
    }
    if inactivity_hours >= 8.0 and compact_slots:
        mem["long_gap_hours"] = round(inactivity_hours, 1)
    if recent_case_labels:
        mem["parked_recent_cases"] = list(recent_case_labels)[:3]
    return mem


def _parse_deterministic_button(button_id: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Parses deterministic MCQ button IDs:
    - 'slot:state:Maharashtra' -> ('slot', 'state', 'Maharashtra')
    - 'slot:age:70+'           -> ('slot', 'age', '70+')
    - 'action:doctor_questions'-> ('action', 'doctor_questions', None)
    - 'start:bill_audit'       -> ('start', 'bill_audit', None)
    """
    if not button_id:
        return None, None, None
    parts = button_id.strip().split(":", 2)
    if len(parts) == 3 and parts[0] == "slot":
        return "slot", parts[1], parts[2]
    if len(parts) >= 2 and parts[0] in {"action", "start"}:
        return parts[0], parts[1], None
    return None, None, None


def _intake_mcq_for_slot(slot_name: str, lang_code: str, prompt_text: str) -> Optional[Dict[str, Any]]:
    buttons = get_slot_buttons(slot_name, lang_code)
    if not buttons:
        return None
    return {"prompt": prompt_text, "buttons": buttons, "embed_body": True}


def _action_mcq(
    lang_code: str,
    *,
    is_opd_only: bool = False,
    exclude_action: Optional[str] = None,
    completed_actions: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Voice-first UX policy: suppress post-audit / post-reply suggestion buttons
    (Nearby Hospitals, Docs Needed, Hospital Refused?, Doctor Questions, Find Store).
    Interactive buttons are reserved for Welcome onboarding starters and direct
    closed questions (e.g., Age <70 / 70+); follow-ups are invited naturally via voice."""
    return None


_CAPABILITY_ASK_RE = re.compile(
    r"(how\s+can\s+you\s+help|what\s+can\s+you\s+do|what\s+do\s+you\s+do|how\s+do\s+you\s+help|"
    r"what\s+all\s+(can|do)\s+you|tell\s+me\s+about\s+(yourself|raahat|rahat)|who\s+are\s+you|"
    r"क्या\s+मदद|कैसे\s+मदद|क्या\s+कर\s+सकते|तुम्ही\s+कशी\s+मदत|काय\s+करू\s+शकता|"
    r"ಹೇಗೆ\s+ಸಹಾಯ|ಏನು\s+ಮಾಡಬಲ್ಲಿರಿ|કેવી\s+રીતે\s+મદદ|શું\s+મદદ|"
    r"எப்படி\s+உதவ|ఎలా\s+సహాయం|কিভাবে\s+সাহায্য|എങ്ങനെ\s+സഹായി)",
    re.IGNORECASE,
)

_THANKS_ONLY_RE = re.compile(
    r"^\s*(thanks?|thank\s+you|thx|ok|okay|dhanyava?d|shukriya|धन्यवाद|शुक्रिया|आभार|ಧನ್ಯವಾದ|આભાર|bye|goodbye)[!.\s]*$",
    re.IGNORECASE,
)


def build_welcome_turn(
    *,
    phone: str,
    lang_code: Optional[str],
    store: SessionStore,
    settings: Settings,
    trigger_text: str = "request_welcome",
    previous_lang: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds the dedicated warm WELCOME onboarding bundle (voice note + welcome text + 3 WELCOME_BUTTONS).
    Completely bypasses audit.py, eligibility.py, and schemes.json so zero PM-JAY/scheme text leaks.
    """
    active_lang = lang_code if (lang_code in SUPPORTED_LANGS) else "en-IN"
    welcome_copy = get_welcome_copy(active_lang)
    if active_lang not in {"en-IN", "hi-IN", "mr-IN", "kn-IN", "gu-IN"}:
        welcome_copy = translate_welcome_kit_gemini(get_welcome_copy("en-IN"), active_lang, settings)
    welcome_buttons = get_welcome_buttons(active_lang)

    session = store.get_session(phone)
    updated_history = list(session.get("history") or [])
    if trigger_text:
        updated_history.append({"role": "user", "text": trigger_text[:200]})
    updated_history.append({"role": "assistant", "text": welcome_copy["whatsapp_text"][:400]})
    store.save_session(
        phone,
        stage="WELCOME",
        lang_code=active_lang,
        pending_slot=None,
        update_pending_slot=True,
        pending_action=None,
        update_pending_action=True,
        history=updated_history,
    )

    return {
        "stage": "WELCOME",
        "response_mode": "welcome",
        "intent": "welcome",
        "parsed": None,
        "lang_code": active_lang,
        "previous_lang": previous_lang or session.get("lang") or active_lang,
        "tts_speaker": get_speaker_for_lang(active_lang, settings),
        "slots": session.get("slots") or {},
        "asked_slots": list(session.get("asked_slots") or []),
        "pending_slot": None,
        "pending_action": None,
        "completed_actions": list(session.get("completed_actions") or []),
        "covered_topics": list(session.get("covered_topics") or []),
        "disclaimer_shown_before_turn": bool(session.get("disclaimer_shown", False)),
        "disclaimer_shown": bool(session.get("disclaimer_shown", False)),
        "voice_script": welcome_copy["voice_script"],
        "spoken_reply": welcome_copy["voice_script"],
        "whatsapp_text": welcome_copy["whatsapp_text"],
        "location_request": None,
        "interactive_mcq": {
            "prompt": welcome_copy["whatsapp_text"],
            "buttons": welcome_buttons,
            "embed_body": True,
        },
        "card_token": None,
        "card_url": None,
        "document": None,
        "audit": None,
        "eligibility": None,
        "crowdfunding_kit": None,
        "live_gov_notes": None,
    }


def _build_rendered_playbooks(
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Optional[Dict[str, Any]],
    eligibility_result: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Renders hospital-refusal playbooks honestly using verified hospital status and ZERO [brackets]."""
    state_name = (eligibility_result or {}).get("resolved_profile", {}).get("state") or slots.get("state")
    district = (eligibility_result or {}).get("resolved_profile", {}).get("district") or slots.get("district")

    raw_hosp = slots.get("hospital_name") or (doc_data or {}).get("hospital_or_city")
    hv = verify_hospital_in_kb(raw_hosp, state=state_name, district=district)
    verified_hosp_name = hv.get("hospital_name")
    hospital_verified = bool(hv.get("hospital_verified"))

    procedure_name = (
        ((audit_result or {}).get("matched_procedure") or {}).get("name")
        or slots.get("procedure")
        or (doc_data or {}).get("diagnosis_or_procedure")
    )
    schemes = (eligibility_result or {}).get("eligible_schemes") or []
    scheme_name = schemes[0]["name"] if schemes else None

    ids_to_render = ["cashless_refusal", "extra_cash_demand"]
    if (state_name or "").strip().lower() == "maharashtra":
        ids_to_render.append("charity_bed_refusal")

    rendered: List[Dict[str, Any]] = []
    for pbid in ids_to_render:
        pb = render_playbook(
            pbid,
            hospital_name=verified_hosp_name,
            hospital_verified=hospital_verified,
            city_or_district=district or state_name,
            state_name=state_name,
            procedure_name=procedure_name,
            scheme_name=scheme_name,
        )
        if pb:
            rendered.append(pb)
    return rendered


def _build_kb_facts(
    slots: Dict[str, Any],
    eligibility_result: Optional[Dict[str, Any]],
    hospital_verification: Dict[str, Any],
) -> Dict[str, Any]:
    resolved_state = (
        (eligibility_result or {}).get("resolved_profile", {}).get("state")
        or slots.get("state")
    )
    return {
        "hospital_verification": hospital_verification,
        "policy_rules": get_compact_policy_facts(state=resolved_state),
        "handoff_links": (eligibility_result or {}).get("handoff_links") or get_handoff_links(),
        "escalation_helplines": PLAYBOOKS_DB.get("metadata", {}).get("escalation_helplines", {}),
    }


def _run_audit_and_eligibility(
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    is_opd = bool(slots.get("is_opd_only"))
    audit_doc = _build_audit_doc_from_slots(doc_data, slots)
    audit_result = audit_medical_context(
        audit_doc,
        procedure_id=slots.get("procedure_id"),
        normalized_procedure=slots.get("procedure"),
        quoted_amount_inr=slots.get("quote_inr"),
        medicines=slots.get("medicines"),
        is_opd_only=is_opd,
    )
    eligibility_result = evaluate_eligibility(slots, audit_result, audit_doc)

    # Combine TTL freshness across ALL matched records (procedure, medicines, implants, schemes, hospitals)
    all_records: List[Dict[str, Any]] = []
    if audit_result.get("matched_procedure"):
        all_records.append(audit_result["matched_procedure"])
    all_records.extend(audit_result.get("matched_medicines") or [])
    all_records.extend(audit_result.get("nppa_implant_caps") or [])
    all_records.extend(eligibility_result.get("eligible_schemes") or [])
    all_records.extend(eligibility_result.get("nearby_hospitals") or [])
    combined_freshness = check_freshness(all_records)
    audit_result["freshness_summary"] = combined_freshness
    eligibility_result["freshness_summary"] = combined_freshness

    return audit_doc, audit_result, eligibility_result


def _trim_on_sentence_boundary(text: str, max_chars: int = 580) -> str:
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean
    window = clean[:max_chars]
    # Prefer cutting cleanly at the last sentence ending (. ! ? ।)
    for sep in (". ", "! ", "? ", "। ", "\n"):
        pos = window.rfind(sep)
        if pos >= int(max_chars * 0.45):
            return window[: pos + 1].strip()
    # Fallback: last word boundary + ellipsis (never mid-word)
    space_pos = window.rfind(" ")
    if space_pos >= int(max_chars * 0.5):
        return window[:space_pos].rstrip(" ,;:-") + "…"
    return window.rstrip(" ,;:-") + "…"


def _format_crowdfunding_footer(crowdfunding_kit: Dict[str, Any], lang_code: str) -> str:
    platforms = " / ".join(get_crowdfunding_platform_names(limit=3))
    header = get_section_header("fundraiser_draft", lang_code, platforms=platforms)
    story = _trim_on_sentence_boundary(crowdfunding_kit.get("english_story") or "", max_chars=580)
    plat_lines = "\n".join(
        f"• {p.get('name') or p.get('short_name')}: {p.get('url')}"
        for p in (crowdfunding_kit.get("recommended_platforms") or [])
        if p.get("url")
    )
    ngo_lines = "\n".join(
        f"• {n.get('name')} ({n.get('focus')}): {n.get('url')}"
        for n in (crowdfunding_kit.get("ngo_trust_grants") or [])
        if n.get("url")
    )
    doc_lines = "\n".join(
        f"• {d}" for d in (crowdfunding_kit.get("verification_checklist") or [])[:4]
    )
    parts = [
        f"\n\n{header}",
        f"*{crowdfunding_kit['campaign_title']}*",
        story,
    ]
    if plat_lines:
        parts.append(f"\n*Verified Crowdfunding Platforms:*\n{plat_lines}")
    if ngo_lines:
        parts.append(f"\n*Verified Medical Trusts & NGO Grants:*\n{ngo_lines}")
    if doc_lines:
        parts.append(f"\n*Documents Required to Get Listed:*\n{doc_lines}")
    return "\n".join(parts)


_UNREADABLE_PHOTO_COPY: Dict[str, Dict[str, str]] = {
    "en-IN": {
        "voice_script": "I couldn't clearly read this photo. Please send a sharper photo of the hospital bill or prescription, or just type or speak the procedure name and quoted amount.",
        "whatsapp_text": "*Photo Unclear / Unreadable*\n• I couldn't clearly read any hospital bill, medicine, or procedure details from this image.\n• Please send a clearer, well-lit photo — or simply type/speak the treatment name, medicine, or quoted amount here.",
    },
    "hi-IN": {
        "voice_script": "यह फोटो स्पष्ट रूप से पढ़ी नहीं जा सकी। कृपया अस्पताल के बिल या पर्चे की साफ फोटो भेजें, या इलाज का नाम और खर्च बोलकर या लिखकर बताएं।",
        "whatsapp_text": "*फोटो स्पष्ट नहीं है*\n• इस फोटो से अस्पताल का बिल, दवाई या इलाज की जानकारी स्पष्ट रूप से पढ़ी नहीं जा सकी।\n• कृपया साफ रोशनी में नई फोटो भेजें — या इलाज, दवाई या खर्च सीधे लिखकर/बोलकर बताएं।",
    },
    "mr-IN": {
        "voice_script": "हा फोटो स्पष्ट वाचता आला नाही. कृपया रुग्णालयाच्या बिलाचा किंवा प्रिस्क्रिप्शनचा स्पष्ट फोटो पाठवा, किंवा उपचाराचे नाव आणि खर्च लिहून किंवा बोलून सांगा.",
        "whatsapp_text": "*फोटो स्पष्ट नाही*\n• या फोटोमधून बिल, औषध किंवा उपचाराची माहिती स्पष्ट वाचता आली नाही.\n• कृपया स्पष्ट फोटो पुन्हा पाठवा — किंवा उपचाराचे नाव, औषध किंवा खर्च थेट लिहून/बोलून सांगा.",
    },
    "kn-IN": {
        "voice_script": "ಈ ಫೋಟೋ ಸ್ಪಷ್ಟವಾಗಿ ಓದಲಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಆಸ್ಪತ್ರೆಯ ಬಿಲ್ ಅಥವಾ ಪ್ರಿಸ್ಕ್ರಿಪ್ಷನ್‌ನ ಸ್ಪಷ್ಟ ಫೋಟೋ ಕಳುಹಿಸಿ, ಅಥವಾ ಚಿಕಿತ್ಸೆಯ ಹೆಸರು ಮತ್ತು ವೆಚ್ಚವನ್ನು ಟೈಪ್ ಮಾಡಿ ಅಥವಾ ಮಾತನಾಡಿ.",
        "whatsapp_text": "*ಫೋಟೋ ಸ್ಪಷ್ಟವಾಗಿಲ್ಲ*\n• ಈ ಚಿತ್ರದಿಂದ ಆಸ್ಪತ್ರೆಯ ಬಿಲ್, ಔಷಧಿ ಅಥವಾ ಚಿಕಿತ್ಸೆಯ ವಿವರಗಳನ್ನು ಓದಲಾಗಲಿಲ್ಲ.\n• ದಯವಿಟ್ಟು ಸ್ಪಷ್ಟವಾದ ಫೋಟೋ ಕಳುಹಿಸಿ — ಅಥವಾ ಚಿಕಿತ್ಸೆ, ಔಷಧಿ ಅಥವಾ ವೆಚ್ಚವನ್ನು ಇಲ್ಲಿ ಟೈಪ್ ಮಾಡಿ/ಮಾತನಾಡಿ.",
    },
    "gu-IN": {
        "voice_script": "આ ફોટો સ્પષ્ટ રીતે વાંચી શકાયો નથી. કૃપા કરીને હોસ્પિટલના બિલ અથવા પ્રિસ્ક્રિપ્શનનો સ્પષ્ટ ફોટો મોકલો, અથવા સારવારનું નામ અને ખર્ચ લખીને કે બોલીને જણાવો.",
        "whatsapp_text": "*ફોટો સ્પષ્ટ નથી*\n• આ ફોટામાંથી હોસ્પિટલનું બિલ, દવા કે સારવારની વિગતો સ્પષ્ટ રીતે વાંચી શકાઈ નથી.\n• કૃપા કરીને સ્પષ્ટ ફોટો મોકલો — અથવા સારવાર, દવા કે ખર્ચ સીધો લખીને/બોલીને જણાવો.",
    },
}


def run_turn(
    *,
    phone: str,
    user_query: str,
    lang_code: Optional[str],
    store: SessionStore,
    settings: Settings,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
    button_id: Optional[str] = None,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
) -> Dict[str, Any]:
    """Executes one conversational/audit turn routed strictly by Gemini's response_mode,
    with a zero-crash deterministic KB fallback when Gemini hits 429 rate limits."""
    try:
        return _run_turn_core(
            phone=phone,
            user_query=user_query,
            lang_code=lang_code,
            store=store,
            settings=settings,
            image_bytes=image_bytes,
            image_mime=image_mime,
            button_id=button_id,
            lat=lat,
            lng=lng,
        )
    except Exception as exc:
        if is_gemini_rate_limit_error(exc) or is_gemini_transient_error(exc):
            logger.warning(
                "Gemini transient/rate-limit error (%s) for %s; serving verified deterministic KB fallback.",
                type(exc).__name__,
                phone,
            )
            return _build_deterministic_rate_limit_fallback(
                phone=phone,
                user_query=user_query,
                lang_code=lang_code,
                store=store,
                settings=settings,
                lat=lat,
                lng=lng,
            )
        raise


def _run_turn_core(
    *,
    phone: str,
    user_query: str,
    lang_code: Optional[str],
    store: SessionStore,
    settings: Settings,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
    button_id: Optional[str] = None,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
) -> Dict[str, Any]:
    """Core conversational/audit turn routed strictly by Gemini's response_mode."""
    raw_query = (user_query or "").strip()
    has_gps_input = lat is not None and lng is not None

    # 0. Direct reset/restart/clear handling BEFORE calling any LLM (preserving prior active language)
    if raw_query.lower() in RESET_COMMANDS and not image_bytes and not button_id and not has_gps_input:
        prior_sess = store.get_session(phone)
        has_prior_activity = bool(
            prior_sess.get("history")
            or prior_sess.get("doc")
            or prior_sess.get("audit_result")
            or prior_sess.get("stage") != "INTAKE"
        )
        prior_active_lang = prior_sess.get("lang") if has_prior_activity else None
        store.reset_session(phone)
        reset_lang = lang_code or prior_active_lang or "en-IN"
        if reset_lang not in SUPPORTED_LANGS:
            reset_lang = "en-IN"
        reset_copy = get_reset_copy(reset_lang)
        return {
            "stage": "INTAKE",
            "response_mode": "reset",
            "intent": "reset",
            "parsed": None,
            "lang_code": reset_lang,
            "tts_speaker": get_speaker_for_lang(reset_lang, settings),
            "slots": {},
            "asked_slots": [],
            "pending_slot": None,
            "pending_action": None,
            "completed_actions": [],
            "covered_topics": [],
            "voice_script": reset_copy["voice_script"],
            "spoken_reply": reset_copy["voice_script"],
            "whatsapp_text": reset_copy["whatsapp_text"],
            "location_request": None,
            "interactive_mcq": None,
            "card_url": None,
            "card_token": None,
            "document": None,
            "audit": None,
            "eligibility": None,
            "crowdfunding_kit": None,
            "live_gov_notes": None,
        }

    # 0B. Exact QR / First-Turn Onboarding Trigger BEFORE calling any LLM (zero scheme/audit leak)
    norm_trigger = _normalize_trigger(raw_query)
    if norm_trigger in QR_WELCOME_TRIGGER_LANGS and not image_bytes and not button_id and not has_gps_input:
        trigger_lang = lang_code if (lang_code in SUPPORTED_LANGS) else QR_WELCOME_TRIGGER_LANGS[norm_trigger]
        return build_welcome_turn(
            phone=phone,
            lang_code=trigger_lang,
            store=store,
            settings=settings,
            trigger_text=raw_query,
        )

    session = store.get_session(phone)
    previous_lang = session.get("lang") or session.get("lang_code") or "hi-IN"
    current_stage = session.get("stage") or "INTAKE"
    doc_data = session.get("doc")
    asked_slots: List[str] = list(session.get("asked_slots") or [])
    pending_slot: Optional[str] = session.get("pending_slot")
    pending_action: Optional[str] = session.get("pending_action")
    completed_actions: List[str] = list(session.get("completed_actions") or [])
    covered_topics: List[str] = list(session.get("covered_topics") or [])
    case_notes: List[str] = list(session.get("case_notes") or [])
    disclaimer_already_shown = bool(session.get("disclaimer_shown", False))
    has_existing_audit = bool(session.get("audit_result") and session.get("eligibility_result"))
    prior_slots = session.get("slots") or {}

    btn_kind, btn_key, btn_val = _parse_deterministic_button(button_id)

    # 0C. Dedicated Quick-Start Welcome Button Handlers (start:bill_audit | start:medicines | start:schemes)
    if btn_kind == "start" and btn_key:
        active_lang = previous_lang if previous_lang in SUPPORTED_LANGS else "en-IN"
        prompt_copy = get_start_prompt_copy(btn_key, active_lang)
        updated_history = list(session["history"])
        updated_history.append({"role": "user", "text": (raw_query or f"start:{btn_key}")[:200]})
        updated_history.append({"role": "assistant", "text": prompt_copy["whatsapp_text"][:400]})

        if btn_key == "schemes":
            asked_next = list(dict.fromkeys(asked_slots + ["state"]))
            store.save_session(
                phone,
                stage="INTAKE",
                lang_code=active_lang,
                asked_slots=asked_next,
                pending_slot="state",
                update_pending_slot=True,
                pending_action=None,
                update_pending_action=True,
                history=updated_history,
            )
            return {
                "stage": "INTAKE",
                "response_mode": "collect_missing_context",
                "intent": "healthcare_navigation",
                "action": f"start:{btn_key}",
                "parsed": None,
                "lang_code": active_lang,
                "previous_lang": previous_lang,
                "tts_speaker": get_speaker_for_lang(active_lang, settings),
                "slots": prior_slots,
                "asked_slots": asked_next,
                "pending_slot": "state",
                "pending_action": None,
                "completed_actions": completed_actions,
                "covered_topics": covered_topics,
                "disclaimer_shown_before_turn": disclaimer_already_shown,
                "disclaimer_shown": disclaimer_already_shown,
                "voice_script": prompt_copy["voice_script"],
                "spoken_reply": prompt_copy["voice_script"],
                "whatsapp_text": prompt_copy["whatsapp_text"],
                "location_request": None,
                "interactive_mcq": _intake_mcq_for_slot("state", active_lang, prompt_copy["whatsapp_text"]),
                "card_token": None,
                "card_url": None,
                "document": doc_data,
                "audit": None,
                "eligibility": None,
                "crowdfunding_kit": None,
                "live_gov_notes": None,
            }

        store.save_session(
            phone,
            stage="INTAKE",
            lang_code=active_lang,
            pending_slot=None,
            update_pending_slot=True,
            pending_action=None,
            update_pending_action=True,
            history=updated_history,
        )
        return {
            "stage": "INTAKE",
            "response_mode": "start_prompt",
            "intent": "healthcare_navigation",
            "action": f"start:{btn_key}",
            "parsed": None,
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "slots": prior_slots,
            "asked_slots": asked_slots,
            "pending_slot": None,
            "pending_action": None,
            "completed_actions": completed_actions,
            "covered_topics": covered_topics,
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": disclaimer_already_shown,
            "voice_script": prompt_copy["voice_script"],
            "spoken_reply": prompt_copy["voice_script"],
            "whatsapp_text": prompt_copy["whatsapp_text"],
            "location_request": None,
            "interactive_mcq": None,
            "card_token": None,
            "card_url": None,
            "document": doc_data,
            "audit": None,
            "eligibility": None,
            "crowdfunding_kit": None,
            "live_gov_notes": None,
        }

    # 1. DETERMINE RESPONSE MODE, INTENT, LANGUAGE & SLOT UPDATES
    direct_slot_updates: Dict[str, Any] = {}
    action_type: Optional[str] = None
    fulfill_action_now = False
    force_refresh_audit = False
    parsed_dict: Optional[Dict[str, Any]] = None
    wants_crowdfunding = False
    wants_card_link = False
    has_clinical_question = False
    needs_clarification = False
    clarifying_question_topic: Optional[str] = None
    parser_needs_live_search = False
    parsed_procedure_id_now: Optional[str] = None
    parsed_procedure_now: Optional[str] = None
    parsed_medicines_now: List[Dict[str, Any]] = []
    response_mode = "run_or_update_audit"
    pure_pin_match = (
        _PURE_PINCODE_RE.match(raw_query)
        if (raw_query and not image_bytes and not button_id and not has_gps_input)
        else None
    )

    if has_gps_input:
        direct_slot_updates["lat"] = float(lat)
        direct_slot_updates["lng"] = float(lng)
        loc_info = infer_location_from_coords(float(lat), float(lng))
        if loc_info.get("district"):
            direct_slot_updates["district"] = loc_info["district"]
        if loc_info.get("state") and not prior_slots.get("state"):
            direct_slot_updates["state"] = loc_info["state"]
            if "state" not in asked_slots:
                asked_slots.append("state")
        pending_slot = None
        pending_action = None
        action_type = "hospitals"
        fulfill_action_now = True
        force_refresh_audit = True
        active_lang = (
            previous_lang
            if previous_lang in SUPPORTED_LANGS
            else (lang_code if lang_code in SUPPORTED_LANGS else "en-IN")
        )
        resolved_intent = "doc_followup"
        response_mode = "action_followup"
        effective_query = raw_query or f"Shared GPS location ({float(lat):.4f}, {float(lng):.4f})"
        logger.info(
            "Inbound GPS location for %s: (%.4f, %.4f) -> district=%s nearest_km=%s",
            phone,
            float(lat),
            float(lng),
            loc_info.get("district"),
            loc_info.get("nearest_km"),
        )

    elif btn_kind == "slot" and btn_key and btn_val:
        if btn_key == "ration_card":
            direct_slot_updates["ration_card_type"] = btn_val
            direct_slot_updates["has_ration_card"] = btn_val != "NONE"
            if btn_val == "BPL":
                direct_slot_updates["has_ayushman_card"] = None
        else:
            direct_slot_updates[btn_key] = btn_val
        if btn_key not in asked_slots:
            asked_slots.append(btn_key)
        pending_slot = None
        pending_action = None
        active_lang = previous_lang
        resolved_intent = "doc_followup"
        response_mode = "slot_tap"
        effective_query = raw_query or f"Selected {btn_key}: {btn_val}"
        logger.info("Deterministic slot button for %s: %s=%s (lang=%s)", phone, btn_key, btn_val, active_lang)

    elif btn_kind == "action" and btn_key:
        action_type = btn_key
        fulfill_action_now = True
        pending_slot = None
        if btn_key != "hospitals":
            pending_action = None
        active_lang = previous_lang
        resolved_intent = "doc_followup"
        response_mode = "action_followup"
        effective_query = raw_query or f"Action: {btn_key}"
        logger.info("Deterministic action button for %s: action:%s (lang=%s)", phone, btn_key, active_lang)

    elif pending_action == "hospitals" and pure_pin_match:
        pin_str = f"{pure_pin_match.group(1)}{pure_pin_match.group(2)}"
        direct_slot_updates["pincode"] = pin_str
        pin_state, pin_dist = resolve_indian_pincode(pin_str)
        if pin_dist:
            direct_slot_updates["district"] = pin_dist
        if pin_state:
            direct_slot_updates["state"] = pin_state
            if "state" not in asked_slots:
                asked_slots.append("state")
        pending_slot = None
        pending_action = None
        action_type = "hospitals"
        fulfill_action_now = True
        force_refresh_audit = True
        active_lang = lang_code if (lang_code in SUPPORTED_LANGS) else previous_lang
        resolved_intent = "doc_followup"
        response_mode = "action_followup"
        effective_query = f"PIN code {pin_str}"
        logger.info(
            "Resolved standalone PIN %s for pending hospitals (%s -> %s, %s)",
            pin_str,
            phone,
            pin_dist,
            pin_state,
        )

    else:
        prior_memory = _build_session_memory(
            slots=prior_slots,
            completed_actions=completed_actions,
            covered_topics=covered_topics,
            case_notes=case_notes,
            audit_delivered=has_existing_audit,
            pending_action=pending_action,
        )
        session_summary = {
            "stage": current_stage,
            "pending_slot": pending_slot,
            "pending_action": pending_action,
            "asked_slots": asked_slots,
            "completed_actions": completed_actions,
            "covered_topics": covered_topics,
            "case_notes": case_notes,
            "has_doc": bool(doc_data),
            "has_existing_audit": has_existing_audit,
            "hospital_verified": bool(prior_slots.get("hospital_verified")),
            "previous_lang": previous_lang,
            "known_slots": prior_slots,
            "session_memory": prior_memory,
            "history": session.get("history") or [],
        }
        parsed = parse_request(
            user_text=raw_query,
            session_summary=session_summary,
            settings=settings,
            stt_lang_code=lang_code,
            has_image=bool(image_bytes),
        )
        parsed_dict = parsed.model_dump()
        response_mode = parsed.response_mode
        resolved_intent = parsed.intent
        active_lang = parsed.language_code
        wants_crowdfunding = bool(parsed.wants_crowdfunding)
        wants_card_link = bool(parsed.wants_card_link)
        has_clinical_question = bool(getattr(parsed, "has_clinical_question", False))
        needs_clarification = bool(getattr(parsed, "needs_clarification", False))
        clarifying_question_topic = getattr(parsed, "clarifying_question_topic", None)
        parser_needs_live_search = bool(getattr(parsed, "needs_live_gov_search", False))
        parsed_procedure_id_now = parsed.procedure_id
        parsed_procedure_now = parsed.normalized_procedure
        parsed_medicines_now = [m.model_dump() for m in (parsed.medicines or [])]
        effective_query = raw_query or (
            "I uploaded this medical document. Please check the cost and relevant schemes."
            if image_bytes
            else ""
        )

        # Auto-restore a parked case from `recent_cases` if the user returns to an earlier case
        recent_cases = list(session.get("recent_cases") or [])
        if recent_cases and raw_query and not image_bytes:
            q_low = raw_query.lower()
            explicit_return = any(
                phrase in q_low
                for phrase in (
                    "last case",
                    "previous case",
                    "earlier case",
                    "earlier surgery",
                    "previous surgery",
                    "back to the",
                    "pehle wale",
                    "pichle",
                    "purane case",
                )
            )
            matched_idx: Optional[int] = 0 if explicit_return else None
            if matched_idx is None and not (prior_slots.get("procedure_id") or prior_slots.get("procedure")):
                for idx, rc in enumerate(recent_cases):
                    rc_proc = str((rc.get("slots") or {}).get("procedure") or "").strip().lower()
                    if rc_proc and len(rc_proc) >= 4 and rc_proc in q_low:
                        matched_idx = idx
                        break
            if matched_idx is not None:
                restored = store.restore_recent_case(phone, index=matched_idx)
                if restored:
                    logger.info("Restored parked case #%d (%s) for %s.", matched_idx, recent_cases[matched_idx].get("label"), phone)
                    session = restored
                    current_stage = session.get("stage", "AUDITED")
                    doc_data = session.get("doc")
                    asked_slots = list(session.get("asked_slots") or [])
                    pending_slot = session.get("pending_slot")
                    pending_action = session.get("pending_action")
                    completed_actions = list(session.get("completed_actions") or [])
                    covered_topics = list(session.get("covered_topics") or [])
                    case_notes = list(session.get("case_notes") or [])
                    has_existing_audit = bool(session.get("audit_result") and session.get("eligibility_result"))
                    prior_slots = session["slots"]
                    parsed.is_new_case = False

        # Cleanly park & reset prior case state ONLY on a genuine new inpatient/patient case switch
        # (NEVER wipe an active surgery case for a quick medicine, lab report, or diagnostic side-question!)
        has_prior_case_facts = bool(
            has_existing_audit
            or doc_data
            or prior_slots.get("procedure_id")
            or prior_slots.get("procedure")
            or prior_slots.get("quote_inr") is not None
            or prior_slots.get("age") is not None
            or prior_slots.get("hospital_name")
        )
        is_non_destructive_side_query = (
            response_mode == "direct_conversation"
            and not image_bytes
            and not parsed.procedure_id
            and parsed.quoted_amount_inr is None
        )
        if (
            parsed.is_new_case
            and has_prior_case_facts
            and response_mode not in NON_NAV_MODES
            and not is_non_destructive_side_query
        ):
            logger.info("Detected mid-chat new case switch for %s; parking prior case & resetting active slots cleanly.", phone)
            session = store.reset_case_state(
                phone,
                keep_lang=True,
                keep_disclaimer=True,
                keep_history=True,
                park_current=True,
            )
            current_stage = "INTAKE"
            doc_data = None
            asked_slots = []
            pending_slot = None
            pending_action = None
            completed_actions = []
            covered_topics = []
            case_notes = []
            has_existing_audit = False
            prior_slots = session["slots"]

        if parsed.case_note_fact and str(parsed.case_note_fact).strip():
            clean_note = str(parsed.case_note_fact).strip()[:160]
            if clean_note.lower() not in {n.lower() for n in case_notes}:
                case_notes.append(clean_note)
                case_notes = case_notes[-8:]

        # Extract structured non-null slots strictly from Gemini's ParsedRequest
        if parsed.procedure_id:
            direct_slot_updates["procedure_id"] = parsed.procedure_id
            direct_slot_updates["is_opd_only"] = False
        if parsed.normalized_procedure:
            direct_slot_updates["procedure"] = parsed.normalized_procedure
            if not parsed.is_opd_only:
                direct_slot_updates["is_opd_only"] = False
        if parsed.quoted_amount_inr is not None:
            direct_slot_updates["quote_inr"] = parsed.quoted_amount_inr
            if not parsed.is_opd_only:
                direct_slot_updates["is_opd_only"] = False
        if parsed.is_opd_only and not parsed.procedure_id and parsed.quoted_amount_inr is None:
            direct_slot_updates["is_opd_only"] = True
        if parsed.patient_age is not None:
            direct_slot_updates["age"] = parsed.patient_age
            if "age" not in asked_slots:
                asked_slots.append("age")
        if parsed.state:
            direct_slot_updates["state"] = parsed.state
            if "state" not in asked_slots:
                asked_slots.append("state")
        if parsed.district:
            direct_slot_updates["district"] = parsed.district

        # Deterministic + LLM 6-digit Indian PIN extraction & canonical district/state resolution
        extracted_pin = parsed.pincode or _extract_indian_pincode(raw_query)
        if extracted_pin:
            clean_pin = re.sub(r"\D+", "", str(extracted_pin))
            if re.fullmatch(r"[1-9]\d{5}", clean_pin):
                direct_slot_updates["pincode"] = clean_pin
                pin_state, pin_dist = resolve_indian_pincode(clean_pin)
                if pin_dist:
                    direct_slot_updates["district"] = pin_dist
                if pin_state and not direct_slot_updates.get("state"):
                    direct_slot_updates["state"] = pin_state
                    if "state" not in asked_slots:
                        asked_slots.append("state")

        if parsed.hospital_name:
            hv_parsed = verify_hospital_in_kb(
                parsed.hospital_name,
                state=direct_slot_updates.get("state") or prior_slots.get("state"),
                district=direct_slot_updates.get("district") or prior_slots.get("district"),
            )
            if hv_parsed.get("hospital_name"):
                direct_slot_updates["hospital_name"] = hv_parsed["hospital_name"]
                direct_slot_updates["hospital_verified"] = bool(hv_parsed["hospital_verified"])
        if parsed.ration_card_type:
            direct_slot_updates["ration_card_type"] = parsed.ration_card_type
            direct_slot_updates["ration_card"] = True
        if parsed.occupation_group:
            direct_slot_updates["occupation_group"] = parsed.occupation_group
        if parsed.has_ration_card is not None:
            direct_slot_updates["ration_card"] = parsed.has_ration_card
        if parsed.has_ayushman_card is not None:
            direct_slot_updates["has_ayushman_card"] = parsed.has_ayushman_card
        if parsed.medicines:
            direct_slot_updates["medicines"] = [m.model_dump() for m in parsed.medicines]

        if pending_slot and direct_slot_updates.get(pending_slot) is not None:
            if pending_slot not in asked_slots:
                asked_slots.append(pending_slot)
            pending_slot = None

        # If we were waiting on location for Nearby Hospitals and user provided district or PIN, fulfill immediately!
        provided_location_now = bool(
            direct_slot_updates.get("district")
            or direct_slot_updates.get("pincode")
            or (direct_slot_updates.get("lat") is not None and direct_slot_updates.get("lng") is not None)
        )
        if pending_action == "hospitals" and provided_location_now:
            action_type = "hospitals"
            fulfill_action_now = True
            force_refresh_audit = True
            pending_action = None
            response_mode = "action_followup"
            resolved_intent = "doc_followup"
            logger.info(
                "Fulfilling pending action:hospitals for %s with district=%s pincode=%s",
                phone,
                direct_slot_updates.get("district"),
                direct_slot_updates.get("pincode"),
            )

    if active_lang != previous_lang:
        logger.info("Language switched for %s: %s -> %s", phone, previous_lang, active_lang)

    # Immediately persist updated active language BEFORE generating any reply
    session = store.save_session(phone, lang_code=active_lang)

    # 2. HARD GATE — Pure non-navigation modes NEVER touch audit.py, eligibility.py, schemes.json, or session["doc"]
    nav_modes = {"direct_conversation", "collect_missing_context", "run_or_update_audit", "action_followup", "slot_tap"}
    is_pure_non_nav = (
        response_mode in NON_NAV_MODES
        or (resolved_intent in NON_NAV_MODES and response_mode not in nav_modes)
    )
    # Deterministic capability-intro shortcut: "Hi Raahat, how can you help me?" / "What can you do?"
    # ALWAYS returns the exact canonical 4-bullet Welcome Starter Kit (never freestyled or truncated!).
    if (
        raw_query
        and not btn_kind
        and not image_bytes
        and not fulfill_action_now
        and _CAPABILITY_ASK_RE.search(raw_query)
    ):
        return build_welcome_turn(
            phone=phone,
            lang_code=active_lang,
            store=store,
            settings=settings,
            trigger_text=raw_query,
            previous_lang=previous_lang,
        )

    if (
        is_pure_non_nav
        and not btn_kind
        and not image_bytes
        and not fulfill_action_now
    ):
        non_nav_intent = response_mode if response_mode in NON_NAV_MODES else resolved_intent
        # Greeting (other than a brief "thanks/bye") -> exact canonical 4-bullet WELCOME starter kit
        if non_nav_intent == "greeting" and not _THANKS_ONLY_RE.match(raw_query or ""):
            return build_welcome_turn(
                phone=phone,
                lang_code=active_lang,
                store=store,
                settings=settings,
                trigger_text=raw_query,
                previous_lang=previous_lang,
            )

        reply_pair = generate_non_navigation_reply(
            intent=non_nav_intent,
            user_query=effective_query,
            lang_code=active_lang,
            settings=settings,
        )
        updated_history = list(session["history"])
        if raw_query:
            updated_history.append({"role": "user", "text": raw_query[:300]})
        updated_history.append({"role": "assistant", "text": reply_pair["whatsapp_text"][:400]})
        store.save_session(phone, lang_code=active_lang, history=updated_history)

        return {
            "stage": current_stage,
            "response_mode": non_nav_intent,
            "intent": non_nav_intent,
            "parsed": parsed_dict,
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "slots": session["slots"],
            "asked_slots": asked_slots,
            "pending_slot": pending_slot,
            "pending_action": pending_action,
            "completed_actions": completed_actions,
            "covered_topics": covered_topics,
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": disclaimer_already_shown,
            "voice_script": reply_pair["voice_script"],
            "spoken_reply": reply_pair["voice_script"],
            "whatsapp_text": reply_pair["whatsapp_text"],
            "location_request": None,
            "interactive_mcq": None,
            "card_token": None,
            "card_url": None,
            "document": None,
            "audit": None,
            "eligibility": None,
            "crowdfunding_kit": None,
            "live_gov_notes": None,
        }

    # 3. VISION OCR (if image attached) + NON-DESTRUCTIVE SLOT MERGE
    update_doc = False
    if image_bytes:
        doc_data = extract_medical_document_gemini(image_bytes, image_mime, settings)
        doc_has_signal = bool(
            doc_data.get("procedure_id")
            or doc_data.get("diagnosis_or_procedure")
            or doc_data.get("quoted_amount_inr") is not None
            or doc_data.get("medicines")
            or doc_data.get("hospital_or_city")
        )
        user_text_has_signal = bool(
            direct_slot_updates.get("procedure_id")
            or direct_slot_updates.get("procedure")
            or direct_slot_updates.get("quote_inr") is not None
            or direct_slot_updates.get("medicines")
        )
        if not doc_has_signal and not user_text_has_signal:
            copy = _UNREADABLE_PHOTO_COPY.get(active_lang, _UNREADABLE_PHOTO_COPY["en-IN"])
            updated_history = list(session["history"])
            updated_history.append({"role": "user", "text": (raw_query or "[uploaded unclear photo]")[:500]})
            updated_history.append({"role": "assistant", "text": copy["whatsapp_text"][:700]})
            saved = store.save_session(
                phone,
                stage=current_stage,
                lang_code=active_lang,
                asked_slots=asked_slots,
                pending_slot=None,
                update_pending_slot=True,
                pending_action="clarification",
                update_pending_action=True,
                history=updated_history,
            )
            return {
                "stage": current_stage,
                "response_mode": "direct_conversation",
                "intent": resolved_intent,
                "parsed": parsed_dict,
                "lang_code": active_lang,
                "previous_lang": previous_lang,
                "tts_speaker": get_speaker_for_lang(active_lang, settings),
                "slots": saved["slots"],
                "asked_slots": asked_slots,
                "pending_slot": None,
                "pending_action": "clarification",
                "completed_actions": completed_actions,
                "covered_topics": covered_topics,
                "disclaimer_shown_before_turn": disclaimer_already_shown,
                "disclaimer_shown": disclaimer_already_shown,
                "voice_script": copy["voice_script"],
                "spoken_reply": copy["voice_script"],
                "whatsapp_text": copy["whatsapp_text"],
                "location_request": None,
                "interactive_mcq": None,
                "card_token": None,
                "card_url": None,
                "document": doc_data,
                "audit": None,
                "eligibility": None,
                "crowdfunding_kit": None,
                "live_gov_notes": None,
                "needs_clarification": True,
            }
        update_doc = True
        if doc_data.get("is_opd_only") and not doc_data.get("procedure_id") and doc_data.get("quoted_amount_inr") is None:
            direct_slot_updates["is_opd_only"] = True
        elif doc_data.get("procedure_id") or doc_data.get("quoted_amount_inr") is not None:
            direct_slot_updates["is_opd_only"] = False
        if doc_data.get("procedure_id"):
            direct_slot_updates["procedure_id"] = doc_data["procedure_id"]
        if doc_data.get("diagnosis_or_procedure"):
            direct_slot_updates["procedure"] = doc_data["diagnosis_or_procedure"]
        if doc_data.get("quoted_amount_inr") is not None:
            direct_slot_updates["quote_inr"] = doc_data["quoted_amount_inr"]
        if isinstance(doc_data.get("patient_age"), int):
            direct_slot_updates["age"] = doc_data["patient_age"]
            if "age" not in asked_slots:
                asked_slots.append("age")
        if doc_data.get("district") and not direct_slot_updates.get("district"):
            direct_slot_updates["district"] = doc_data["district"]
        if doc_data.get("state") and not direct_slot_updates.get("state"):
            direct_slot_updates["state"] = doc_data["state"]
            if "state" not in asked_slots:
                asked_slots.append("state")
        if doc_data.get("hospital_or_city") and not direct_slot_updates.get("hospital_name"):
            hv_doc = verify_hospital_in_kb(
                doc_data["hospital_or_city"],
                state=direct_slot_updates.get("state") or doc_data.get("state"),
                district=direct_slot_updates.get("district") or doc_data.get("district"),
            )
            if hv_doc.get("hospital_name"):
                direct_slot_updates["hospital_name"] = hv_doc["hospital_name"]
                direct_slot_updates["hospital_verified"] = bool(hv_doc["hospital_verified"])
        if doc_data.get("medicines"):
            existing_m = list(direct_slot_updates.get("medicines") or [])
            for m in doc_data["medicines"]:
                if m and m not in existing_m:
                    existing_m.append(m)
            direct_slot_updates["medicines"] = existing_m

    # If user explicitly switched to a different state without naming a new district,
    # clear stale district/pincode/GPS from the previous state (e.g. Karnataka/Hubli -> Maharashtra)
    new_state_val = direct_slot_updates.get("state")
    old_state_val = prior_slots.get("state")
    state_changed = bool(
        new_state_val
        and old_state_val
        and str(new_state_val).strip().lower() != str(old_state_val).strip().lower()
    )
    if state_changed:
        from app.storage.sessions import merge_slots_non_destructive

        merged_for_state_change = merge_slots_non_destructive(prior_slots, direct_slot_updates)
        if not direct_slot_updates.get("district"):
            merged_for_state_change["district"] = None
        if not direct_slot_updates.get("pincode"):
            merged_for_state_change["pincode"] = None
        if direct_slot_updates.get("lat") is None:
            merged_for_state_change["lat"] = None
            merged_for_state_change["lng"] = None
        if isinstance(doc_data, dict):
            doc_data = dict(doc_data)
            doc_data["state"] = new_state_val
            if not direct_slot_updates.get("district"):
                doc_data["district"] = None
            update_doc = True
        session = store.save_session(
            phone,
            lang_code=active_lang,
            doc=doc_data,
            update_doc=update_doc,
            slots=merged_for_state_change,
            replace_slots=True,
            asked_slots=asked_slots,
            pending_slot=pending_slot,
            update_pending_slot=True,
            case_notes=case_notes,
        )
    else:
        # Non-destructive merge into persistent session
        session = store.save_session(
            phone,
            lang_code=active_lang,
            doc=doc_data,
            update_doc=update_doc,
            slots=direct_slot_updates,
            asked_slots=asked_slots,
            pending_slot=pending_slot,
            update_pending_slot=True,
            case_notes=case_notes,
        )
    slots = session["slots"]
    asked_slots = list(session["asked_slots"])
    case_notes = list(session.get("case_notes") or [])

    for core_slot in CORE_INTAKE_SLOTS:
        if slots.get(core_slot) is not None and core_slot not in asked_slots:
            asked_slots.append(core_slot)

    hospital_verification = verify_hospital_in_kb(
        slots.get("hospital_name"),
        state=slots.get("state") or (doc_data or {}).get("state"),
        district=slots.get("district") or (doc_data or {}).get("district"),
    )

    session_memory = _build_session_memory(
        slots=slots,
        completed_actions=completed_actions,
        covered_topics=covered_topics,
        case_notes=case_notes,
        audit_delivered=has_existing_audit,
        pending_action=pending_action,
        inactivity_hours=float(session.get("inactivity_hours") or 0.0),
        recent_case_labels=[str(c.get("label")) for c in (session.get("recent_cases") or []) if c.get("label")],
    )

    # 4. ACTION BUTTON TAP OR FULFILLED PENDING ACTION (hospitals / doc_checklist / refusal_playbook / ...)
    # Also catch spoken/typed "nearby hospitals" requests routed to direct_conversation when PIN/district/GPS are missing!
    if (
        not fulfill_action_now
        and not _has_specific_location(slots, doc_data)
        and not slots.get("hospital_name")
        and effective_query
    ):
        _q_hosp = effective_query.lower()
        _asks_nearby_hosp = (
            action_type == "hospitals"
            or (
                any(w in _q_hosp for w in ("hospital", "hospitals", "अस्पताल", "रुग्णालय", "હોસ્પિટલ", "ಆಸ್ಪತ್ರೆ"))
                and any(
                    w in _q_hosp
                    for w in (
                        "nearby", "near me", "near my", "nearest", "closest", "where can i go",
                        "where to go", "which hospital", "list", "empanelled", "empaneled",
                        "नज़दीकी", "नजदीकी", "पास के", "पास में", "जवळची", "जवळचे",
                        "નજીકની", "નજીકના", "પાસેની", "ಹತ್ತಿರದ",
                    )
                )
            )
        )
        if _asks_nearby_hosp:
            action_type = "hospitals"
            fulfill_action_now = True

    if fulfill_action_now and action_type:
        # 4A. Ask-once Location Gate for Nearby Hospitals when district, pincode, and GPS are ALL missing
        if action_type == "hospitals" and not _has_specific_location(slots, doc_data):
            loc_copy = get_location_request_copy(active_lang)
            updated_history = list(session["history"])
            updated_history.append({"role": "user", "text": effective_query[:500]})
            updated_history.append({"role": "assistant", "text": loc_copy["whatsapp_text"][:400]})
            saved = store.save_session(
                phone,
                stage="FOLLOW_UP" if has_existing_audit else current_stage,
                lang_code=active_lang,
                asked_slots=asked_slots,
                pending_slot=None,
                update_pending_slot=True,
                pending_action="hospitals",
                update_pending_action=True,
                history=updated_history,
                disclaimer_shown=True,
            )
            return {
                "stage": saved["stage"],
                "response_mode": "location_request",
                "intent": resolved_intent,
                "action": "hospitals",
                "parsed": parsed_dict,
                "lang_code": active_lang,
                "previous_lang": previous_lang,
                "tts_speaker": get_speaker_for_lang(active_lang, settings),
                "slots": saved["slots"],
                "asked_slots": asked_slots,
                "pending_slot": None,
                "pending_action": "hospitals",
                "completed_actions": completed_actions,
                "covered_topics": covered_topics,
                "hospital_verification": hospital_verification,
                "disclaimer_shown_before_turn": disclaimer_already_shown,
                "disclaimer_shown": True,
                "voice_script": loc_copy["voice_script"],
                "spoken_reply": loc_copy["voice_script"],
                "whatsapp_text": loc_copy["whatsapp_text"],
                "location_request": {"body": loc_copy["whatsapp_text"]},
                "interactive_mcq": None,
                "card_token": None,
                "card_url": None,
                "document": doc_data,
                "audit": session.get("audit_result"),
                "eligibility": session.get("eligibility_result"),
                "crowdfunding_kit": None,
                "playbooks": None,
                "live_gov_notes": None,
            }

        audit_result = session.get("audit_result")
        eligibility_result = session.get("eligibility_result")
        needs_hosp_gps_refresh = bool(
            action_type == "hospitals"
            and slots.get("lat") is not None
            and slots.get("lng") is not None
            and not any(
                h.get("distance_km") is not None
                for h in ((eligibility_result or {}).get("nearby_hospitals") or [])
            )
        )
        if force_refresh_audit or needs_hosp_gps_refresh or not audit_result or not eligibility_result:
            _, audit_result, eligibility_result = _run_audit_and_eligibility(doc_data, slots)
            store.save_session(
                phone,
                audit_result=audit_result,
                update_audit_result=True,
                eligibility_result=eligibility_result,
                update_eligibility_result=True,
            )

        is_opd_followup = bool(
            (eligibility_result or {}).get("is_opd_only") or slots.get("is_opd_only")
        )
        rendered_playbooks = (
            _build_rendered_playbooks(doc_data, slots, audit_result, eligibility_result)
            if action_type == "refusal_playbook"
            else None
        )

        reply_pair = generate_followup_reply(
            user_query=effective_query,
            action_type=action_type,
            lang_code=active_lang,
            previous_lang=previous_lang,
            slots=slots,
            audit_result=audit_result,
            eligibility_result=eligibility_result,
            history=session["history"],
            crowdfunding_kit=None,
            playbooks=rendered_playbooks,
            session_memory=session_memory,
            settings=settings,
        )

        action_key = f"action:{action_type}"
        completed_actions_next = list(dict.fromkeys(completed_actions + [action_key]))
        topic_name = ACTION_TOPIC_MAP.get(action_type, action_type)
        covered_topics_next = list(dict.fromkeys(covered_topics + [topic_name]))

        wa_text = reply_pair["whatsapp_text"]
        updated_history = list(session["history"])
        updated_history.append({"role": "user", "text": effective_query[:500]})
        updated_history.append({"role": "assistant", "text": wa_text[:700]})
        saved = store.save_session(
            phone,
            stage="FOLLOW_UP",
            lang_code=active_lang,
            asked_slots=asked_slots,
            pending_slot=None,
            update_pending_slot=True,
            pending_action=None,
            update_pending_action=True,
            completed_actions=completed_actions_next,
            covered_topics=covered_topics_next,
            history=updated_history,
            disclaimer_shown=True,
        )

        return {
            "stage": "FOLLOW_UP",
            "response_mode": "action_followup",
            "intent": resolved_intent,
            "action": action_type,
            "parsed": parsed_dict,
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "slots": saved["slots"],
            "asked_slots": asked_slots,
            "pending_slot": None,
            "pending_action": None,
            "completed_actions": completed_actions_next,
            "covered_topics": covered_topics_next,
            "hospital_verification": hospital_verification,
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": True,
            "voice_script": reply_pair["voice_script"],
            "spoken_reply": reply_pair["voice_script"],
            "whatsapp_text": wa_text,
            "location_request": None,
            "interactive_mcq": _action_mcq(
                active_lang,
                is_opd_only=is_opd_followup,
                exclude_action=action_type,
                completed_actions=completed_actions_next,
            ),
            "card_token": session.get("last_card_token") if settings.enable_action_card else None,
            "card_url": (
                f"{settings.public_base_url}/card/{session['last_card_token']}"
                if settings.enable_action_card and settings.public_base_url and session.get("last_card_token")
                else None
            ),
            "document": doc_data,
            "audit": audit_result,
            "eligibility": eligibility_result,
            "crowdfunding_kit": None,
            "playbooks": rendered_playbooks,
            "live_gov_notes": None,
        }

    # 5. RESOLVE EFFECTIVE ROUTING MODE STRICTLY FROM `response_mode`
    is_opd_only = bool(slots.get("is_opd_only"))
    missing_core = [
        s for s in CORE_INTAKE_SLOTS
        if slots.get(s) is None and s not in asked_slots
    ]
    # For under-70 patients whose card/income/occupation eligibility is still unknown,
    # ask 1 quick eligibility-card question BEFORE dumping scheme details!
    _age_val = slots.get("age")
    _is_under_70 = False
    if _age_val is not None:
        _age_str = str(_age_val).strip().lower()
        if _age_str in {"under_70", "under_60", "60_69"}:
            _is_under_70 = True
        else:
            try:
                _is_under_70 = int(float(_age_str)) < 70
            except (TypeError, ValueError):
                _is_under_70 = False
    _has_elig_card_info = bool(
        slots.get("ration_card_type")
        or slots.get("has_ration_card") is not None
        or slots.get("has_ayushman_card") is not None
        or slots.get("occupation_group")
    )
    if (
        not missing_core
        and _is_under_70
        and not _has_elig_card_info
        and "ration_card" not in asked_slots
    ):
        missing_core.append("ration_card")
    answering_clarification = bool(
        pending_action == "clarification"
        and not image_bytes
        and btn_kind != "slot"
        and direct_slot_updates.get("quote_inr") is None
    )
    has_audit_subject = bool(
        slots.get("procedure_id")
        or slots.get("procedure")
        or slots.get("quote_inr") is not None
        or slots.get("medicines")
        or doc_data
    )
    profile_only_without_topic = bool(
        not image_bytes
        and not has_existing_audit
        and not has_audit_subject
        and btn_kind != "slot"
        and not slots.get("hospital_name")
        and response_mode in {"run_or_update_audit", "collect_missing_context"}
    )

    if image_bytes:
        effective_mode = (
            "collect_missing_context"
            if (not is_opd_only and missing_core and len(asked_slots) < 3 and not has_existing_audit)
            else "run_or_update_audit"
        )
    elif btn_kind == "slot":
        effective_mode = (
            "collect_missing_context"
            if (not is_opd_only and missing_core and len(asked_slots) < 3)
            else "run_or_update_audit"
        )
    elif profile_only_without_topic:
        effective_mode = "direct_conversation"
        if parsed_dict is not None:
            parsed_dict["needs_clarification"] = True
            if not parsed_dict.get("clarifying_question_topic"):
                parsed_dict["clarifying_question_topic"] = (
                    "what help they need (hospital estimate audit, medicine prices, or scheme check)"
                )
    elif answering_clarification or response_mode == "direct_conversation":
        effective_mode = "direct_conversation"
    elif response_mode == "collect_missing_context":
        effective_mode = (
            "collect_missing_context"
            if (not is_opd_only and missing_core and len(asked_slots) < 3)
            else "run_or_update_audit"
        )
    else:
        # response_mode == "run_or_update_audit"
        if not has_existing_audit and not is_opd_only and missing_core and len(asked_slots) < 3:
            effective_mode = "collect_missing_context"
        else:
            effective_mode = "run_or_update_audit"

    # 6. BRANCH A — DIRECT CONVERSATION (Honest, flexible Q&A — NO audit re-dump, NO unrequested /card/)
    if effective_mode == "direct_conversation":
        audit_result = session.get("audit_result")
        eligibility_result = session.get("eligibility_result")
        needs_silent_refresh = bool(
            has_existing_audit
            and (
                direct_slot_updates.get("district")
                or direct_slot_updates.get("state")
                or direct_slot_updates.get("pincode")
                or direct_slot_updates.get("lat") is not None
                or direct_slot_updates.get("hospital_name")
                or direct_slot_updates.get("medicines")
                or direct_slot_updates.get("ration_card_type")
                or direct_slot_updates.get("occupation_group")
            )
        )
        if needs_silent_refresh:
            _, audit_result, eligibility_result = _run_audit_and_eligibility(doc_data, slots)
            store.save_session(
                phone,
                audit_result=audit_result,
                update_audit_result=True,
                eligibility_result=eligibility_result,
                update_eligibility_result=True,
            )

        kb_facts, crag_search_reason, unverified_kb_gaps = retrieve_conversational_kb_context(
            user_query=effective_query,
            slots=slots,
            existing_audit=audit_result,
            existing_eligibility=eligibility_result,
            hospital_verification=hospital_verification,
            parsed_procedure_id=parsed_procedure_id_now,
            parsed_procedure=parsed_procedure_now,
            parsed_medicines=parsed_medicines_now,
            parser_needs_live_search=parser_needs_live_search,
        )

        # CRAG Layer: when local KB doesn't cover the asked state/scheme/procedure/medicine
        # and we are NOT simply asking a clarifying question, run scoped .gov.in live search
        live_gov_notes_conv: Optional[Dict[str, Any]] = None
        if crag_search_reason and not needs_clarification:
            conv_state = (
                (eligibility_result or {}).get("resolved_profile", {}).get("state")
                or slots.get("state")
            )
            live_gov_notes_conv = search_live_gov_policy_gemini(
                effective_query,
                conv_state,
                settings,
                reason=crag_search_reason,
            )

        conv_reply = generate_conversational_reply(
            user_query=effective_query,
            history=session["history"],
            slots=slots,
            audit_result=audit_result,
            eligibility_result=eligibility_result,
            kb_facts=kb_facts,
            lang_code=active_lang,
            previous_lang=previous_lang,
            disclaimer_shown=disclaimer_already_shown,
            session_memory=session_memory,
            settings=settings,
            has_clinical_question=has_clinical_question,
            needs_clarification=needs_clarification,
            clarifying_question_topic=clarifying_question_topic,
            live_gov_notes=live_gov_notes_conv,
            unverified_kb_gaps=unverified_kb_gaps,
        )

        wa_text = conv_reply["whatsapp_text"]
        crowdfunding_kit = None
        if wants_crowdfunding and audit_result and eligibility_result and should_generate_crowdfunding_kit(
            wants_crowdfunding=True,
            audit_result=audit_result,
            eligibility_result=eligibility_result,
        ):
            crowdfunding_kit = generate_crowdfunding_kit_gemini(
                user_story=effective_query,
                doc_data=_build_audit_doc_from_slots(doc_data, slots),
                slots=slots,
                audit_result=audit_result,
                settings=settings,
            )
            wa_text += _format_crowdfunding_footer(crowdfunding_kit, active_lang)

        card_token_out = None
        card_url_out = None
        if settings.enable_action_card and wants_card_link and session.get("last_card_token"):
            card_token_out = session["last_card_token"]
            if settings.public_base_url:
                card_url_out = f"{settings.public_base_url}/card/{card_token_out}"
                card_header = get_section_header("audit_card", active_lang)
                wa_text += f"\n\n{card_header}\n{card_url_out}"

        is_opd_conv = bool((eligibility_result or {}).get("is_opd_only") or is_opd_only)
        mcq_out = (
            _action_mcq(
                active_lang,
                is_opd_only=is_opd_conv,
                completed_actions=completed_actions,
            )
            if (not needs_clarification and conv_reply.get("attach_action_buttons") and has_existing_audit)
            else None
        )

        updated_history = list(session["history"])
        updated_history.append({"role": "user", "text": effective_query[:500]})
        updated_history.append({"role": "assistant", "text": wa_text[:700]})
        next_stage = "FOLLOW_UP" if has_existing_audit else current_stage
        next_pending_action = "clarification" if needs_clarification else None
        saved = store.save_session(
            phone,
            stage=next_stage,
            lang_code=active_lang,
            asked_slots=asked_slots,
            pending_slot=None,
            update_pending_slot=True,
            pending_action=next_pending_action,
            update_pending_action=True,
            history=updated_history,
            disclaimer_shown=True,
        )

        return {
            "stage": next_stage,
            "response_mode": "direct_conversation",
            "intent": resolved_intent,
            "parsed": parsed_dict,
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "slots": saved["slots"],
            "asked_slots": asked_slots,
            "pending_slot": None,
            "pending_action": next_pending_action,
            "completed_actions": completed_actions,
            "covered_topics": covered_topics,
            "hospital_verification": hospital_verification,
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": True,
            "voice_script": conv_reply["voice_script"],
            "spoken_reply": conv_reply["voice_script"],
            "whatsapp_text": wa_text,
            "location_request": None,
            "interactive_mcq": mcq_out,
            "card_token": card_token_out,
            "card_url": card_url_out,
            "document": doc_data,
            "audit": audit_result,
            "eligibility": eligibility_result,
            "crowdfunding_kit": crowdfunding_kit,
            "live_gov_notes": live_gov_notes_conv,
            "needs_clarification": needs_clarification,
            "kb_facts": kb_facts,
            "self_check": conv_reply.get("self_check"),
            "verification": conv_reply.get("verification"),
        }

    # 7. BRANCH B — COLLECT MISSING CONTEXT (1 question/turn, zero scheme dump)
    if effective_mode == "collect_missing_context" and missing_core:
        next_slot = missing_core[0]  # 'state' first, then 'age'
        asked_slots_next = list(dict.fromkeys(asked_slots + [next_slot]))

        reply_pair = generate_intake_reply(
            user_query=effective_query,
            lang_code=active_lang,
            previous_lang=previous_lang,
            known_slots=slots,
            next_slot_to_ask=next_slot,  # type: ignore[arg-type]
            disclaimer_shown=disclaimer_already_shown,
            settings=settings,
            has_clinical_question=has_clinical_question,
        )

        updated_history = list(session["history"])
        updated_history.append({"role": "user", "text": effective_query[:500]})
        updated_history.append({"role": "assistant", "text": reply_pair["whatsapp_text"][:400]})
        saved = store.save_session(
            phone,
            stage="INTAKE",
            lang_code=active_lang,
            asked_slots=asked_slots_next,
            pending_slot=next_slot,
            update_pending_slot=True,
            pending_action=None,
            update_pending_action=True,
            history=updated_history,
            disclaimer_shown=True,
        )

        return {
            "stage": "INTAKE",
            "response_mode": "collect_missing_context",
            "intent": resolved_intent,
            "parsed": parsed_dict,
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "slots": saved["slots"],
            "asked_slots": asked_slots_next,
            "pending_slot": next_slot,
            "pending_action": None,
            "completed_actions": completed_actions,
            "covered_topics": covered_topics,
            "hospital_verification": hospital_verification,
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": True,
            "voice_script": reply_pair["voice_script"],
            "spoken_reply": reply_pair["voice_script"],
            "whatsapp_text": reply_pair["whatsapp_text"],
            "location_request": None,
            "interactive_mcq": _intake_mcq_for_slot(next_slot, active_lang, reply_pair["whatsapp_text"]),
            "card_token": None,
            "card_url": None,
            "document": doc_data,
            "audit": None,
            "eligibility": None,
            "crowdfunding_kit": None,
            "live_gov_notes": None,
        }

    # 8. BRANCH C — RUN OR UPDATE AUDIT (First audit OR genuinely new audit-changing facts/photo)
    audit_doc, audit_result, eligibility_result = _run_audit_and_eligibility(doc_data, slots)

    # Layer 3 Stale-While-Revalidate / KB-miss / Non-focus state live official search fallback
    live_gov_notes = None
    resolved_state = eligibility_result["resolved_profile"].get("state")
    freshness_summary = audit_result.get("freshness_summary") or {}
    proc_kb_miss = bool(not is_opd_only and slots.get("procedure") and not audit_result.get("matched_procedure"))
    scheme_kb_miss = bool(not is_opd_only and not eligibility_result.get("eligible_schemes"))

    live_reason: Optional[str] = None
    if freshness_summary.get("needs_live_check"):
        live_reason = "stale_record_refresh"
    elif resolved_state and resolved_state not in FOCUS_STATES:
        live_reason = "non_focus_state"
    elif proc_kb_miss or scheme_kb_miss:
        live_reason = "kb_miss"
    elif parser_needs_live_search:
        live_reason = "parser_requested_live_gov"

    if live_reason:
        live_gov_notes = search_live_gov_policy_gemini(
            effective_query,
            resolved_state,
            settings,
            reason=live_reason,
        )

    crowdfunding_kit = None
    needs_cf_kit = not is_opd_only and should_generate_crowdfunding_kit(
        wants_crowdfunding=wants_crowdfunding,
        audit_result=audit_result,
        eligibility_result=eligibility_result,
    )
    if needs_cf_kit:
        # Run audit reply + crowdfunding kit generation in parallel to save ~2-3s on >₹5L cases
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool:
            cf_future = pool.submit(
                generate_crowdfunding_kit_gemini,
                user_story=effective_query,
                doc_data=audit_doc,
                slots=slots,
                audit_result=audit_result,
                settings=settings,
            )
            audit_future = pool.submit(
                generate_audit_reply,
                user_query=effective_query,
                lang_code=active_lang,
                previous_lang=previous_lang,
                slots=slots,
                doc_data=audit_doc,
                audit_result=audit_result,
                eligibility_result=eligibility_result,
                history=session["history"],
                live_gov_notes=live_gov_notes,
                crowdfunding_kit={"available": True},
                disclaimer_shown=disclaimer_already_shown,
                settings=settings,
                hospital_verification=hospital_verification,
                session_memory=session_memory,
                has_clinical_question=has_clinical_question,
            )
            crowdfunding_kit = cf_future.result()
            reply_pair = audit_future.result()
    else:
        reply_pair = generate_audit_reply(
            user_query=effective_query,
            lang_code=active_lang,
            previous_lang=previous_lang,
            slots=slots,
            doc_data=audit_doc,
            audit_result=audit_result,
            eligibility_result=eligibility_result,
            history=session["history"],
            live_gov_notes=live_gov_notes,
            crowdfunding_kit=None,
            disclaimer_shown=disclaimer_already_shown,
            settings=settings,
            hospital_verification=hospital_verification,
            session_memory=session_memory,
            has_clinical_question=has_clinical_question,
        )

    is_opd_audit = bool(eligibility_result.get("is_opd_only") or is_opd_only)
    covered_topics_next = list(
        dict.fromkeys(
            covered_topics + ["cost_audit", "opd_medicines" if is_opd_audit else "scheme_eligibility"]
        )
    )

    card_token: Optional[str] = None
    card_url: Optional[str] = None
    if settings.enable_action_card:
        card_payload = {
            "lang_code": active_lang,
            "wants_crowdfunding": wants_crowdfunding,
            "user_query": effective_query,
            "document": audit_doc,
            "slots": slots,
            "audit": audit_result,
            "eligibility": eligibility_result,
            "crowdfunding_kit": crowdfunding_kit,
            "live_gov_notes": live_gov_notes,
            "freshness_summary": freshness_summary,
            "spoken_reply": reply_pair["voice_script"],
        }
        try:
            card_token = store.save_audit_card(phone, card_payload)
        except Exception:
            card_token = encode_card_token(card_payload)
        card_url = (
            f"{settings.public_base_url}/card/{card_token}"
            if settings.public_base_url
            else None
        )

    whatsapp_text = reply_pair["whatsapp_text"]
    if crowdfunding_kit:
        whatsapp_text += _format_crowdfunding_footer(crowdfunding_kit, active_lang)
    if not doc_data:
        photo_nudge = get_photo_nudge(active_lang)
        if photo_nudge:
            whatsapp_text += f"\n\n{photo_nudge}"
    if settings.enable_action_card and card_url:
        card_header = get_section_header("audit_card", active_lang)
        whatsapp_text += f"\n\n{card_header}\n{card_url}"

    updated_history = list(session["history"])
    updated_history.append({"role": "user", "text": effective_query[:500]})
    updated_history.append({"role": "assistant", "text": reply_pair["whatsapp_text"][:700]})
    saved = store.save_session(
        phone,
        stage="AUDIT",
        lang_code=active_lang,
        asked_slots=asked_slots,
        pending_slot=None,
        update_pending_slot=True,
        pending_action=None,
        update_pending_action=True,
        completed_actions=completed_actions,
        covered_topics=covered_topics_next,
        audit_result=audit_result,
        update_audit_result=True,
        eligibility_result=eligibility_result,
        update_eligibility_result=True,
        history=updated_history,
        last_card_token=card_token,
        disclaimer_shown=True,
    )

    return {
        "stage": "AUDIT",
        "response_mode": "run_or_update_audit",
        "intent": resolved_intent,
        "parsed": parsed_dict,
        "lang_code": active_lang,
        "previous_lang": previous_lang,
        "tts_speaker": get_speaker_for_lang(active_lang, settings),
        "slots": saved["slots"],
        "asked_slots": asked_slots,
        "pending_slot": None,
        "pending_action": None,
        "completed_actions": completed_actions,
        "covered_topics": covered_topics_next,
        "hospital_verification": hospital_verification,
        "disclaimer_shown_before_turn": disclaimer_already_shown,
        "disclaimer_shown": True,
        "voice_script": reply_pair["voice_script"],
        "spoken_reply": reply_pair["voice_script"],
        "whatsapp_text": whatsapp_text,
        "location_request": None,
        "interactive_mcq": _action_mcq(
            active_lang,
            is_opd_only=is_opd_audit,
            completed_actions=completed_actions,
        ),
        "card_token": card_token,
        "card_url": card_url,
        "document": audit_doc,
        "audit": audit_result,
        "eligibility": eligibility_result,
        "crowdfunding_kit": crowdfunding_kit,
        "live_gov_notes": live_gov_notes,
        "freshness_summary": freshness_summary,
        "self_check": reply_pair.get("self_check"),
        "verification": reply_pair.get("verification"),
    }


def _build_audit_doc_from_slots(
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    merged = dict(doc_data) if doc_data else {}
    if slots.get("is_opd_only"):
        merged["is_opd_only"] = True
    if slots.get("procedure_id") and not merged.get("procedure_id"):
        merged["procedure_id"] = slots["procedure_id"]
    if slots.get("procedure") and not merged.get("diagnosis_or_procedure"):
        merged["diagnosis_or_procedure"] = slots["procedure"]
    if slots.get("quote_inr") is not None and merged.get("quoted_amount_inr") is None:
        merged["quoted_amount_inr"] = slots["quote_inr"]
    if slots.get("state") and not merged.get("state"):
        merged["state"] = slots["state"]
    if slots.get("district") and not merged.get("district"):
        merged["district"] = slots["district"]
    if slots.get("hospital_name"):
        merged["hospital_or_city"] = ", ".join(
            filter(None, [slots.get("hospital_name"), slots.get("district"), slots.get("state")])
        )
    elif slots.get("district") or slots.get("state"):
        if not merged.get("hospital_or_city"):
            merged["hospital_or_city"] = ", ".join(
                filter(None, [slots.get("district"), slots.get("state")])
            )
    if slots.get("medicines"):
        meds = list(merged.get("medicines") or [])
        for m in slots["medicines"]:
            if m and m not in meds:
                meds.append(m)
        merged["medicines"] = meds
    return merged or None


_FALLBACK_CITY_STATE_HINTS: Tuple[Tuple[str, str, Optional[str]], ...] = (
    ("pune", "Maharashtra", "Pune"),
    ("पुणे", "Maharashtra", "Pune"),
    ("पुण्यात", "Maharashtra", "Pune"),
    ("mumbai", "Maharashtra", "Mumbai"),
    ("मुंबई", "Maharashtra", "Mumbai"),
    ("nagpur", "Maharashtra", "Nagpur"),
    ("नागपुर", "Maharashtra", "Nagpur"),
    ("nashik", "Maharashtra", "Nashik"),
    ("thane", "Maharashtra", "Thane"),
    ("महाराष्ट्र", "Maharashtra", None),
    ("ahmedabad", "Gujarat", "Ahmedabad"),
    ("अहमदाबाद", "Gujarat", "Ahmedabad"),
    ("અમદાવાદ", "Gujarat", "Ahmedabad"),
    ("surat", "Gujarat", "Surat"),
    ("vadodara", "Gujarat", "Vadodara"),
    ("rajkot", "Gujarat", "Rajkot"),
    ("ગુજરાત", "Gujarat", None),
    ("bengaluru", "Karnataka", "Bengaluru"),
    ("bangalore", "Karnataka", "Bengaluru"),
    ("ಬೆಂಗಳೂರಿ", "Karnataka", "Bengaluru"),
    ("mysuru", "Karnataka", "Mysuru"),
    ("mysore", "Karnataka", "Mysuru"),
    ("hubli", "Karnataka", "Hubli-Dharwad"),
    ("mangaluru", "Karnataka", "Mangaluru"),
    ("ಕರ್ನಾಟಕ", "Karnataka", None),
    ("jaipur", "Rajasthan", "Jaipur"),
    ("जयपुर", "Rajasthan", "Jaipur"),
    ("jodhpur", "Rajasthan", "Jodhpur"),
    ("udaipur", "Rajasthan", "Udaipur"),
    ("kota", "Rajasthan", "Kota"),
    ("indore", "Madhya Pradesh", "Indore"),
    ("इंदौर", "Madhya Pradesh", "Indore"),
    ("bhopal", "Madhya Pradesh", "Bhopal"),
    ("भोपाल", "Madhya Pradesh", "Bhopal"),
    ("gwalior", "Madhya Pradesh", "Gwalior"),
    ("jabalpur", "Madhya Pradesh", "Jabalpur"),
    ("patna", "Bihar", "Patna"),
    ("पटना", "Bihar", "Patna"),
    ("gaya", "Bihar", "Gaya"),
    ("muzaffarpur", "Bihar", "Muzaffarpur"),
    ("lucknow", "Uttar Pradesh", "Lucknow"),
    ("लखनऊ", "Uttar Pradesh", "Lucknow"),
    ("varanasi", "Uttar Pradesh", "Varanasi"),
    ("kanpur", "Uttar Pradesh", "Kanpur"),
    ("agra", "Uttar Pradesh", "Agra"),
    ("prayagraj", "Uttar Pradesh", "Prayagraj"),
    ("noida", "Uttar Pradesh", "Gautam Buddha Nagar"),
    ("ranchi", "Jharkhand", "Ranchi"),
    ("रांची", "Jharkhand", "Ranchi"),
    ("jamshedpur", "Jharkhand", "East Singhbhum"),
    ("dhanbad", "Jharkhand", "Dhanbad"),
    ("kolkata", "West Bengal", "Kolkata"),
    ("कोलकाता", "West Bengal", "Kolkata"),
    ("howrah", "West Bengal", "Howrah"),
    ("siliguri", "West Bengal", "Darjeeling"),
    ("chennai", "Tamil Nadu", "Chennai"),
    ("coimbatore", "Tamil Nadu", "Coimbatore"),
    ("madurai", "Tamil Nadu", "Madurai"),
    ("hyderabad", "Telangana", "Hyderabad"),
    ("warangal", "Telangana", "Warangal"),
    ("visakhapatnam", "Andhra Pradesh", "Visakhapatnam"),
    ("vijayawada", "Andhra Pradesh", "Krishna"),
    ("tirupati", "Andhra Pradesh", "Tirupati"),
    ("bhubaneswar", "Odisha", "Khordha"),
    ("cuttack", "Odisha", "Cuttack"),
    ("guwahati", "Assam", "Kamrup Metropolitan"),
    ("thiruvananthapuram", "Kerala", "Thiruvananthapuram"),
    ("kochi", "Kerala", "Ernakulam"),
    ("kozhikode", "Kerala", "Kozhikode"),
    ("ludhiana", "Punjab", "Ludhiana"),
    ("amritsar", "Punjab", "Amritsar"),
    ("jalandhar", "Punjab", "Jalandhar"),
    ("gurugram", "Haryana", "Gurugram"),
    ("gurgaon", "Haryana", "Gurugram"),
    ("faridabad", "Haryana", "Faridabad"),
    ("rohtak", "Haryana", "Rohtak"),
    ("raipur", "Chhattisgarh", "Raipur"),
    ("bilaspur", "Chhattisgarh", "Bilaspur"),
    ("dehradun", "Uttarakhand", "Dehradun"),
    ("haldwani", "Uttarakhand", "Nainital"),
    ("shimla", "Himachal Pradesh", "Shimla"),
    ("srinagar", "Jammu and Kashmir", "Srinagar"),
    ("jammu", "Jammu and Kashmir", "Jammu"),
    ("leh", "Ladakh", "Leh"),
    ("panaji", "Goa", "North Goa"),
    ("chandigarh", "Chandigarh", "Chandigarh"),
    ("new delhi", "Delhi", "New Delhi"),
    ("delhi", "Delhi", "New Delhi"),
    ("imphal", "Manipur", "Imphal West"),
    ("shillong", "Meghalaya", "East Khasi Hills"),
    ("agartala", "Tripura", "West Tripura"),
    ("aizawl", "Mizoram", "Aizawl"),
    ("kohima", "Nagaland", "Kohima"),
    ("itanagar", "Arunachal Pradesh", "Papum Pare"),
    ("gangtok", "Sikkim", "East Sikkim"),
    ("puducherry", "Puducherry", "Puducherry"),
    ("pondicherry", "Puducherry", "Puducherry"),
    ("port blair", "Andaman and Nicobar Islands", "South Andaman"),
)

_FALLBACK_PROC_HINTS: Tuple[Tuple[str, str], ...] = (
    ("मोतीबिंदू", "ophth_cataract"),
    ("मोतियाबिंद", "ophth_cataract"),
    ("મોતિયો", "ophth_cataract"),
    ("ಕಣ್ಣಿನ ಪೊರೆ", "ophth_cataract"),
    ("બાયપાસ", "cardiac_cabg"),
    ("बायपास", "cardiac_cabg"),
    ("ಬೈಪಾಸ್", "cardiac_cabg"),
    ("एंजियोप्लास्टी", "cardiac_ptca"),
    ("એન્જિયોપ્લાસ્ટી", "cardiac_ptca"),
    ("ಆಂಜಿಯೋಪ್ಲಾಸ್ಟಿ", "cardiac_ptca"),
    ("डायलिसिस", "nephro_dialysis"),
    ("ડાયલિસિસ", "nephro_dialysis"),
    ("ಡಯಾಲಿಸಿಸ್", "nephro_dialysis"),
    ("कीमोथेरेपी", "onco_chemotherapy"),
    ("કિમોથેરાપી", "onco_chemotherapy"),
    ("ಕಿಮೊಥೆರಪಿ", "onco_chemotherapy"),
    ("गुडघा", "ortho_tkr"),
    ("घुटना", "ortho_tkr"),
    ("ઘૂંટણ", "ortho_tkr"),
    ("पित्त", "gen_gallbladder"),
    ("પિત્તાશય", "gen_gallbladder"),
)

_FALLBACK_AGE_RE = re.compile(
    r"(?:(?:age\s*[:=]?\s*|is\s+|वय\s+|उम्र\s+|ઉંમર\s+|ವಯಸ್ಸು\s+)([1-9]\d)\b|"
    r"\b([1-9]\d)\s*(?:yrs?|years?|yo|साल|वर्ष|વર્ષ|ವರ್ಷ)\b)",
    re.IGNORECASE,
)
_FALLBACK_LAKH_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|लाख|લાખ|ಲಕ್ಷ)\b",
    re.IGNORECASE,
)
_FALLBACK_THOUSAND_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:thousand|k|हजार|हज़ार|હજાર|ಸಾವಿರ)\b",
    re.IGNORECASE,
)
_FALLBACK_REFUSAL_RE = re.compile(
    r"\b(refus|deny|denied|deposit|cash\s+demand|not\s+accept|reject|इंकार|मना|डिपॉजिट)\b",
    re.IGNORECASE,
)
_FALLBACK_MEDICAL_EMERGENCY_RE = re.compile(
    r"\b(chest\s+pain|heart\s+attack|bleeding\s+heavily|unconscious|can't\s+breathe|dosage|should\s+i\s+take|double\s+dose)\b",
    re.IGNORECASE,
)

_FALLBACK_COPY: Dict[str, Dict[str, str]] = {
    "en-IN": {
        "benchmark": "PM-JAY HBP 2022 benchmark",
        "quoted": "Quoted amount",
        "schemes": "Likely eligible schemes",
        "hospitals": "Nearby empanelled hospitals",
        "refusal": "Cashless refusal rights: Request a written denial from the Arogyamitra desk and call PM-JAY helpline 14555 immediately.",
        "card": "Action Card",
        "generic": "Raahat verified Knowledge Base is ready. Share procedure name, quoted amount, state/PIN, and patient age — or use /offline. PM-JAY Helpline: 14555 | Jan Aushadhi: 1800-180-8080",
    },
    "hi-IN": {
        "benchmark": "PM-JAY HBP 2022 सरकारी दर",
        "quoted": "अस्पताल का अनुमान",
        "schemes": "संभावित पात्र योजनाएं",
        "hospitals": "नजदीकी पैनल अस्पताल",
        "refusal": "कैशलेस से मना करने पर आरोग्यमित्र डेस्क से लिखित इनकार मांगें और तुरंत PM-JAY हेल्पलाइन 14555 पर कॉल करें।",
        "card": "एक्शन कार्ड",
        "generic": "राहत का सत्यापित डेटाबेस तैयार है। कृपया इलाज का नाम, अनुमानित खर्च, राज्य/पिनकोड और उम्र बताएं — या /offline उपयोग करें। PM-JAY हेल्पलाइन: 14555",
    },
    "mr-IN": {
        "benchmark": "PM-JAY HBP 2022 सरकारी दर",
        "quoted": "रुग्णालयाचा अंदाज",
        "schemes": "संभाव्य पात्र योजना",
        "hospitals": "जवळची पॅनेल रुग्णालये",
        "refusal": "कॅशलेस नाकारल्यास आरोग्यमित्र डेस्ककडून लेखी नकार घ्या आणि तात्काळ PM-JAY हेल्पलाइन 14555 वर कॉल करा.",
        "card": "ॲक्शन कार्ड",
        "generic": "राहतचा सत्यापित डेटाबेस तयार आहे. कृपया शस्त्रक्रियेचे नाव, खर्च, राज्य/पिनकोड आणि वय सांगा — किंवा /offline वापरा. PM-JAY हेल्पलाइन: 14555",
    },
    "gu-IN": {
        "benchmark": "PM-JAY HBP 2022 સરકારી દર",
        "quoted": "હોસ્પિટલનો અંદાજ",
        "schemes": "સંભવિત પાત્ર યોજનાઓ",
        "hospitals": "નજીકની પેનલ હોસ્પિટલો",
        "refusal": "કેશલેસ ના પાડે તો આરોગ્યમિત્ર ડેસ્ક પાસેથી લેખિત ઇનકાર લો અને તરત PM-JAY હેલ્પલાઇન 14555 પર કૉલ કરો.",
        "card": "એક્શન કાર્ડ",
        "generic": "રાહતનો ચકાસાયેલ ડેટાબેઝ તૈયાર છે. કૃપા કરીને સારવારનું નામ, અંદાજિત ખર્ચ, રાજ્ય/પિનકોડ અને ઉંમર જણાવો — અથવા /offline વાપરો. PM-JAY હેલ્પલાઇન: 14555",
    },
    "kn-IN": {
        "benchmark": "PM-JAY HBP 2022 ಸರ್ಕಾರಿ ದರ",
        "quoted": "ಆಸ್ಪತ್ರೆಯ ಅಂದಾಜು",
        "schemes": "ಅರ್ಹ ಸರ್ಕಾರಿ ಯೋಜನೆಗಳು",
        "hospitals": "ಹತ್ತಿರದ ಪ್ಯಾನಲ್ ಆಸ್ಪತ್ರೆಗಳು",
        "refusal": "ಕ್ಯಾಶ್‌ಲೆಸ್ ನಿರಾಕರಿಸಿದರೆ ಆರೋಗ್ಯಮಿತ್ರ ಡೆಸ್ಕ್‌ನಿಂದ ಲಿಖಿತ ನಿರಾಕರಣೆ ಕೇಳಿ ಮತ್ತು ತಕ್ಷಣ PM-JAY ಸಹಾಯವಾಣಿ 14555 ಗೆ ಕರೆ ಮಾಡಿ.",
        "card": "ಆ್ಯಕ್ಷನ್ ಕಾರ್ಡ್",
        "generic": "ರಾಹತ್ ಪರಿಶೀಲಿಸಿದ ಡೇಟಾಬೇಸ್ ಸಿದ್ಧವಾಗಿದೆ. ಚಿಕಿತ್ಸೆಯ ಹೆಸರು, ಅಂದಾಜು ವೆಚ್ಚ, ರಾಜ್ಯ/ಪಿನ್‌ಕೋಡ್ ಮತ್ತು ವಯಸ್ಸು ತಿಳಿಸಿ — ಅಥವಾ /offline ಬಳಸಿ. PM-JAY ಸಹಾಯವಾಣಿ: 14555",
    },
}


def _infer_script_lang(
    text: str,
    explicit_lang: Optional[str],
    fallback: str = "en-IN",
    *,
    has_prior: bool = False,
) -> str:
    if explicit_lang in SUPPORTED_LANGS:
        return explicit_lang
    t = text or ""
    if re.search(r"[\u0A80-\u0AFF]", t):
        return "gu-IN"
    if re.search(r"[\u0C80-\u0CFF]", t):
        return "kn-IN"
    if re.search(r"[\u0B80-\u0BFF]", t):
        return "ta-IN"
    if re.search(r"[\u0C00-\u0C7F]", t):
        return "te-IN"
    if re.search(r"[\u0D00-\u0D7F]", t):
        return "ml-IN"
    if re.search(r"[\u0A00-\u0A7F]", t):
        return "pa-IN"
    if re.search(r"[\u0B00-\u0B7F]", t):
        return "od-IN"
    if re.search(r"[\u0980-\u09FF]", t):
        if any(ch in t for ch in ("ৰ", "ৱ")):
            return "as-IN"
        return "bn-IN"
    if re.search(r"[\u0600-\u06FF]", t):
        return "ur-IN"
    if re.search(r"[\u1C50-\u1C7F]", t):
        return "sat-IN"
    if re.search(r"[\uABC0-\uABFF]", t):
        return "mni-IN"
    if re.search(r"[\u0900-\u097F]", t):
        if any(w in t for w in ("आहे", "माझ्या", "पुण्यात", "आईचे", "सांगितले", "साठी", "करा")):
            return "mr-IN"
        return "hi-IN"
    if re.search(r"[A-Za-z]{3,}", t) and not has_prior:
        return "en-IN"
    return fallback if fallback in SUPPORTED_LANGS else "en-IN"


def _build_deterministic_rate_limit_fallback(
    *,
    phone: str,
    user_query: str,
    lang_code: Optional[str],
    store: SessionStore,
    settings: Settings,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
) -> Dict[str, Any]:
    """Pure-Python (~2ms) verified KB fallback when Gemini hits 429 during high concurrency."""
    raw_query = (user_query or "").strip()
    sess = store.get_session(phone)
    slots: Dict[str, Any] = dict(sess.get("slots") or {})
    has_prior = bool(sess.get("history") or sess.get("audit_result") or sess.get("doc"))
    resolved_lang = _infer_script_lang(
        raw_query, lang_code, sess.get("lang") or "en-IN", has_prior=has_prior
    )
    copy = _FALLBACK_COPY.get(resolved_lang, _FALLBACK_COPY["en-IN"])
    q_low = raw_query.lower()

    # Strict zero-medical-advice guard even in deterministic fallback
    if _FALLBACK_MEDICAL_EMERGENCY_RE.search(raw_query):
        msg = (
            "Raahat cannot give medical or dosage advice. "
            "If this is an emergency, please call 108 (Ambulance) or visit the nearest hospital immediately, "
            "or consult your treating doctor."
        )
        return {
            "stage": sess.get("stage") or "INTAKE",
            "response_mode": "medical_advice",
            "intent": "medical_advice",
            "parsed": None,
            "lang_code": resolved_lang,
            "tts_speaker": get_speaker_for_lang(resolved_lang, settings),
            "slots": slots,
            "asked_slots": list(sess.get("asked_slots") or []),
            "pending_slot": None,
            "pending_action": None,
            "completed_actions": list(sess.get("completed_actions") or []),
            "covered_topics": list(sess.get("covered_topics") or []),
            "voice_script": msg,
            "spoken_reply": msg,
            "whatsapp_text": msg,
            "location_request": None,
            "interactive_mcq": None,
            "card_url": None,
            "card_token": None,
            "document": sess.get("doc"),
            "audit": sess.get("audit_result"),
            "eligibility": sess.get("eligibility_result"),
            "crowdfunding_kit": None,
            "live_gov_notes": None,
            "rate_limited_fallback": True,
        }

    # Lightweight deterministic slot extraction from raw query
    pin = _extract_indian_pincode(raw_query)
    if pin:
        slots["pincode"] = pin
        p_state, p_dist = resolve_indian_pincode(pin)
        if p_state:
            slots["state"] = p_state
        if p_dist:
            slots["district"] = p_dist

    if lat is not None and lng is not None:
        slots["lat"] = lat
        slots["lng"] = lng
        g_state, g_dist = infer_location_from_coords(lat, lng)
        if g_state:
            slots["state"] = g_state
        if g_dist:
            slots["district"] = g_dist

    for kw, st, dist in _FALLBACK_CITY_STATE_HINTS:
        if kw in q_low or kw in raw_query:
            slots["state"] = st
            if dist:
                slots["district"] = dist
            break

    if not slots.get("state"):
        for st in sorted(FOCUS_STATES, key=len, reverse=True):
            st_low = st.lower()
            if re.search(rf"\b{re.escape(st_low)}\b", q_low):
                slots["state"] = st
                break

    hinted_proc_id: Optional[str] = None
    for kw, pid in _FALLBACK_PROC_HINTS:
        if kw in raw_query or kw in q_low:
            hinted_proc_id = pid
            break

    age_m = _FALLBACK_AGE_RE.search(raw_query)
    if age_m:
        age_str = age_m.group(1) or age_m.group(2)
        if age_str:
            slots["age"] = int(age_str)
    elif "70+" in raw_query or "70 plus" in q_low:
        slots.setdefault("age", 70)

    lakh_m = _FALLBACK_LAKH_RE.search(raw_query)
    if lakh_m:
        slots["quote_inr"] = float(lakh_m.group(1)) * 100000.0
    else:
        th_m = _FALLBACK_THOUSAND_RE.search(raw_query)
        if th_m:
            slots["quote_inr"] = float(th_m.group(1)) * 1000.0

    if "bpl" in q_low:
        slots["ration_card_type"] = "BPL"
        slots["ration_card"] = True
    elif "ayushman" in q_low or "आयुष्मान" in raw_query:
        slots["has_ayushman_card"] = True

    kb_facts, _, _ = retrieve_conversational_kb_context(
        user_query=raw_query,
        slots=slots,
        existing_audit=sess.get("audit_result"),
        existing_eligibility=sess.get("eligibility_result"),
        hospital_verification={},
        parsed_procedure_id=hinted_proc_id,
    )
    matched_proc = kb_facts.get("matched_procedure")
    matched_meds = kb_facts.get("matched_medicines") or []

    audit_result: Optional[Dict[str, Any]] = None
    eligibility_result: Optional[Dict[str, Any]] = None
    card_token: Optional[str] = None
    card_url: Optional[str] = None

    if matched_proc:
        slots["procedure_id"] = matched_proc.get("id")
        slots["procedure"] = matched_proc.get("name")
        _, audit_result, eligibility_result = _run_audit_and_eligibility(
            sess.get("doc"), slots
        )
        if settings.enable_action_card:
            card_payload = {
                "lang_code": resolved_lang,
                "procedure": matched_proc.get("name"),
                "quote_inr": slots.get("quote_inr"),
                "audit": audit_result,
                "eligibility": eligibility_result,
                "slots": slots,
            }
            try:
                card_token = store.save_audit_card(phone, card_payload)
                base_url = (settings.public_base_url or "").rstrip("/")
                card_url = f"{base_url}/card/{card_token}" if base_url else f"/card/{card_token}"
            except Exception:
                try:
                    card_token = encode_card_token(card_payload)
                    base_url = (settings.public_base_url or "").rstrip("/")
                    card_url = f"{base_url}/card/{card_token}" if base_url else f"/card/{card_token}"
                except Exception:
                    card_token = None
                    card_url = None
    elif slots.get("state") or slots.get("age") is not None:
        eligibility_result = evaluate_eligibility(slots, {}, sess.get("doc"))

    lines: List[str] = []
    voice_parts: List[str] = []

    if matched_proc:
        pkg_range = matched_proc.get("pmjay_package_range_inr") or [None, None]
        lo = pkg_range[0] if len(pkg_range) > 0 else matched_proc.get("pmjay_min_inr")
        hi = pkg_range[1] if len(pkg_range) > 1 else matched_proc.get("pmjay_max_inr")
        pname = matched_proc.get("name")
        if lo is not None and hi is not None:
            lines.append(f"• {pname} ({copy['benchmark']}): ₹{int(lo):,} – ₹{int(hi):,}")
            voice_parts.append(f"{pname}: {int(lo)} to {int(hi)} rupees.")
        if slots.get("quote_inr") and audit_result:
            q_val = int(slots["quote_inr"])
            verdict = audit_result.get("cost_status") or audit_result.get("verdict") or "reviewed"
            lines.append(f"• {copy['quoted']}: ₹{q_val:,} ({verdict})")

    if matched_meds:
        for med in matched_meds[:4]:
            salt = med.get("display_salt") or med.get("generic_salt") or "Generic"
            ja = med.get("jan_aushadhi_mrp_inr") or med.get("best_price_inr")
            br = med.get("typical_branded_inr")
            if ja is not None:
                save_str = f" (vs ~₹{int(br)} branded)" if br else ""
                lines.append(f"• {salt}: Jan Aushadhi ₹{ja}{save_str}")
        voice_parts.append("Verified Jan Aushadhi generic prices are listed in the message.")

    if eligibility_result:
        schemes = eligibility_result.get("eligible_schemes") or []
        if schemes:
            top_names = ", ".join(s.get("name") or s.get("short_code") or "" for s in schemes[:3] if s)
            lines.append(f"• {copy['schemes']}: {top_names}")
            voice_parts.append(f"{copy['schemes']}: {top_names}.")
        hosps = eligibility_result.get("nearby_hospitals") or []
        if hosps:
            h_names = ", ".join(h.get("name") or "" for h in hosps[:2] if h)
            lines.append(f"• {copy['hospitals']}: {h_names}")

    if _FALLBACK_REFUSAL_RE.search(raw_query):
        lines.append(f"• {copy['refusal']}")
        voice_parts.append(copy["refusal"])

    if not lines:
        lines.append(f"• {copy['generic']}")
        voice_parts.append(copy["generic"])

    if card_url:
        lines.append(f"• {copy['card']}: {card_url}")

    whatsapp_text = "\n".join(lines)
    voice_script = " ".join(voice_parts)[:300] or whatsapp_text[:300]

    store.save_session(
        phone,
        stage="AUDITED" if audit_result else (sess.get("stage") or "INTAKE"),
        lang_code=resolved_lang,
        slots=slots,
        audit_result=audit_result,
        update_audit_result=audit_result is not None,
        eligibility_result=eligibility_result,
        update_eligibility_result=eligibility_result is not None,
        last_card_token=card_token or sess.get("last_card_token"),
    )

    return {
        "stage": "AUDITED" if audit_result else (sess.get("stage") or "INTAKE"),
        "response_mode": "deterministic_fallback",
        "intent": "healthcare_navigation",
        "parsed": None,
        "lang_code": resolved_lang,
        "tts_speaker": get_speaker_for_lang(resolved_lang, settings),
        "slots": slots,
        "asked_slots": list(sess.get("asked_slots") or []),
        "pending_slot": None,
        "pending_action": None,
        "completed_actions": list(sess.get("completed_actions") or []),
        "covered_topics": list(sess.get("covered_topics") or []),
        "voice_script": voice_script,
        "spoken_reply": voice_script,
        "whatsapp_text": whatsapp_text,
        "location_request": None,
        "interactive_mcq": None,
        "card_url": card_url,
        "card_token": card_token,
        "document": sess.get("doc"),
        "audit": audit_result,
        "eligibility": eligibility_result,
        "crowdfunding_kit": None,
        "live_gov_notes": None,
        "rate_limited_fallback": True,
    }
