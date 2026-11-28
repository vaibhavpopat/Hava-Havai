"""Raahat Hybrid Orchestration Pipeline:
  - Voice I/O: Sarvam AI (saaras:v4 STT + bulbul:v4-flash TTS)
  - First-pass Request Parser: Gemini Structured Outputs (parse_request on GEMINI_PARSER_MODEL)
  - Vision OCR & Grounded Generation: Gemini (GEMINI_MODEL with low thinking)
  - Hard-gated Deterministic Engine: audit.py & eligibility.py ONLY run for healthcare_navigation / doc_followup
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.engine.audit import audit_medical_context
from app.engine.crowdfunding import should_generate_crowdfunding_kit
from app.engine.eligibility import evaluate_eligibility, extract_slots_heuristically
from app.services.llm_gemini import (
    extract_medical_document_gemini,
    generate_crowdfunding_kit_gemini,
    generate_healthcare_reply,
    generate_non_navigation_reply,
    parse_request,
    search_live_gov_policy_gemini,
)
from app.services.sarvam import get_speaker_for_lang
from app.storage.card_codec import encode_card_token
from app.storage.sessions import SessionStore

logger = logging.getLogger(__name__)

FOCUS_STATES = {"Karnataka", "Maharashtra", "Gujarat"}
RESET_COMMANDS = {"reset", "/reset", "restart", "clear", "new case"}
HEALTHCARE_INTENTS = {"healthcare_navigation", "doc_followup"}

# Localized WhatsApp Interactive MCQ prompts & quick-reply buttons (titles <= 20 chars per Meta limit)
MCQ_PROMPTS: Dict[str, Dict[str, Any]] = {
    "hi-IN": {
        "ask_age": (
            "सही सरकारी योजना जाँचने के लिए बताएं — मरीज की उम्र क्या है?",
            [
                {"id": "age_70_plus", "title": "70+ वर्ष (मुफ्त ₹5L)"},
                {"id": "age_under_70", "title": "70 वर्ष से कम"},
                {"id": "find_hospitals", "title": "नज़दीकी अस्पताल"},
            ],
        ),
        "ask_state": (
            "राज्य योजना और नज़दीकी अस्पताल देखने के लिए राज्य चुनें:",
            [
                {"id": "state_mh", "title": "महाराष्ट्र"},
                {"id": "state_ka", "title": "कर्नाटक"},
                {"id": "state_gj", "title": "गुजरात"},
            ],
        ),
        "quick_actions": (
            "आगे क्या मदद चाहिए? नीचे विकल्प चुनें:",
            [
                {"id": "docs_needed", "title": "ज़रूरी दस्तावेज़"},
                {"id": "find_hospitals", "title": "नज़दीकी अस्पताल"},
                {"id": "crowdfund_help", "title": "क्राउडफंडिंग मदद"},
            ],
        ),
    },
    "mr-IN": {
        "ask_age": (
            "योग्य सरकारी योजना तपासण्यासाठी रुग्णाचे वय निवडा:",
            [
                {"id": "age_70_plus", "title": "70+ वर्षे (मोफत ₹5L)"},
                {"id": "age_under_70", "title": "70 वर्षांखालील"},
                {"id": "find_hospitals", "title": "जवळची रुग्णालये"},
            ],
        ),
        "ask_state": (
            "राज्य योजना आणि रुग्णालयांसाठी राज्य निवडा:",
            [
                {"id": "state_mh", "title": "महाराष्ट्र"},
                {"id": "state_ka", "title": "कर्नाटक"},
                {"id": "state_gj", "title": "गुजरात"},
            ],
        ),
        "quick_actions": (
            "पुढील मदतीसाठी पर्याय निवडा:",
            [
                {"id": "docs_needed", "title": "लागणारी कागदपत्रे"},
                {"id": "find_hospitals", "title": "जवळची रुग्णालये"},
                {"id": "crowdfund_help", "title": "क्राउडफंडिंग मदत"},
            ],
        ),
    },
    "kn-IN": {
        "ask_age": (
            "ಸರಿಯಾದ ಸರ್ಕಾರಿ ಯೋಜನೆ ಪರಿಶೀಲಿಸಲು ರೋಗಿಯ ವಯಸ್ಸು ಆಯ್ಕೆಮಾಡಿ:",
            [
                {"id": "age_70_plus", "title": "70+ ವರ್ಷ (ಉಚಿತ ₹5L)"},
                {"id": "age_under_70", "title": "70 ವರ್ಷದೊಳಗೆ"},
                {"id": "find_hospitals", "title": "ಹತ್ತಿರದ ಆಸ್ಪತ್ರೆ"},
            ],
        ),
        "ask_state": (
            "ರಾಜ್ಯ ಯೋಜನೆ ಮತ್ತು ಆಸ್ಪತ್ರೆಗಳಿಗಾಗಿ ರಾಜ್ಯ ಆಯ್ಕೆಮಾಡಿ:",
            [
                {"id": "state_ka", "title": "ಕರ್ನಾಟಕ"},
                {"id": "state_mh", "title": "ಮಹಾರಾಷ್ಟ್ರ"},
                {"id": "state_gj", "title": "ಗುಜರಾತ್"},
            ],
        ),
        "quick_actions": (
            "ಮುಂದಿನ ಸಹಾಯಕ್ಕಾಗಿ ಆಯ್ಕೆಮಾಡಿ:",
            [
                {"id": "docs_needed", "title": "ಬೇಕಾದ ದಾಖಲೆಗಳು"},
                {"id": "find_hospitals", "title": "ಹತ್ತಿರದ ಆಸ್ಪತ್ರೆ"},
                {"id": "crowdfund_help", "title": "ಕ್ರೌಡ್‌ಫಂಡಿಂಗ್"},
            ],
        ),
    },
    "gu-IN": {
        "ask_age": (
            "સાચી સરકારી યોજના તપાસવા દર્દીની ઉંમર પસંદ કરો:",
            [
                {"id": "age_70_plus", "title": "70+ વર્ષ (મફત ₹5L)"},
                {"id": "age_under_70", "title": "70 વર્ષથી ઓછી"},
                {"id": "find_hospitals", "title": "નજીકની હોસ્પિટલ"},
            ],
        ),
        "ask_state": (
            "રાજ્ય યોજના અને હોસ્પિટલ માટે રાજ્ય પસંદ કરો:",
            [
                {"id": "state_gj", "title": "ગુજરાત"},
                {"id": "state_mh", "title": "મહારાષ્ટ્ર"},
                {"id": "state_ka", "title": "કર્ણાટક"},
            ],
        ),
        "quick_actions": (
            "આગળ કઈ મદદ જોઈએ? વિકલ્પ પસંદ કરો:",
            [
                {"id": "docs_needed", "title": "જરૂરી દસ્તાવેજો"},
                {"id": "find_hospitals", "title": "નજીકની હોસ્પિટલ"},
                {"id": "crowdfund_help", "title": "ક્રાઉડફંડિંગ મદદ"},
            ],
        ),
    },
    "en-IN": {
        "ask_age": (
            "Quick check to unlock free coverage — what is the patient's age?",
            [
                {"id": "age_70_plus", "title": "70+ yrs (Free ₹5L)"},
                {"id": "age_under_70", "title": "Under 70 years"},
                {"id": "find_hospitals", "title": "Nearby Hospitals"},
            ],
        ),
        "ask_state": (
            "Select state to check state health schemes & empanelled hospitals:",
            [
                {"id": "state_ka", "title": "Karnataka"},
                {"id": "state_mh", "title": "Maharashtra"},
                {"id": "state_gj", "title": "Gujarat"},
            ],
        ),
        "quick_actions": (
            "Tap a quick option if you'd like more details:",
            [
                {"id": "docs_needed", "title": "Required Docs"},
                {"id": "find_hospitals", "title": "Nearby Hospitals"},
                {"id": "crowdfund_help", "title": "Crowdfunding Kit"},
            ],
        ),
    },
}


def _build_interactive_mcq(
    lang_code: str,
    eligibility_result: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    profile = eligibility_result.get("resolved_profile") or {}
    lang_pack = MCQ_PROMPTS.get(lang_code, MCQ_PROMPTS["en-IN"])
    if profile.get("patient_age") is None:
        prompt_text, buttons = lang_pack["ask_age"]
    elif not profile.get("state") and not profile.get("district"):
        prompt_text, buttons = lang_pack["ask_state"]
    else:
        prompt_text, buttons = lang_pack["quick_actions"]
    return {"prompt": prompt_text, "buttons": buttons}


def _expand_button_id_to_query(button_id: str, button_title: str) -> str:
    """Translates interactive button IDs into clear natural-language follow-up queries."""
    mapping = {
        "age_70_plus": "The patient is 72 years old (70+ senior citizen). Check Ayushman Vay Vandana eligibility.",
        "age_under_70": "The patient is under 70 years old. Check PM-JAY and state scheme eligibility.",
        "state_ka": "We live in Karnataka. Check Karnataka AB-ArK scheme and empanelled hospitals.",
        "state_mh": "We live in Maharashtra. Check Maharashtra MJPJAY scheme and empanelled hospitals.",
        "state_gj": "We live in Gujarat. Check Gujarat PMJAY-MA scheme and empanelled hospitals.",
        "docs_needed": "What documents are required to apply for the eligible schemes?",
        "find_hospitals": "Which nearby empanelled hospitals accept these schemes?",
        "crowdfund_help": "Please generate a crowdfunding campaign kit (Milaap/Ketto) for us.",
    }
    return mapping.get(button_id, button_title or button_id)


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
) -> Dict[str, Any]:
    """Executes one complete Hybrid turn (Sarvam Voice + Gemini Parser/Vision/Reply)."""
    raw_query = (user_query or "").strip()

    # 0. Direct reset/restart/clear handling BEFORE calling any LLM
    if raw_query.lower() in RESET_COMMANDS and not image_bytes:
        store.reset_session(phone)
        reset_lang = lang_code or "en-IN"
        return {
            "intent": "reset",
            "parsed": None,
            "lang_code": reset_lang,
            "tts_speaker": get_speaker_for_lang(reset_lang, settings),
            "spoken_reply": "Session cleared. Send a prescription or hospital bill photo, or ask your question to begin.",
            "whatsapp_text": "🔄 *Session cleared!* Send a prescription/hospital estimate photo or a voice note in Hindi, Kannada, Gujarati, Marathi, or English to start fresh.",
            "interactive_mcq": None,
            "card_url": None,
            "card_token": None,
            "document": None,
            "audit": None,
            "eligibility": None,
            "crowdfunding_kit": None,
            "live_gov_notes": None,
        }

    session = store.get_session(phone)
    previous_lang = session.get("lang") or session.get("lang_code") or "hi-IN"
    doc_data = session["doc"]
    disclaimer_already_shown = bool(session.get("disclaimer_shown", False))

    # Map WhatsApp interactive button clicks cleanly while keeping button title for language cues
    if button_id:
        expanded = _expand_button_id_to_query(button_id, raw_query)
        parse_input_text = f"{raw_query} ({expanded})" if raw_query else expanded
    else:
        parse_input_text = raw_query

    # 1. FIRST-PASS REQUEST PARSER (Gemini Structured Outputs on GEMINI_PARSER_MODEL)
    session_summary = {
        "has_active_case": bool(doc_data or session.get("slots") or session.get("history")),
        "has_doc": bool(doc_data),
        "active_procedure": (doc_data or {}).get("diagnosis_or_procedure"),
        "previous_lang": previous_lang,
        "known_slots": session.get("slots") or {},
    }
    parsed = parse_request(
        user_text=parse_input_text,
        session_summary=session_summary,
        settings=settings,
        stt_lang_code=lang_code,
        has_image=bool(image_bytes),
    )

    active_lang = parsed.language_code
    if active_lang != previous_lang:
        logger.info("Language switched for %s: %s -> %s", phone, previous_lang, active_lang)

    # Update session["lang"] immediately BEFORE generating any reply
    store.save_session(phone, lang_code=active_lang)

    # 2. HARD GATE — Non-navigation intents NEVER touch audit.py, eligibility.py, schemes.json, or session["doc"]
    if parsed.intent not in HEALTHCARE_INTENTS:
        reply_pair = generate_non_navigation_reply(
            intent=parsed.intent,
            user_query=raw_query or parse_input_text,
            lang_code=active_lang,
            settings=settings,
        )
        updated_history = list(session["history"])
        if raw_query:
            updated_history.append({"role": "user", "text": raw_query[:300]})
        updated_history.append({"role": "assistant", "text": reply_pair["spoken_reply"][:300]})
        store.save_session(phone, lang_code=active_lang, history=updated_history)

        return {
            "intent": parsed.intent,
            "parsed": parsed.model_dump(),
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": disclaimer_already_shown,
            "spoken_reply": reply_pair["spoken_reply"],
            "whatsapp_text": reply_pair["whatsapp_text"],
            "interactive_mcq": None,
            "card_token": None,
            "card_url": None,
            "document": None,
            "audit": None,
            "eligibility": None,
            "crowdfunding_kit": None,
            "live_gov_notes": None,
        }

    # 3. HEALTHCARE NAVIGATION / DOC FOLLOW-UP PATH ONLY
    update_doc = False
    extracted_doc_slots: Dict[str, Any] = {}
    if image_bytes:
        doc_data = extract_medical_document_gemini(image_bytes, image_mime, settings)
        update_doc = True
        if isinstance(doc_data.get("patient_age"), int):
            extracted_doc_slots["patient_age"] = doc_data["patient_age"]
        if doc_data.get("hospital_or_city"):
            extracted_doc_slots.update(
                extract_slots_heuristically(str(doc_data["hospital_or_city"]))
            )

    effective_query = parse_input_text
    if not effective_query and image_bytes:
        effective_query = (
            "I uploaded this medical document. Please explain what it says in simple words, "
            "compare any quoted costs against government rates, and tell me relevant schemes."
        )

    # Merge deterministic heuristic slots + Gemini parser slots + Vision doc slots
    heuristic_slots = extract_slots_heuristically(effective_query)
    parser_slots: Dict[str, Any] = {
        "patient_age": parsed.patient_age,
        "state": parsed.state,
        "district": parsed.district,
    }
    merged_new_slots: Dict[str, Any] = {}
    for src in (extracted_doc_slots, heuristic_slots, parser_slots):
        for k in ("patient_age", "state", "district", "has_ration_card", "has_ayushman_card"):
            v = src.get(k)
            if v is not None and v != "":
                merged_new_slots[k] = v

    # Enrich synthetic document context if parser extracted procedure/quote/medicines from speech/text
    audit_doc = dict(doc_data) if doc_data else {}
    if parsed.normalized_procedure and not audit_doc.get("diagnosis_or_procedure"):
        audit_doc["diagnosis_or_procedure"] = parsed.normalized_procedure
    if parsed.quoted_amount_inr is not None and audit_doc.get("quoted_amount_inr") is None:
        audit_doc["quoted_amount_inr"] = parsed.quoted_amount_inr
    if parsed.medicines:
        existing_meds = list(audit_doc.get("medicines") or [])
        for m in parsed.medicines:
            if m and m not in existing_meds:
                existing_meds.append(m)
        audit_doc["medicines"] = existing_meds

    session = store.save_session(
        phone,
        lang_code=active_lang,
        doc=doc_data,
        update_doc=update_doc,
        slots=merged_new_slots,
    )
    slots = session["slots"]

    # 4. Deterministic Cost Audit & Scheme Eligibility
    audit_query = " ".join(filter(None, [effective_query, parsed.normalized_procedure or ""]))
    audit_result = audit_medical_context(audit_doc or None, audit_query)
    eligibility_result = evaluate_eligibility(slots, audit_result, audit_doc or None)

    # 5. Live Govt Policy Search Grounding Fallback (for non-focus states)
    live_gov_notes = None
    resolved_state = eligibility_result["resolved_profile"].get("state")
    if resolved_state and resolved_state not in FOCUS_STATES:
        live_gov_notes = search_live_gov_policy_gemini(effective_query, resolved_state, settings)

    # 6. Conditional Crowdfunding Kit (cost > ₹5L or user requested)
    crowdfunding_kit = None
    if should_generate_crowdfunding_kit(effective_query, audit_result, eligibility_result):
        crowdfunding_kit = generate_crowdfunding_kit_gemini(
            user_story=effective_query,
            doc_data=audit_doc or None,
            slots=slots,
            audit_result=audit_result,
            settings=settings,
        )

    # 7. Grounded Multilingual Response via GEMINI_MODEL (low thinking)
    reply_pair = generate_healthcare_reply(
        user_query=effective_query,
        lang_code=active_lang,
        doc_data=audit_doc or None,
        audit_result=audit_result,
        eligibility_result=eligibility_result,
        history=session["history"],
        live_gov_notes=live_gov_notes,
        crowdfunding_kit=crowdfunding_kit,
        disclaimer_shown=disclaimer_already_shown,
        previous_lang=previous_lang,
        settings=settings,
    )

    # 8. Build Stateless Companion Visual Audit Card Token
    card_payload = {
        "lang_code": active_lang,
        "user_query": effective_query,
        "document": audit_doc or None,
        "audit": audit_result,
        "eligibility": eligibility_result,
        "crowdfunding_kit": crowdfunding_kit,
        "live_gov_notes": live_gov_notes,
        "spoken_reply": reply_pair["spoken_reply"],
    }
    card_token = encode_card_token(card_payload)
    card_url = (
        f"{settings.public_base_url}/card/{card_token}"
        if settings.public_base_url
        else None
    )

    whatsapp_text = reply_pair["whatsapp_text"]
    if crowdfunding_kit:
        whatsapp_text += (
            f"\n\n🤝 *Ready-to-Use English Fundraiser Draft (Milaap / Ketto):*\n"
            f"*{crowdfunding_kit['campaign_title']}*\n"
            f"{crowdfunding_kit['english_story'][:600]}"
        )
    if card_url:
        whatsapp_text += f"\n\n📊 *Full Cost Audit, Hospitals & Action Card:*\n{card_url}"

    interactive_mcq = _build_interactive_mcq(active_lang, eligibility_result)

    # 9. Persist updated history & flip disclaimer_shown=True
    updated_history = list(session["history"])
    updated_history.append({"role": "user", "text": (raw_query or effective_query)[:300]})
    updated_history.append({"role": "assistant", "text": reply_pair["spoken_reply"][:300]})
    store.save_session(
        phone,
        lang_code=active_lang,
        history=updated_history,
        last_card_token=card_token,
        disclaimer_shown=True,
    )

    return {
        "intent": parsed.intent,
        "parsed": parsed.model_dump(),
        "lang_code": active_lang,
        "previous_lang": previous_lang,
        "tts_speaker": get_speaker_for_lang(active_lang, settings),
        "disclaimer_shown_before_turn": disclaimer_already_shown,
        "disclaimer_shown": True,
        "spoken_reply": reply_pair["spoken_reply"],
        "whatsapp_text": whatsapp_text,
        "interactive_mcq": interactive_mcq,
        "card_token": card_token,
        "card_url": card_url,
        "document": audit_doc or None,
        "audit": audit_result,
        "eligibility": eligibility_result,
        "crowdfunding_kit": crowdfunding_kit,
        "live_gov_notes": live_gov_notes,
    }
