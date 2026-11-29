"""Raahat Hybrid Intake-First State Machine Pipeline:
  - Voice I/O: Sarvam AI (saaras:v4 STT + bulbul:v4-flash TTS on EVERY turn)
  - First-pass Request Parser: Gemini Structured Outputs (two-step lookup + OPD/APL/Occupation detection)
  - Direct Deterministic MCQ Button Handling: slot:<field>:<value> and action:<name>
  - Intake-First State Machine: INTAKE (1 question/turn, zero scheme dump) -> AUDIT (tailored bullets + /card/) -> FOLLOW_UP
  - Provenance TTL Freshness Engine + Stale-While-Revalidate / KB-miss Live Official Search Fallback
  - Non-destructive SQLite session memory (never overwrites filled slots with null)
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from app.config import Settings
from app.engine.audit import audit_medical_context
from app.engine.crowdfunding import should_generate_crowdfunding_kit
from app.engine.eligibility import (
    evaluate_eligibility,
    get_crowdfunding_platform_names,
    get_focus_states,
)
from app.engine.freshness import check_freshness
from app.engine.playbooks import render_playbook
from app.engine.ui_copy import (
    get_action_buttons,
    get_photo_nudge,
    get_reset_copy,
    get_section_header,
    get_slot_buttons,
)
from app.services.llm_gemini import (
    extract_medical_document_gemini,
    generate_audit_reply,
    generate_crowdfunding_kit_gemini,
    generate_followup_reply,
    generate_intake_reply,
    generate_non_navigation_reply,
    parse_request,
    search_live_gov_policy_gemini,
)
from app.services.sarvam import get_speaker_for_lang
from app.storage.card_codec import encode_card_token
from app.storage.sessions import SessionStore

logger = logging.getLogger(__name__)

# Derived declaratively from data/schemes.json
FOCUS_STATES = get_focus_states()

# True deterministic config constants (KEEP_IN_CONFIG)
RESET_COMMANDS = {"reset", "/reset", "restart", "clear", "new case"}
HEALTHCARE_INTENTS = {"healthcare_navigation", "doc_followup"}
CORE_INTAKE_SLOTS = ("state", "age")


def _parse_deterministic_button(button_id: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Parses deterministic MCQ button IDs:
    - 'slot:state:Maharashtra' -> ('slot', 'state', 'Maharashtra')
    - 'slot:age:70+'           -> ('slot', 'age', '70+')
    - 'action:doctor_questions'-> ('action', 'doctor_questions', None)
    """
    if not button_id:
        return None, None, None
    parts = button_id.strip().split(":", 2)
    if len(parts) == 3 and parts[0] == "slot":
        return "slot", parts[1], parts[2]
    if len(parts) >= 2 and parts[0] == "action":
        return "action", parts[1], None
    return None, None, None


def _intake_mcq_for_slot(slot_name: str, lang_code: str, prompt_text: str) -> Dict[str, Any]:
    buttons = get_slot_buttons(slot_name, lang_code)
    return {"prompt": prompt_text, "buttons": buttons, "embed_body": True}


def _action_mcq(
    lang_code: str,
    *,
    is_opd_only: bool = False,
    exclude_action: Optional[str] = None,
) -> Dict[str, Any]:
    prompt, buttons = get_action_buttons(
        lang_code,
        is_opd_only=is_opd_only,
        exclude_action=exclude_action,
    )
    return {"prompt": prompt, "buttons": buttons, "embed_body": False}


def _build_rendered_playbooks(
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Optional[Dict[str, Any]],
    eligibility_result: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Renders matching hospital-refusal playbooks with real session context and ZERO [brackets]."""
    state_name = (eligibility_result or {}).get("resolved_profile", {}).get("state") or slots.get("state")
    district = (eligibility_result or {}).get("resolved_profile", {}).get("district") or slots.get("district")
    hospital_name = (doc_data or {}).get("hospital_or_city") or (
        f"the treating hospital in {district}" if district else None
    )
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
            hospital_name=hospital_name,
            city_or_district=district or state_name,
            state_name=state_name,
            procedure_name=procedure_name,
            scheme_name=scheme_name,
        )
        if pb:
            rendered.append(pb)
    return rendered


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


def _format_crowdfunding_footer(crowdfunding_kit: Dict[str, Any], lang_code: str) -> str:
    platforms = " / ".join(get_crowdfunding_platform_names(limit=2))
    header = get_section_header("fundraiser_draft", lang_code, platforms=platforms)
    return (
        f"\n\n{header}\n"
        f"*{crowdfunding_kit['campaign_title']}*\n"
        f"{crowdfunding_kit['english_story'][:550]}"
    )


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
    """Executes one complete Intake-First Hybrid turn (INTAKE -> AUDIT -> FOLLOW_UP)."""
    raw_query = (user_query or "").strip()

    # 0. Direct reset/restart/clear handling BEFORE calling any LLM
    if raw_query.lower() in RESET_COMMANDS and not image_bytes and not button_id:
        store.reset_session(phone)
        reset_lang = lang_code or "en-IN"
        reset_copy = get_reset_copy(reset_lang)
        return {
            "stage": "INTAKE",
            "intent": "reset",
            "parsed": None,
            "lang_code": reset_lang,
            "tts_speaker": get_speaker_for_lang(reset_lang, settings),
            "slots": {},
            "asked_slots": [],
            "pending_slot": None,
            "voice_script": reset_copy["voice_script"],
            "spoken_reply": reset_copy["voice_script"],
            "whatsapp_text": reset_copy["whatsapp_text"],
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
    current_stage = session.get("stage") or "INTAKE"
    doc_data = session.get("doc")
    asked_slots: List[str] = list(session.get("asked_slots") or [])
    pending_slot: Optional[str] = session.get("pending_slot")
    disclaimer_already_shown = bool(session.get("disclaimer_shown", False))

    btn_kind, btn_key, btn_val = _parse_deterministic_button(button_id)

    # 1. DETERMINE INTENT, LANGUAGE & SLOT UPDATES
    direct_slot_updates: Dict[str, Any] = {}
    action_type: Optional[str] = None
    parsed_dict: Optional[Dict[str, Any]] = None
    new_procedure_or_quote = False
    wants_crowdfunding = False

    if btn_kind == "slot" and btn_key and btn_val:
        # Deterministic button tap: update slot immediately in Python, keep active user language!
        direct_slot_updates[btn_key] = btn_val
        if btn_key not in asked_slots:
            asked_slots.append(btn_key)
        pending_slot = None
        active_lang = previous_lang
        resolved_intent = "doc_followup"
        effective_query = raw_query or f"Selected {btn_key}: {btn_val}"
        logger.info("Deterministic slot button for %s: %s=%s (lang=%s)", phone, btn_key, btn_val, active_lang)

    elif btn_kind == "action" and btn_key:
        # Deterministic post-audit action tap: stay in FOLLOW_UP, keep active user language!
        action_type = btn_key
        pending_slot = None
        active_lang = previous_lang
        resolved_intent = "doc_followup"
        effective_query = raw_query or f"Action: {btn_key}"
        logger.info("Deterministic action button for %s: action:%s (lang=%s)", phone, btn_key, active_lang)

    else:
        # Free-text / voice / photo turn -> run Gemini First-Pass Structured Parser
        session_summary = {
            "stage": current_stage,
            "pending_slot": pending_slot,
            "asked_slots": asked_slots,
            "has_doc": bool(doc_data),
            "previous_lang": previous_lang,
            "known_slots": session.get("slots") or {},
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
        resolved_intent = parsed.intent
        active_lang = parsed.language_code
        wants_crowdfunding = bool(parsed.wants_crowdfunding)
        effective_query = raw_query or (
            "I uploaded this medical document. Please check the cost and relevant schemes."
            if image_bytes
            else ""
        )

        # Extract structured non-null slots strictly from Gemini's ParsedRequest
        if parsed.procedure_id:
            direct_slot_updates["procedure_id"] = parsed.procedure_id
            direct_slot_updates["is_opd_only"] = False
            new_procedure_or_quote = True
        if parsed.normalized_procedure:
            direct_slot_updates["procedure"] = parsed.normalized_procedure
            if not parsed.is_opd_only:
                direct_slot_updates["is_opd_only"] = False
            new_procedure_or_quote = True
        if parsed.quoted_amount_inr is not None:
            direct_slot_updates["quote_inr"] = parsed.quoted_amount_inr
            if not parsed.is_opd_only:
                direct_slot_updates["is_opd_only"] = False
            new_procedure_or_quote = True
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

        # If user answered the pending slot in free text, mark pending_slot satisfied
        if pending_slot and direct_slot_updates.get(pending_slot) is not None:
            if pending_slot not in asked_slots:
                asked_slots.append(pending_slot)
            pending_slot = None

    if active_lang != previous_lang:
        logger.info("Language switched for %s: %s -> %s", phone, previous_lang, active_lang)

    # Immediately persist updated active language BEFORE generating any reply
    session = store.save_session(phone, lang_code=active_lang)

    # 2. HARD GATE — Non-navigation intents NEVER touch audit.py, eligibility.py, schemes.json, or session["doc"]
    if resolved_intent not in HEALTHCARE_INTENTS and not btn_kind:
        reply_pair = generate_non_navigation_reply(
            intent=resolved_intent,
            user_query=effective_query,
            lang_code=active_lang,
            settings=settings,
        )
        updated_history = list(session["history"])
        if raw_query:
            updated_history.append({"role": "user", "text": raw_query[:300]})
        updated_history.append({"role": "assistant", "text": reply_pair["voice_script"][:300]})
        store.save_session(phone, lang_code=active_lang, history=updated_history)

        return {
            "stage": current_stage,
            "intent": resolved_intent,
            "parsed": parsed_dict,
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "slots": session["slots"],
            "asked_slots": asked_slots,
            "pending_slot": pending_slot,
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": disclaimer_already_shown,
            "voice_script": reply_pair["voice_script"],
            "spoken_reply": reply_pair["voice_script"],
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

    # 3. VISION OCR (if image attached) + NON-DESTRUCTIVE SLOT MERGE
    update_doc = False
    if image_bytes:
        doc_data = extract_medical_document_gemini(image_bytes, image_mime, settings)
        update_doc = True
        new_procedure_or_quote = True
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
        if doc_data.get("medicines"):
            existing_m = list(direct_slot_updates.get("medicines") or [])
            for m in doc_data["medicines"]:
                if m and m not in existing_m:
                    existing_m.append(m)
            direct_slot_updates["medicines"] = existing_m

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
    )
    slots = session["slots"]
    asked_slots = list(session["asked_slots"])

    # Also mark any core slot that is already filled as asked so we NEVER re-ask it
    for core_slot in CORE_INTAKE_SLOTS:
        if slots.get(core_slot) is not None and core_slot not in asked_slots:
            asked_slots.append(core_slot)

    # 4. CHECK FOR DIRECT FOLLOW-UP STAGE (action:* button OR doc_followup after AUDIT already exists)
    has_existing_audit = bool(session.get("audit_result") and session.get("eligibility_result"))
    is_followup_turn = (
        btn_kind == "action"
        or (
            resolved_intent == "doc_followup"
            and has_existing_audit
            and btn_kind != "slot"
            and not new_procedure_or_quote
        )
    )

    if is_followup_turn:
        audit_result = session.get("audit_result")
        eligibility_result = session.get("eligibility_result")
        needs_refresh = (
            not audit_result
            or not eligibility_result
            or bool(
                direct_slot_updates.get("district")
                or direct_slot_updates.get("state")
                or direct_slot_updates.get("medicines")
                or direct_slot_updates.get("ration_card_type")
                or direct_slot_updates.get("occupation_group")
            )
        )
        if needs_refresh:
            _, audit_result, eligibility_result = _run_audit_and_eligibility(doc_data, slots)
            store.save_session(
                phone,
                audit_result=audit_result,
                update_audit_result=True,
                eligibility_result=eligibility_result,
                update_eligibility_result=True,
            )

        crowdfunding_kit = None
        if wants_crowdfunding and should_generate_crowdfunding_kit(
            wants_crowdfunding=wants_crowdfunding,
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
            crowdfunding_kit=crowdfunding_kit,
            playbooks=rendered_playbooks,
            settings=settings,
        )

        wa_text = reply_pair["whatsapp_text"]
        if crowdfunding_kit:
            wa_text += _format_crowdfunding_footer(crowdfunding_kit, active_lang)

        updated_history = list(session["history"])
        updated_history.append({"role": "user", "text": effective_query[:300]})
        updated_history.append({"role": "assistant", "text": reply_pair["voice_script"][:300]})
        store.save_session(
            phone,
            stage="FOLLOW_UP",
            lang_code=active_lang,
            asked_slots=asked_slots,
            pending_slot=None,
            update_pending_slot=True,
            history=updated_history,
            disclaimer_shown=True,
        )

        return {
            "stage": "FOLLOW_UP",
            "intent": resolved_intent,
            "action": action_type,
            "parsed": parsed_dict,
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "slots": slots,
            "asked_slots": asked_slots,
            "pending_slot": None,
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": True,
            "voice_script": reply_pair["voice_script"],
            "spoken_reply": reply_pair["voice_script"],
            "whatsapp_text": wa_text,
            "interactive_mcq": _action_mcq(
                active_lang,
                is_opd_only=is_opd_followup,
                exclude_action=action_type,
            ),
            "card_token": session.get("last_card_token"),
            "card_url": (
                f"{settings.public_base_url}/card/{session['last_card_token']}"
                if settings.public_base_url and session.get("last_card_token")
                else None
            ),
            "document": doc_data,
            "audit": audit_result,
            "eligibility": eligibility_result,
            "crowdfunding_kit": crowdfunding_kit,
            "playbooks": rendered_playbooks,
            "live_gov_notes": None,
        }

    # 5. INTAKE-FIRST GATE — Skip inpatient State/Age intake for OPD-only medicine queries!
    is_opd_only = bool(slots.get("is_opd_only"))
    missing_core = [
        s for s in CORE_INTAKE_SLOTS
        if slots.get(s) is None and s not in asked_slots
    ]

    if not is_opd_only and missing_core and len(asked_slots) < 2:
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
        )

        updated_history = list(session["history"])
        updated_history.append({"role": "user", "text": effective_query[:300]})
        updated_history.append({"role": "assistant", "text": reply_pair["voice_script"][:300]})
        store.save_session(
            phone,
            stage="INTAKE",
            lang_code=active_lang,
            asked_slots=asked_slots_next,
            pending_slot=next_slot,
            update_pending_slot=True,
            history=updated_history,
            disclaimer_shown=True,
        )

        return {
            "stage": "INTAKE",
            "intent": resolved_intent,
            "parsed": parsed_dict,
            "lang_code": active_lang,
            "previous_lang": previous_lang,
            "tts_speaker": get_speaker_for_lang(active_lang, settings),
            "slots": slots,
            "asked_slots": asked_slots_next,
            "pending_slot": next_slot,
            "disclaimer_shown_before_turn": disclaimer_already_shown,
            "disclaimer_shown": True,
            "voice_script": reply_pair["voice_script"],
            "spoken_reply": reply_pair["voice_script"],
            "whatsapp_text": reply_pair["whatsapp_text"],
            "interactive_mcq": _intake_mcq_for_slot(next_slot, active_lang, reply_pair["whatsapp_text"]),
            "card_token": None,
            "card_url": None,
            "document": doc_data,
            "audit": None,
            "eligibility": None,
            "crowdfunding_kit": None,
            "live_gov_notes": None,
        }

    # 6. AUDIT STAGE — Core slots collected (or OPD-only / 2 intake turns done): run audit.py + eligibility.py!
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

    if live_reason:
        live_gov_notes = search_live_gov_policy_gemini(
            effective_query,
            resolved_state,
            settings,
            reason=live_reason,
        )

    crowdfunding_kit = None
    if not is_opd_only and should_generate_crowdfunding_kit(
        wants_crowdfunding=wants_crowdfunding,
        audit_result=audit_result,
        eligibility_result=eligibility_result,
    ):
        crowdfunding_kit = generate_crowdfunding_kit_gemini(
            user_story=effective_query,
            doc_data=audit_doc,
            slots=slots,
            audit_result=audit_result,
            settings=settings,
        )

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
        crowdfunding_kit=crowdfunding_kit,
        disclaimer_shown=disclaimer_already_shown,
        settings=settings,
    )

    is_opd_audit = bool(eligibility_result.get("is_opd_only") or is_opd_only)

    card_payload = {
        "lang_code": active_lang,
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
    if card_url:
        card_header = get_section_header("audit_card", active_lang)
        whatsapp_text += f"\n\n{card_header}\n{card_url}"

    updated_history = list(session["history"])
    updated_history.append({"role": "user", "text": effective_query[:300]})
    updated_history.append({"role": "assistant", "text": reply_pair["voice_script"][:300]})
    store.save_session(
        phone,
        stage="AUDIT",
        lang_code=active_lang,
        asked_slots=asked_slots,
        pending_slot=None,
        update_pending_slot=True,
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
        "intent": resolved_intent,
        "parsed": parsed_dict,
        "lang_code": active_lang,
        "previous_lang": previous_lang,
        "tts_speaker": get_speaker_for_lang(active_lang, settings),
        "slots": slots,
        "asked_slots": asked_slots,
        "pending_slot": None,
        "disclaimer_shown_before_turn": disclaimer_already_shown,
        "disclaimer_shown": True,
        "voice_script": reply_pair["voice_script"],
        "spoken_reply": reply_pair["voice_script"],
        "whatsapp_text": whatsapp_text,
        "interactive_mcq": _action_mcq(active_lang, is_opd_only=is_opd_audit),
        "card_token": card_token,
        "card_url": card_url,
        "document": audit_doc,
        "audit": audit_result,
        "eligibility": eligibility_result,
        "crowdfunding_kit": crowdfunding_kit,
        "live_gov_notes": live_gov_notes,
        "freshness_summary": freshness_summary,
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
    if slots.get("district") or slots.get("state"):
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
