from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from app.config import Settings
from app.engine.audit import audit_medical_context
from app.engine.crowdfunding import should_generate_crowdfunding_kit
from app.engine.eligibility import evaluate_eligibility, extract_slots_heuristically
from app.services.sarvam import (
    sarvam_extract_slots,
    sarvam_generate_crowdfunding_kit,
    sarvam_generate_grounded_reply,
    sarvam_vision_extract,
)
from app.storage.sessions import SessionStore

logger = logging.getLogger(__name__)

FOCUS_STATES = {"Karnataka", "Maharashtra", "Gujarat"}


def run_turn(
    *,
    phone: str,
    user_query: str,
    lang_code: Optional[str],
    store: SessionStore,
    settings: Settings,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
) -> Dict[str, Any]:
    """Executes one complete All-Sarvam grounded navigation turn (photo and/or voice/text)."""
    # Quick session reset for clean back-to-back hackathon demos
    if (user_query or "").strip().lower() in {"reset", "/reset", "restart", "new case"} and not image_bytes:
        store.reset_session(phone)
        return {
            "lang_code": lang_code or "hi-IN",
            "spoken_reply": "Session reset. Please send a photo of a prescription or hospital estimate, or ask your question.",
            "whatsapp_text": "🔄 *Session reset!* Send a prescription/hospital quote photo or a voice note in Hindi, Kannada, Gujarati, Marathi, or English to begin a fresh check.",
            "card_url": None,
            "card_token": None,
            "document": None,
            "audit": None,
            "eligibility": None,
            "crowdfunding_kit": None,
            "live_gov_notes": None,
        }

    session = store.get_session(phone)
    active_lang = lang_code or session["lang_code"] or "hi-IN"
    doc_data = session["doc"]
    update_doc = False

    # 1. Vision extraction via Sarvam Token Factory gemma4 (/v2/chat/completions)
    extracted_doc_slots: Dict[str, Any] = {}
    if image_bytes:
        doc_data = sarvam_vision_extract(image_bytes, image_mime, settings)
        update_doc = True
        if isinstance(doc_data.get("patient_age"), int):
            extracted_doc_slots["patient_age"] = doc_data["patient_age"]
        if doc_data.get("hospital_or_city"):
            extracted_doc_slots.update(
                extract_slots_heuristically(str(doc_data["hospital_or_city"]))
            )

    # 2. Extract conversational slots (deterministic heuristics + sarvam-105b-conversations)
    effective_query = (user_query or "").strip()
    if not effective_query and image_bytes:
        effective_query = (
            "I uploaded this medical document. Please explain what it says in simple words, "
            "compare any quoted costs against government rates, and tell me relevant schemes."
        )

    heuristic_slots = extract_slots_heuristically(effective_query)
    llm_slots = sarvam_extract_slots(effective_query, settings) if user_query else {}

    merged_new_slots: Dict[str, Any] = {}
    for src in (extracted_doc_slots, heuristic_slots, llm_slots):
        for k in ("patient_age", "state", "district", "has_ration_card", "has_ayushman_card"):
            v = src.get(k)
            if v is not None and v != "":
                merged_new_slots[k] = v

    # Persist preliminary session update to get merged slots
    session = store.save_session(
        phone,
        lang_code=active_lang,
        doc=doc_data,
        update_doc=update_doc,
        slots=merged_new_slots,
    )
    slots = session["slots"]

    # 3. Deterministic Cost Audit & Scheme Eligibility (zero hallucination)
    audit_result = audit_medical_context(doc_data, effective_query)
    eligibility_result = evaluate_eligibility(slots, audit_result, doc_data)

    # 4. Optional Live Govt Policy Search Fallback (only if GEMINI_API_KEY is also configured)
    live_gov_notes = None
    asked_new_policy = bool(llm_slots.get("asking_about_unknown_or_new_policy"))
    resolved_state = eligibility_result["resolved_profile"].get("state")
    if settings.gemini_api_key and (
        asked_new_policy or (resolved_state and resolved_state not in FOCUS_STATES)
    ):
        from app.services.gemini import search_live_gov_policy

        live_gov_notes = search_live_gov_policy(effective_query, resolved_state, settings)

    # 5. Conditional Crowdfunding Kit via sarvam-105b-conversations
    crowdfunding_kit = None
    if should_generate_crowdfunding_kit(effective_query, audit_result, eligibility_result):
        crowdfunding_kit = sarvam_generate_crowdfunding_kit(
            user_story=effective_query,
            doc_data=doc_data,
            slots=slots,
            audit_result=audit_result,
            settings=settings,
        )

    # 6. Grounded Multilingual Response via sarvam-105b-conversations
    reply_pair = sarvam_generate_grounded_reply(
        user_query=effective_query,
        lang_code=active_lang,
        doc_data=doc_data,
        audit_result=audit_result,
        eligibility_result=eligibility_result,
        history=session["history"],
        live_gov_notes=live_gov_notes,
        crowdfunding_kit=crowdfunding_kit,
        settings=settings,
    )

    # 7. Save Companion Visual Audit Card
    card_payload = {
        "lang_code": active_lang,
        "user_query": effective_query,
        "document": doc_data,
        "audit": audit_result,
        "eligibility": eligibility_result,
        "crowdfunding_kit": crowdfunding_kit,
        "live_gov_notes": live_gov_notes,
        "spoken_reply": reply_pair["spoken_reply"],
    }
    card_token = store.save_audit_card(phone, card_payload)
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

    # 8. Persist updated conversation history
    updated_history = list(session["history"])
    updated_history.append({"role": "user", "text": effective_query[:300]})
    updated_history.append({"role": "assistant", "text": reply_pair["spoken_reply"][:300]})
    store.save_session(
        phone,
        lang_code=active_lang,
        history=updated_history,
        last_card_token=card_token,
    )

    return {
        "lang_code": active_lang,
        "spoken_reply": reply_pair["spoken_reply"],
        "whatsapp_text": whatsapp_text,
        "card_token": card_token,
        "card_url": card_url,
        "document": doc_data,
        "audit": audit_result,
        "eligibility": eligibility_result,
        "crowdfunding_kit": crowdfunding_kit,
        "live_gov_notes": live_gov_notes,
    }
