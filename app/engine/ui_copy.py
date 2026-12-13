from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from app.config import DATA_DIR

UI_COPY: Dict[str, Any] = json.loads((DATA_DIR / "ui_copy.json").read_text(encoding="utf-8"))
WELCOME_BUTTONS: Dict[str, List[Dict[str, str]]] = UI_COPY["buttons"]["welcome"]


def get_glossary_text(lang_code: str) -> str:
    glossaries = UI_COPY["glossary_by_lang"]
    return glossaries.get(lang_code) or glossaries["hi-IN"]


def get_slot_buttons(slot_name: str, lang_code: str) -> List[Dict[str, str]]:
    if slot_name not in {"age", "ration_card"}:
        return []
    group = UI_COPY["buttons"].get(slot_name) or {}
    return list(group.get(lang_code) or group.get("en-IN") or [])


def get_welcome_buttons(lang_code: str = "en-IN") -> List[Dict[str, str]]:
    return [dict(b) for b in (WELCOME_BUTTONS.get(lang_code) or WELCOME_BUTTONS["en-IN"])]


def get_welcome_copy(lang_code: str = "en-IN") -> Dict[str, str]:
    welcomes = UI_COPY["welcome"]
    entry = welcomes.get(lang_code) or welcomes["en-IN"]
    return {
        "voice_script": str(entry["voice_script"]),
        "whatsapp_text": str(entry["whatsapp_text"]),
    }


def get_start_prompt_copy(start_key: str, lang_code: str = "en-IN") -> Dict[str, str]:
    prompts = UI_COPY["start_prompts"]
    bucket = prompts.get(start_key) or prompts["bill_audit"]
    entry = bucket.get(lang_code) or bucket["en-IN"]
    return {
        "voice_script": str(entry["voice_script"]),
        "whatsapp_text": str(entry["whatsapp_text"]),
    }


def _normalize_action_id(action: str) -> str:
    clean = (action or "").strip()
    if not clean:
        return ""
    return clean if clean.startswith("action:") else f"action:{clean}"


def get_action_buttons(
    lang_code: str,
    *,
    is_opd_only: bool = False,
    exclude_action: Optional[str] = None,
    completed_actions: Optional[List[str]] = None,
) -> Tuple[str, List[Dict[str, str]]]:
    """Returns context-aware WhatsApp reply buttons (max 3 for Meta Cloud API), permanently hiding
    all actions already tapped in `completed_actions` (and `exclude_action`):
    - OPD-only: 2 OPD buttons (action:doctor_questions, action:jan_aushadhi_finder) — never inpatient buttons.
    - Inpatient AUDIT default (no completed actions): 3 desk-ready buttons
      (action:hospitals, action:doc_checklist, action:refusal_playbook).
    - After any inpatient follow-up tap: surfaces action:doctor_questions alongside remaining unclicked actions (max 3).
    - Once 0 unclicked actions remain, returns (prompt, []) so no empty follow-up prompt is sent.
    """
    excluded: set[str] = set()
    for act in completed_actions or []:
        norm = _normalize_action_id(act)
        if norm:
            excluded.add(norm)
    if exclude_action:
        norm_ex = _normalize_action_id(exclude_action)
        if norm_ex:
            excluded.add(norm_ex)

    if is_opd_only:
        opd_map = UI_COPY["buttons"]["action_opd"]
        entry = opd_map.get(lang_code) or opd_map["en-IN"]
        buttons = [dict(b) for b in entry["buttons"] if b["id"] not in excluded]
        return str(entry["prompt"]), buttons[:3]

    inp_map = UI_COPY["buttons"]["action_inpatient"]
    entry = inp_map.get(lang_code) or inp_map["en-IN"]
    default_btns = [dict(b) for b in entry["default_buttons"]]
    doctor_btn = dict(entry["extra_doctor_button"])

    if not excluded:
        return str(entry["prompt"]), default_btns[:3]

    # Follow-up tap: include doctor_questions + remaining unclicked defaults (strictly max 3, 0 when exhausted)
    pool = [doctor_btn] + default_btns
    filtered = [b for b in pool if b["id"] not in excluded]
    return str(entry["prompt"]), filtered[:3]


def get_location_request_copy(lang_code: str = "en-IN") -> Dict[str, str]:
    loc_map = UI_COPY["location_request"]
    entry = loc_map.get(lang_code) or loc_map["en-IN"]
    return {
        "voice_script": str(entry["voice_script"]),
        "whatsapp_text": str(entry["whatsapp_text"]),
    }


def get_photo_nudge(lang_code: str = "en-IN") -> str:
    nudges = UI_COPY["photo_nudge"]
    return str(nudges.get(lang_code) or nudges["en-IN"])


def get_fallback_text(key: str, lang_code: str = "en-IN") -> str:
    bucket = UI_COPY["fallbacks"][key]
    return str(bucket.get(lang_code) or bucket["en-IN"])


def get_reset_copy(lang_code: str = "en-IN") -> Dict[str, str]:
    resets = UI_COPY["reset_confirmation"]
    entry = resets.get(lang_code) or resets["en-IN"]
    return {
        "voice_script": str(entry["voice_script"]),
        "whatsapp_text": str(entry["whatsapp_text"]),
    }


def get_section_header(key: str, lang_code: str, **fmt_kwargs: Any) -> str:
    headers = UI_COPY["section_headers"][key]
    template = str(headers.get(lang_code) or headers["en-IN"])
    return template.format(**fmt_kwargs) if fmt_kwargs else template


CARD_UI: Dict[str, Dict[str, Any]] = UI_COPY["CARD_UI"]


def get_card_ui(lang_code: Optional[str] = "en-IN") -> Dict[str, Any]:
    """Returns localized /card/{token} UI copy (headings, OG tags, buttons, share templates)."""
    key = lang_code if (lang_code in CARD_UI) else "en-IN"
    return dict(CARD_UI[key])


def get_crowdfunding_fallback_templates() -> Dict[str, str]:
    return dict(UI_COPY["crowdfunding_fallback_templates"])
