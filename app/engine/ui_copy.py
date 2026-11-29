from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from app.config import DATA_DIR

UI_COPY: Dict[str, Any] = json.loads((DATA_DIR / "ui_copy.json").read_text(encoding="utf-8"))


def get_glossary_text(lang_code: str) -> str:
    glossaries = UI_COPY["glossary_by_lang"]
    return glossaries.get(lang_code) or glossaries["hi-IN"]


def get_slot_buttons(slot_name: str, lang_code: str) -> List[Dict[str, str]]:
    group = UI_COPY["buttons"]["state" if slot_name == "state" else "age"]
    return list(group.get(lang_code) or group["en-IN"])


def get_action_buttons(
    lang_code: str,
    *,
    is_opd_only: bool = False,
    exclude_action: Optional[str] = None,
) -> Tuple[str, List[Dict[str, str]]]:
    """Returns context-aware WhatsApp reply buttons (max 3 for Meta Cloud API):
    - OPD-only: 2 OPD buttons (action:doctor_questions, action:jan_aushadhi_finder) — never inpatient buttons.
    - Inpatient AUDIT default (exclude_action=None): 3 desk-ready buttons
      (action:hospitals, action:doc_checklist, action:refusal_playbook).
    - After any inpatient follow-up tap: surfaces action:doctor_questions alongside remaining unclicked actions (max 3).
    """
    if is_opd_only:
        opd_map = UI_COPY["buttons"]["action_opd"]
        entry = opd_map.get(lang_code) or opd_map["en-IN"]
        buttons = list(entry["buttons"])
        if exclude_action:
            filtered = [b for b in buttons if b["id"] != f"action:{exclude_action}"]
            if filtered:
                buttons = filtered
        return str(entry["prompt"]), buttons[:3]

    inp_map = UI_COPY["buttons"]["action_inpatient"]
    entry = inp_map.get(lang_code) or inp_map["en-IN"]
    default_btns = list(entry["default_buttons"])
    doctor_btn = dict(entry["extra_doctor_button"])

    if not exclude_action:
        return str(entry["prompt"]), default_btns[:3]

    # Follow-up tap: include doctor_questions + remaining unclicked defaults (strictly max 3)
    pool = [doctor_btn] + default_btns
    filtered = [b for b in pool if b["id"] != f"action:{exclude_action}"]
    return str(entry["prompt"]), filtered[:3]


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


def get_crowdfunding_fallback_templates() -> Dict[str, str]:
    return dict(UI_COPY["crowdfunding_fallback_templates"])
