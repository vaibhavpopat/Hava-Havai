from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from app.config import DATA_DIR

UI_COPY: Dict[str, Any] = json.loads((DATA_DIR / "ui_copy.json").read_text(encoding="utf-8"))


def get_glossary_text(lang_code: str) -> str:
    glossaries = UI_COPY["glossary_by_lang"]
    return glossaries.get(lang_code) or glossaries["hi-IN"]


def get_slot_buttons(slot_name: str, lang_code: str) -> List[Dict[str, str]]:
    group = UI_COPY["buttons"]["state" if slot_name == "state" else "age"]
    return list(group.get(lang_code) or group["en-IN"])


def get_action_buttons(lang_code: str) -> Tuple[str, List[Dict[str, str]]]:
    actions = UI_COPY["buttons"]["action"]
    entry = actions.get(lang_code) or actions["en-IN"]
    return str(entry["prompt"]), list(entry["buttons"])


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
