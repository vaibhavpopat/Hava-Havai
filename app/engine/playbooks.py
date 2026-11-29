from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from app.config import DATA_DIR

SOURCES_DB: Dict[str, Any] = json.loads((DATA_DIR / "sources.json").read_text(encoding="utf-8"))
PLAYBOOKS_DB: Dict[str, Any] = json.loads((DATA_DIR / "playbooks.json").read_text(encoding="utf-8"))

_PLAYBOOKS_BY_ID: Dict[str, Dict[str, Any]] = {
    pb["id"]: pb for pb in PLAYBOOKS_DB.get("playbooks", [])
}


def get_escalation_helpline(state: Optional[str] = None) -> str:
    helplines = PLAYBOOKS_DB.get("metadata", {}).get("escalation_helplines", {})
    if state:
        for k, v in helplines.items():
            if k.lower() == state.strip().lower():
                return str(v.get("helpline") or "14555")
    return str(helplines.get("National", {}).get("helpline") or "14555")


def get_playbook(playbook_id: str) -> Optional[Dict[str, Any]]:
    pb = _PLAYBOOKS_BY_ID.get(playbook_id)
    return dict(pb) if pb else None


def list_playbooks(state: Optional[str] = None) -> List[Dict[str, Any]]:
    state_norm = (state or "").strip().lower()
    out: List[Dict[str, Any]] = []
    for pb in PLAYBOOKS_DB.get("playbooks", []):
        states = [s.lower() for s in pb.get("applicable_states", ["ALL"])]
        if "all" in states or (state_norm and state_norm in states):
            out.append(dict(pb))
    return out


def render_playbook(
    playbook_id: str,
    *,
    hospital_name: Optional[str] = None,
    city_or_district: Optional[str] = None,
    state_name: Optional[str] = None,
    procedure_name: Optional[str] = None,
    scheme_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Renders a hospital-refusal playbook using actual session context with ZERO raw [brackets]."""
    pb = get_playbook(playbook_id)
    if not pb:
        return None
    helpline = get_escalation_helpline(state_name)
    ctx = {
        "hospital_name": (hospital_name or "the treating hospital").strip(),
        "city_or_district": (city_or_district or "the local district").strip(),
        "state_name": (state_name or "India").strip(),
        "procedure_name": (procedure_name or "the advised medical treatment").strip(),
        "scheme_name": (scheme_name or "Ayushman Bharat (PM-JAY) / state health scheme").strip(),
        "helpline": helpline,
    }
    pb["what_to_say_at_desk"] = str(pb["what_to_say_at_desk"]).format(**ctx)
    pb["grievance_template"] = str(pb["grievance_template"]).format(**ctx)
    pb["steps"] = [str(s).format(**ctx) for s in pb.get("steps", [])]
    pb["active_helpline"] = helpline
    return pb
