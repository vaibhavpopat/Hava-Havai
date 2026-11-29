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
    hospital_verified: bool = False,
    city_or_district: Optional[str] = None,
    state_name: Optional[str] = None,
    procedure_name: Optional[str] = None,
    scheme_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Renders a hospital-refusal playbook using actual session context with ZERO raw [brackets].

    Honesty guarantee:
    - When `hospital_verified` is False (either no hospital name was provided OR it was not matched
      in `data/hospitals.json`), NEVER claims 'We checked that this hospital is empanelled'; instead
      uses the honest unverified counter-script and attaches an explicit `verification_caveat`.
    """
    pb = get_playbook(playbook_id)
    if not pb:
        return None
    helpline = get_escalation_helpline(state_name)
    clean_hospital = (hospital_name or "").strip() or None
    is_verified = bool(hospital_verified and clean_hospital)

    ctx = {
        "hospital_name": clean_hospital or "the treating hospital",
        "city_or_district": (city_or_district or "the local district").strip(),
        "state_name": (state_name or "India").strip(),
        "procedure_name": (procedure_name or "the advised medical treatment").strip(),
        "scheme_name": (scheme_name or "Ayushman Bharat (PM-JAY) / state health scheme").strip(),
        "helpline": helpline,
    }

    if is_verified:
        desk_tpl = str(pb.get("what_to_say_at_desk_verified") or pb["what_to_say_at_desk"])
        grievance_tpl = str(pb["grievance_template"])
        verification_caveat = None
    else:
        desk_tpl = str(pb.get("what_to_say_at_desk_unverified") or pb["what_to_say_at_desk"])
        grievance_tpl = str(pb.get("grievance_template_unverified") or pb["grievance_template"])
        if clean_hospital:
            verification_caveat = (
                f"Raahat has not verified live empanelment for {clean_hospital} yet. "
                f"Confirm active empanelment on hospitals.pmjay.gov.in or by calling {helpline} / 14555 first."
            )
        else:
            verification_caveat = (
                "Raahat does not know your hospital name yet, so we have NOT verified whether your current "
                "hospital is empanelled. Reply with your hospital's name so I can check, or verify live at "
                f"hospitals.pmjay.gov.in or by calling {helpline} / 14555."
            )

    pb["what_to_say_at_desk"] = desk_tpl.format(**ctx)
    pb["grievance_template"] = grievance_tpl.format(**ctx)
    pb["steps"] = [str(s).format(**ctx) for s in pb.get("steps", [])]
    pb["active_helpline"] = helpline
    pb["hospital_name_known"] = bool(clean_hospital)
    pb["hospital_verified"] = is_verified
    pb["verification_caveat"] = verification_caveat
    # Drop raw unformatted template variants from rendered payload so LLM never sees conflicting text
    pb.pop("what_to_say_at_desk_verified", None)
    pb.pop("what_to_say_at_desk_unverified", None)
    pb.pop("grievance_template_unverified", None)
    return pb
