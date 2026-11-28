from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from app.config import DATA_DIR

SCHEMES_DB = json.loads((DATA_DIR / "schemes.json").read_text(encoding="utf-8"))
HOSPITALS_DB = json.loads((DATA_DIR / "hospitals.json").read_text(encoding="utf-8"))

STATE_ALIASES = {
    "karnataka": "Karnataka",
    "ka": "Karnataka",
    "hubli": "Karnataka",
    "hubballi": "Karnataka",
    "dharwad": "Karnataka",
    "bengaluru": "Karnataka",
    "bangalore": "Karnataka",
    "mysuru": "Karnataka",
    "mysore": "Karnataka",
    "belagavi": "Karnataka",
    "belgaum": "Karnataka",
    "कर्नाटक": "Karnataka",
    "ಕರ್ನಾಟಕ": "Karnataka",
    "maharashtra": "Maharashtra",
    "mh": "Maharashtra",
    "mumbai": "Maharashtra",
    "pune": "Maharashtra",
    "nagpur": "Maharashtra",
    "nashik": "Maharashtra",
    "महाराष्ट्र": "Maharashtra",
    "gujarat": "Gujarat",
    "gj": "Gujarat",
    "ahmedabad": "Gujarat",
    "amdavad": "Gujarat",
    "surat": "Gujarat",
    "vadodara": "Gujarat",
    "baroda": "Gujarat",
    "rajkot": "Gujarat",
    "गुजरात": "Gujarat",
    "ગુજરાત": "Gujarat",
}


def infer_state_from_location(location_text: Optional[str]) -> Optional[str]:
    if not location_text:
        return None
    lower = location_text.lower()
    for alias, state in STATE_ALIASES.items():
        if alias in lower:
            return state
    return None


def extract_slots_heuristically(text: str) -> Dict[str, Any]:
    """Fast deterministic fallback to extract age, city/state, and card hints from user text."""
    slots: Dict[str, Any] = {}
    if not text:
        return slots
    lower = text.lower()

    # Age patterns: "72 years", "age 72", "72 saal", "72 varsh"
    age_match = re.search(
        r"(?:age\s*(?:is\s*)?|aged\s*)(\d{1,3})\b|\b(\d{1,3})\s*(?:yr|yrs|year|years|saal|sal|varsh|वर्ष|साल|ವರ್ಷ|વર્ષ)",
        lower,
    )
    if age_match:
        age_val = int(age_match.group(1) or age_match.group(2))
        if 0 < age_val <= 115:
            slots["patient_age"] = age_val

    # State / city detection
    inferred_state = infer_state_from_location(lower)
    if inferred_state:
        slots["state"] = inferred_state
    for hosp in HOSPITALS_DB["hospitals"]:
        for alias in hosp.get("city_aliases", []):
            if alias.lower() in lower:
                slots["district"] = hosp["district"]
                slots["state"] = hosp["state"]
                break

    if any(k in lower for k in ["have bpl", "bpl card", "antyodaya", "have ration", "ration card hai", "राशन कार्ड है"]):
        slots["has_ration_card"] = True
    if any(k in lower for k in ["have ayushman", "i have pmjay", "ayushman card hai", "आयुष्मान कार्ड है"]):
        slots["has_ayushman_card"] = True

    return slots


def find_empanelled_hospitals(
    state: Optional[str] = None,
    district: Optional[str] = None,
    specialty: Optional[str] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Finds verified empanelled hospitals prioritized by district + specialty match."""
    state_norm = (state or "").strip().lower()
    district_norm = (district or "").strip().lower()
    spec_norm = (specialty or "").strip().lower()

    scored = []
    for hosp in HOSPITALS_DB["hospitals"]:
        score = 0
        h_state = hosp["state"].lower()
        h_dist = hosp["district"].lower()
        aliases = [a.lower() for a in hosp.get("city_aliases", [])]

        if district_norm and (district_norm in h_dist or any(district_norm in a or a in district_norm for a in aliases)):
            score += 20
        elif state_norm and state_norm == h_state:
            score += 8
        elif state_norm or district_norm:
            continue

        if spec_norm:
            if any(spec_norm in s.lower() or s.lower() in spec_norm for s in hosp.get("specialties", [])):
                score += 10
        if hosp.get("type") == "Public":
            score += 2
        if score > 0:
            scored.append((score, hosp))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [h for _, h in scored[:limit]]


def evaluate_eligibility(
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
    doc_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministically evaluates central + state scheme eligibility and nearby hospitals."""
    age = slots.get("patient_age")
    state = slots.get("state") or infer_state_from_location((doc_data or {}).get("hospital_or_city"))
    district = slots.get("district") or (doc_data or {}).get("hospital_or_city")
    has_ration = slots.get("has_ration_card")
    has_ayushman = slots.get("has_ayushman_card")
    quoted_amount = audit_result.get("quoted_amount_inr")
    exceeds_5l = bool(audit_result.get("exceeds_5l_cap"))
    specialty = (audit_result.get("matched_procedure") or {}).get("specialty")

    eligible_schemes: List[Dict[str, Any]] = []
    schemes_by_id = {s["id"]: s for s in SCHEMES_DB["schemes"]}

    # 1. Universal Senior Citizens 70+ Hook
    if isinstance(age, int) and age >= 70:
        s = dict(schemes_by_id["ayushman_vay_vandana"])
        s["status"] = "ELIGIBLE_UNIVERSAL"
        s["match_reason"] = f"Patient age is {age} (70+ qualifies universally regardless of income or ration card)."
        eligible_schemes.append(s)

    # 2. State-specific converged schemes (KA, MH, GJ)
    state_scheme_map = {
        "Karnataka": "ab_ark_karnataka",
        "Maharashtra": "mjpjay_maharashtra",
        "Gujarat": "pmjay_ma_gujarat",
    }
    if state in state_scheme_map:
        s = dict(schemes_by_id[state_scheme_map[state]])
        s["status"] = "LIKELY_ELIGIBLE"
        s["match_reason"] = f"Active state-level healthcare safety net in {state}."
        eligible_schemes.append(s)

    # 3. Central PM-JAY
    pmjay = dict(schemes_by_id["pmjay"])
    if has_ayushman or has_ration:
        pmjay["status"] = "LIKELY_ELIGIBLE"
        pmjay["match_reason"] = "Patient has Ration/Ayushman card — verify active eKYC on beneficiary.nha.gov.in."
    else:
        pmjay["status"] = "CHECK_ELIGIBILITY"
        pmjay["match_reason"] = "Check SECC/BPL/Ration Card eligibility via Aadhaar on beneficiary.nha.gov.in."
    eligible_schemes.append(pmjay)

    # 4. High-cost (> ₹5L) safety nets: RAN + Crowdfunding
    crowdfunding_recommended = exceeds_5l or (quoted_amount is not None and quoted_amount >= 400000)
    if crowdfunding_recommended:
        ran = dict(schemes_by_id["ran_central"])
        ran["status"] = "HIGH_COST_RELIEF"
        ran["match_reason"] = "Recommended for BPL families when major treatment exceeds ₹5L at government super-specialty hospitals."
        eligible_schemes.append(ran)

        cf = dict(schemes_by_id["crowdfunding"])
        cf["status"] = "RECOMMENDED"
        cf["match_reason"] = "Cost approaches or exceeds government scheme limits — we can auto-draft an English Milaap/Ketto fundraiser kit."
        eligible_schemes.append(cf)

    # Determine missing follow-up slots (ask max 1-2 naturally)
    missing_slots: List[str] = []
    if age is None:
        missing_slots.append("patient_age (if 70+, Ayushman Vay Vandana gives universal free ₹5L cover)")
    if not state and not district:
        missing_slots.append("city_or_state (to check Karnataka/Maharashtra/Gujarat state schemes & nearby empanelled hospitals)")
    if has_ration is None and has_ayushman is None and not (isinstance(age, int) and age >= 70):
        missing_slots.append("ration_or_ayushman_card (BPL/NFSA/Yellow/Orange Ration Card or Ayushman card)")

    nearby_hospitals = find_empanelled_hospitals(
        state=state,
        district=district,
        specialty=specialty,
        limit=3,
    )

    return {
        "resolved_profile": {
            "patient_age": age,
            "state": state,
            "district": district,
            "has_ration_card": has_ration,
            "has_ayushman_card": has_ayushman,
        },
        "eligible_schemes": eligible_schemes,
        "nearby_hospitals": nearby_hospitals,
        "missing_slots": missing_slots[:2],
        "crowdfunding_recommended": crowdfunding_recommended,
        "handoff_links": {
            "beneficiary_portal": SCHEMES_DB["metadata"]["beneficiary_portal"],
            "ayushman_sarathi_whatsapp": SCHEMES_DB["metadata"]["ayushman_sarathi_whatsapp"],
            "hospitals_directory": HOSPITALS_DB["metadata"]["source_url"],
            "myscheme_portal": SCHEMES_DB["metadata"]["myscheme_health_portal"],
        },
        "last_verified_date": SCHEMES_DB["metadata"]["last_verified_date"],
    }
