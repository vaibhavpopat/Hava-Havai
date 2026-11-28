from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set

from app.config import DATA_DIR

SCHEMES_DB: Dict[str, Any] = json.loads((DATA_DIR / "schemes.json").read_text(encoding="utf-8"))
HOSPITALS_DB: Dict[str, Any] = json.loads((DATA_DIR / "hospitals.json").read_text(encoding="utf-8"))

# True deterministic statutory / financial eligibility thresholds (KEEP_IN_CONFIG)
SENIOR_UNIVERSAL_AGE_MIN = 70
SENIOR_AGE_TOKENS = {"70+", "70_plus", "above_70", "senior_70+"}
HIGH_COST_RELIEF_THRESHOLD_INR = 400000


def get_focus_states() -> Set[str]:
    """Derives focus states declaratively from state-level schemes in data/schemes.json."""
    return {
        st
        for s in SCHEMES_DB["schemes"]
        if s.get("scope") == "State"
        for st in s.get("states", [])
        if st and st != "ALL"
    }


def get_standard_cap_inr() -> int:
    return int(SCHEMES_DB["metadata"].get("standard_cap_inr", 500000))


def get_default_fallback_scheme() -> Optional[Dict[str, Any]]:
    for scheme in SCHEMES_DB["schemes"]:
        if scheme.get("is_default_fallback"):
            return scheme
    return SCHEMES_DB["schemes"][0] if SCHEMES_DB["schemes"] else None


def get_high_cost_relief_scheme() -> Optional[Dict[str, Any]]:
    for scheme in SCHEMES_DB["schemes"]:
        if scheme.get("role") == "high_cost_relief":
            return scheme
    return None


def get_crowdfunding_scheme() -> Dict[str, Any]:
    for scheme in SCHEMES_DB["schemes"]:
        if scheme.get("role") == "crowdfunding":
            return scheme
    return {}


def get_crowdfunding_platforms() -> List[Dict[str, str]]:
    cf_scheme = get_crowdfunding_scheme()
    return [
        {"name": p["name"], "url": p["url"]}
        for p in cf_scheme.get("platforms", [])
    ]


def get_crowdfunding_platform_names(limit: Optional[int] = None) -> List[str]:
    cf_scheme = get_crowdfunding_scheme()
    names = [p.get("short_name") or p["name"] for p in cf_scheme.get("platforms", [])]
    return names[:limit] if limit is not None else names


def get_trusted_gov_domains() -> List[str]:
    return list(SCHEMES_DB["metadata"].get("trusted_gov_domains", ["gov.in", "nic.in"]))


def get_live_search_disclaimer() -> str:
    return str(
        SCHEMES_DB["metadata"].get(
            "live_search_disclaimer",
            "Pulled from a recent official government web search.",
        )
    )


def get_handoff_links() -> Dict[str, str]:
    meta = SCHEMES_DB["metadata"]
    return {
        "beneficiary_portal": meta["beneficiary_portal"],
        "ayushman_sarathi_whatsapp": meta["ayushman_sarathi_whatsapp"],
        "hospitals_directory": HOSPITALS_DB["metadata"]["source_url"],
        "myscheme_portal": meta["myscheme_health_portal"],
    }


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

        if district_norm and (
            district_norm in h_dist
            or h_dist in district_norm
            or any(district_norm in a or a in district_norm for a in aliases)
        ):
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


def _is_age_70_plus(age: Any, min_age: int = SENIOR_UNIVERSAL_AGE_MIN) -> bool:
    if isinstance(age, (int, float)):
        return age >= min_age
    if isinstance(age, str):
        val = age.strip().lower()
        if min_age <= SENIOR_UNIVERSAL_AGE_MIN and val in SENIOR_AGE_TOKENS:
            return True
        m = re.search(r"(\d{2,3})", val)
        if m and int(m.group(1)) >= min_age:
            return True
    return False


def evaluate_eligibility(
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
    doc_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Declaratively evaluates central + state scheme eligibility from data/schemes.json and nearby hospitals."""
    doc = doc_data or {}
    age = slots.get("age") if slots.get("age") is not None else slots.get("patient_age")
    state = slots.get("state") or doc.get("state")
    district = slots.get("district") or doc.get("district") or doc.get("hospital_or_city")
    has_ration = (
        slots.get("ration_card")
        if slots.get("ration_card") is not None
        else slots.get("has_ration_card")
    )
    has_ayushman = slots.get("has_ayushman_card")
    quoted_amount = audit_result.get("quoted_amount_inr")
    exceeds_5l = bool(audit_result.get("exceeds_5l_cap"))
    specialty = (audit_result.get("matched_procedure") or {}).get("specialty")
    is_senior_70 = _is_age_70_plus(age)

    state_norm = (state or "").strip().lower()
    beneficiary_portal = SCHEMES_DB["metadata"]["beneficiary_portal"].replace("https://", "").rstrip("/")
    platforms_inline = "/".join(get_crowdfunding_platform_names(limit=2))

    crowdfunding_recommended = exceeds_5l or (
        quoted_amount is not None and quoted_amount >= HIGH_COST_RELIEF_THRESHOLD_INR
    )

    eligible_schemes: List[Dict[str, Any]] = []
    # Declarative evaluation order: universal_senior -> state_converged -> national_default -> high_cost_relief -> crowdfunding
    role_order = {
        "universal_senior": 1,
        "state_converged": 2,
        "national_default": 3,
        "high_cost_relief": 4,
        "crowdfunding": 5,
    }
    ordered_schemes = sorted(
        SCHEMES_DB["schemes"],
        key=lambda item: role_order.get(item.get("role", ""), 99),
    )

    for scheme in ordered_schemes:
        role = scheme.get("role", "")

        if role == "universal_senior":
            min_age = int(scheme.get("min_age", SENIOR_UNIVERSAL_AGE_MIN))
            if _is_age_70_plus(age, min_age=min_age):
                s = dict(scheme)
                s["status"] = "ELIGIBLE_UNIVERSAL"
                s["match_reason"] = str(scheme.get("match_reason_template", "")).format(age=age)
                eligible_schemes.append(s)

        elif role == "state_converged":
            scheme_states = {st.strip().lower() for st in scheme.get("states", [])}
            if state_norm and state_norm in scheme_states:
                s = dict(scheme)
                s["status"] = "LIKELY_ELIGIBLE"
                s["match_reason"] = str(scheme.get("match_reason_template", "")).format(state=state)
                eligible_schemes.append(s)

        elif role == "national_default":
            s = dict(scheme)
            if has_ayushman or has_ration:
                s["status"] = "LIKELY_ELIGIBLE"
                tmpl = scheme.get("match_reason_verified", "")
            else:
                s["status"] = "CHECK_ELIGIBILITY"
                tmpl = scheme.get("match_reason_check", "")
            s["match_reason"] = str(tmpl).format(beneficiary_portal=beneficiary_portal)
            eligible_schemes.append(s)

        elif role == "high_cost_relief":
            min_bill = int(scheme.get("min_bill_inr", HIGH_COST_RELIEF_THRESHOLD_INR))
            if exceeds_5l or (quoted_amount is not None and quoted_amount >= min_bill):
                s = dict(scheme)
                s["status"] = "HIGH_COST_RELIEF"
                s["match_reason"] = str(scheme.get("match_reason_template", ""))
                eligible_schemes.append(s)

        elif role == "crowdfunding":
            min_bill = int(scheme.get("min_bill_inr", HIGH_COST_RELIEF_THRESHOLD_INR))
            if exceeds_5l or (quoted_amount is not None and quoted_amount >= min_bill):
                s = dict(scheme)
                s["status"] = "RECOMMENDED"
                s["match_reason"] = str(scheme.get("match_reason_template", "")).format(
                    platforms_inline=platforms_inline
                )
                eligible_schemes.append(s)

    missing_slots: List[str] = []
    if age is None:
        missing_slots.append("age")
    if not state and not district:
        missing_slots.append("state")
    if has_ration is None and has_ayushman is None and not is_senior_70:
        missing_slots.append("ration_card")

    nearby_hospitals = find_empanelled_hospitals(
        state=state,
        district=district,
        specialty=specialty,
        limit=3,
    )

    return {
        "resolved_profile": {
            "age": age,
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
        "handoff_links": get_handoff_links(),
        "last_verified_date": SCHEMES_DB["metadata"]["last_verified_date"],
    }
