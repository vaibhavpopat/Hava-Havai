"""Universal Deterministic KB Retriever & CRAG Sufficiency Grader for Raahat.

Runs in ~1ms of pure Python on EVERY conversational turn (including Turn 1 with no prior audit)
to pull relevant verified records from data/*.json (procedures, medicines, schemes, hospitals)
and explicitly grade whether local KB coverage is sufficient or requires scoped `.gov.in` CRAG
fallback / honest abstention.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.engine.audit import (
    MEDICINES_DB,
    PROCEDURES_DB,
    match_medicines,
    match_procedure,
)
from app.engine.eligibility import (
    SCHEMES_DB,
    find_empanelled_hospitals,
    get_compact_policy_facts,
    get_focus_states,
    get_handoff_links,
    resolve_indian_pincode,
)
from app.engine.kb_store import search_welfare_schemes_kb
from app.engine.playbooks import PLAYBOOKS_DB

FOCUS_STATES = get_focus_states()

# Lightweight keyword hints indicating the user is asking about hospitals / empanelment
_HOSPITAL_QUERY_RE = re.compile(
    r"\b(hospital|hospitals|clinic|empanel|cashless|nearby|near me|where.*go|admit|admission|"
    r"अस्पताल|हॉस्पिटल|दवाखाना|ಆಸ್ಪತ್ರೆ|હોસ્પિટલ)\b",
    re.IGNORECASE,
)

# On-demand trigger for Tier-2 myScheme.gov.in Health & Wellness FTS5 lookup (zero bloat on normal hospital quotes)
_SPECIALIZED_WELFARE_RE = re.compile(
    r"\b(maternity|pregnant|pregnancy|delivery|mother|woman|women|girl|widow|child|infant|newborn|"
    r"disab\w*|divyang|handicap\w*|wheelchair|hearing\s+aid|prosthetic|cochlear|spectacle|blind|deaf|"
    r"caste|sc\b|st\b|obc|tribal|adivasi|dalit|minority|"
    r"fisherm\w*|weaver|artisan|beedi|labour|labor|worker|construction|farmer|journalist|auto\s*driver|rickshaw|handloom|sanitation|"
    r"nutrition|poshan|malnutrition|anemia|sanitary|menstrual|"
    r"mental\s+health|depression|rehab|addiction|leprosy|silicosis|hiv|aids|sickle\s+cell|thalassemia|hemophilia|autism|cerebral\s+palsy|"
    r"ambulance|blood\s+bank|vaccination|immunization|wellness|stipend|pension|allowance|grant|welfare)\b",
    re.IGNORECASE,
)

# Common scheme aliases -> scheme_id / short_code matching hints
_SCHEME_QUERY_ALIASES: Dict[str, List[str]] = {
    "pm_jay": ["pm-jay", "pmjay", "ayushman", "आयुष्मान", "આયુષ્માન", "ಆಯುಷ್ಮಾನ್"],
    "vay_vandana": ["vay vandana", "वय वंदना", "70+", "70 plus", "senior citizen"],
    "mjpjay": ["mjpjay", "mahatma jyotirao", "phule", "महात्मा फुले", "मजपजय"],
    "ab_ark": ["ab-ark", "abark", "arogya karnataka", "ಆರೋಗ್ಯ ಕರ್ನಾಟಕ"],
    "pmjay_ma": ["pmjay-ma", "ma card", "ma amrutam", "maa card", "મા કાર્ડ", "મા અમૃતમ"],
    "yeshasvini": ["yeshasvini", "ಯಶಸ್ವಿನಿ"],
    "esic": ["esic", "esi"],
    "ran": ["rashtriya arogya nidhi", "ran fund"],
    "cmrf": ["cmrf", "chief minister relief", "cm relief", "मुख्यमंत्री सहायता", "મુખ્યમંત્રી રાહત"],
    "charity_41aa": ["41aa", "charity bed", "charity hospital", "indigent", "धर्मादाय"],
}


def _find_medicines_mentioned_in_text(user_query: str) -> List[str]:
    """Scans raw user text for verified brand or generic medicine names in MEDICINES_DB (word-boundary safe)."""
    text_lower = (user_query or "").lower()
    if len(text_lower) < 4:
        return []

    hits: List[str] = []
    seen_ids: set[str] = set()
    for med in MEDICINES_DB.get("medicines", []):
        med_id = str(med.get("id") or "")
        if med_id in seen_ids:
            continue
        candidates: List[str] = []
        salt = str(med.get("generic_salt") or "").strip()
        if salt:
            base_salt = re.split(r"\s+\d|\s*\(|\+", salt, maxsplit=1)[0].strip()
            if len(base_salt) >= 5:
                candidates.append(base_salt.lower())
        for b in med.get("brand_aliases") or []:
            b_clean = str(b or "").strip()
            base_brand = re.split(r"\s+\d|\s*\(", b_clean, maxsplit=1)[0].strip()
            if len(base_brand) >= 5:
                candidates.append(base_brand.lower())
        for cand in candidates:
            if re.search(rf"\b{re.escape(cand)}\b", text_lower):
                label = f"{salt} {med.get('strength') or ''}".strip() or cand
                hits.append(label)
                seen_ids.add(med_id)
                break
        if len(hits) >= 4:
            break
    return hits


def _find_schemes_mentioned_in_text(user_query: str, resolved_state: Optional[str]) -> List[Dict[str, Any]]:
    """Pulls compact scheme entries explicitly named in user_query or matching resolved_state."""
    text_lower = (user_query or "").lower()
    matched: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for scheme in SCHEMES_DB.get("schemes", []):
        sid = str(scheme.get("id") or "")
        if sid in seen_ids:
            continue
        name_l = str(scheme.get("name") or "").lower()
        code_l = str(scheme.get("short_code") or "").lower()
        matched_here = False
        if code_l and len(code_l) >= 3 and re.search(rf"\b{re.escape(code_l)}\b", text_lower):
            matched_here = True
        elif name_l and name_l in text_lower:
            matched_here = True
        else:
            for alias_key, aliases in _SCHEME_QUERY_ALIASES.items():
                if alias_key in sid.lower() or alias_key in code_l.replace("-", "_"):
                    if any(a in text_lower for a in aliases):
                        matched_here = True
                        break
        if matched_here:
            seen_ids.add(sid)
            matched.append(
                {
                    "id": sid,
                    "name": scheme.get("name"),
                    "short_code": scheme.get("short_code"),
                    "states": scheme.get("states"),
                    "role": scheme.get("role"),
                    "annual_cap_inr": scheme.get("annual_cap_inr"),
                    "opd_covered": scheme.get("opd_covered"),
                    "benefit_summary": scheme.get("benefit_summary"),
                    "eligibility_summary": scheme.get("eligibility_summary"),
                    "exclusions_or_conditions": scheme.get("exclusions_or_conditions"),
                    "stackable_with": scheme.get("stackable_with"),
                    "required_docs": (scheme.get("required_docs") or [])[:5],
                    "how_to_apply": scheme.get("how_to_apply"),
                    "helpline": scheme.get("helpline"),
                    "official_url": scheme.get("official_url"),
                }
            )
        if len(matched) >= 4:
            break

    return matched


def _compact_procedure(proc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not proc:
        return None
    return {
        "id": proc.get("id"),
        "name": proc.get("canonical_name") or proc.get("name"),
        "category": proc.get("category"),
        "specialty": proc.get("specialty"),
        "pmjay_package_range_inr": [proc.get("pmjay_min_inr"), proc.get("pmjay_max_inr")],
        "package_inclusions": proc.get("package_inclusions"),
        "implant_cost_separate": proc.get("implant_cost_separate"),
        "reserved_for_govt_hospital": proc.get("reserved_for_govt_hospital"),
        "plain_english_summary": proc.get("plain_english_summary"),
        "doctor_questions": (proc.get("doctor_questions") or [])[:3],
        "verified_date": proc.get("verified_date"),
    }


def _compact_medicine(med: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": med.get("id"),
        "generic_salt": med.get("generic_salt"),
        "display_salt": med.get("display_salt"),
        "strength": med.get("strength"),
        "brand_aliases": (med.get("brand_aliases") or [])[:4],
        "typical_branded_inr": med.get("typical_branded_inr") or med.get("branded_mrp_approx_inr"),
        "jan_aushadhi_mrp_inr": med.get("jan_aushadhi_mrp_inr"),
        "nppa_ceiling_inr": med.get("nppa_ceiling_inr"),
        "amrit_eligible": med.get("amrit_eligible"),
        "best_channel": med.get("best_channel"),
        "best_price_inr": med.get("best_price_inr"),
        "pack_size": med.get("pack_size"),
        "estimated_savings_pct": med.get("estimated_savings_pct"),
        "availability_note": med.get("availability_note"),
    }


def retrieve_conversational_kb_context(
    *,
    user_query: str,
    slots: Dict[str, Any],
    existing_audit: Optional[Dict[str, Any]],
    existing_eligibility: Optional[Dict[str, Any]],
    hospital_verification: Dict[str, Any],
    parsed_procedure_id: Optional[str] = None,
    parsed_procedure: Optional[str] = None,
    parsed_medicines: Optional[List[Dict[str, Any]]] = None,
    parser_needs_live_search: bool = False,
) -> Tuple[Dict[str, Any], Optional[str], List[str]]:
    """Retrieves verified local KB facts relevant to ANY conversational turn and grades CRAG sufficiency.

    Returns:
        (kb_facts, crag_search_reason, unverified_kb_gaps)
    """
    resolved_state = (
        (existing_eligibility or {}).get("resolved_profile", {}).get("state")
        or slots.get("state")
    )
    resolved_district = (
        (existing_eligibility or {}).get("resolved_profile", {}).get("district")
        or slots.get("district")
    )

    # 1. Procedure lookup (explicit parsed/slot procedure OR raw query match -> fallback to existing audit)
    matched_proc: Optional[Dict[str, Any]] = None
    explicit_proc_asked = bool(parsed_procedure_id or parsed_procedure)
    if parsed_procedure_id or parsed_procedure:
        matched_proc = match_procedure(parsed_procedure_id, parsed_procedure or user_query)
    if not matched_proc:
        matched_proc = match_procedure(None, user_query)
    if not matched_proc and (slots.get("procedure_id") or slots.get("procedure")):
        matched_proc = match_procedure(slots.get("procedure_id"), slots.get("procedure"))
    if not matched_proc and existing_audit:
        matched_proc = existing_audit.get("matched_procedure")

    # 2. Medicine lookup (parsed medicines + raw text mentions + existing slots/audit)
    med_inputs: List[Any] = []
    if parsed_medicines:
        med_inputs.extend(parsed_medicines)
    text_meds = _find_medicines_mentioned_in_text(user_query)
    if text_meds:
        med_inputs.extend(text_meds)
    if not med_inputs and slots.get("medicines"):
        med_inputs.extend(slots["medicines"])

    matched_meds: List[Dict[str, Any]] = match_medicines(med_inputs) if med_inputs else []
    if not matched_meds and existing_audit and existing_audit.get("matched_medicines"):
        matched_meds = list(existing_audit["matched_medicines"])

    # 3. Scheme lookup (explicitly named schemes + compact state policy rules + on-demand Tier-2 myScheme FTS5)
    mentioned_schemes = _find_schemes_mentioned_in_text(user_query, resolved_state)
    policy_rules = get_compact_policy_facts(state=resolved_state)

    specialized_welfare_schemes: List[Dict[str, Any]] = []
    if _SPECIALIZED_WELFARE_RE.search(user_query or ""):
        tier2_hits = search_welfare_schemes_kb(user_query, state=resolved_state, limit=3)
        tier1_names = {str(s.get("name") or "").lower() for s in mentioned_schemes}
        for hit in tier2_hits:
            if hit["name"].lower() not in tier1_names:
                specialized_welfare_schemes.append(hit)

    # 4. Hospital lookup (when user asks about hospitals/empanelment & location is known)
    matched_hospitals: List[Dict[str, Any]] = []
    if existing_eligibility and existing_eligibility.get("nearby_hospitals"):
        matched_hospitals = list(existing_eligibility["nearby_hospitals"])[:4]
    elif (
        _HOSPITAL_QUERY_RE.search(user_query or "")
        or hospital_verification.get("hospital_name")
        or bool(re.fullmatch(r"\s*[1-9]\d{5}\s*", user_query or ""))
    ) and (
        resolved_state or resolved_district or slots.get("pincode") or (slots.get("lat") is not None)
    ):
        pin_state, pin_dist = resolved_state, resolved_district
        if slots.get("pincode") and (not pin_state or not pin_dist):
            p_st, p_dt = resolve_indian_pincode(slots.get("pincode"))
            pin_state = pin_state or p_st
            pin_dist = pin_dist or p_dt
        matched_hospitals = find_empanelled_hospitals(
            state=pin_state,
            district=pin_dist,
            specialty=(matched_proc or {}).get("specialty") or (matched_proc or {}).get("category"),
            pincode=slots.get("pincode"),
            town_hint=user_query,
            occupation_group=slots.get("occupation_group"),
            lat=slots.get("lat"),
            lng=slots.get("lng"),
            limit=4,
        )

    # 5. CRAG Sufficiency Grading & Explicit Unverified Gaps
    state_in_focus_kb = (resolved_state in FOCUS_STATES) if resolved_state else True
    unverified_gaps: List[str] = []

    named_hospital = hospital_verification.get("hospital_name")
    if named_hospital and not hospital_verification.get("hospital_verified"):
        unverified_gaps.append(
            f"Hospital '{named_hospital}' is NOT in Raahat's curated local hospital directory — "
            "do NOT confirm or deny empanelment; guide user to verify at hem.nha.gov.in/search or call 14555."
        )
    if resolved_state and not state_in_focus_kb:
        unverified_gaps.append(
            f"State '{resolved_state}' is outside Raahat's deep 3-state local KB (Karnataka, Maharashtra, Gujarat); "
            "rely ONLY on verified national PM-JAY / Vay Vandana rules or LIVE_GOV_SEARCH_NOTES."
        )
    if explicit_proc_asked and not matched_proc:
        unverified_gaps.append(
            f"Procedure '{parsed_procedure or parsed_procedure_id}' has no exact package rate in Raahat's local PM-JAY KB; "
            "do NOT invent a price range unless confirmed in LIVE_GOV_SEARCH_NOTES."
        )
    if parsed_medicines and not matched_meds:
        unverified_gaps.append(
            "Requested medicine(s) were not found in Raahat's local Jan Aushadhi / NPPA database; "
            "do NOT invent a price — advise checking Jan Aushadhi Sugam app or calling 1800-180-8080."
        )

    crag_search_reason: Optional[str] = None
    if parser_needs_live_search:
        crag_search_reason = "parser_requested_live_gov"
    elif resolved_state and not state_in_focus_kb:
        crag_search_reason = "non_focus_state"
    elif explicit_proc_asked and not matched_proc:
        crag_search_reason = "procedure_kb_miss"
    elif parsed_medicines and not matched_meds:
        crag_search_reason = "medicine_kb_miss"

    kb_facts: Dict[str, Any] = {
        "hospital_verification": hospital_verification,
        "matched_procedure": _compact_procedure(matched_proc),
        "matched_medicines": [_compact_medicine(m) for m in matched_meds[:5]],
        "mentioned_schemes": mentioned_schemes,
        "specialized_welfare_schemes": specialized_welfare_schemes,
        "nearby_hospitals": matched_hospitals,
        "policy_rules": policy_rules,
        "handoff_links": (existing_eligibility or {}).get("handoff_links") or get_handoff_links(),
        "escalation_helplines": PLAYBOOKS_DB.get("metadata", {}).get("escalation_helplines", {}),
        "kb_coverage": {
            "procedure_matched": matched_proc is not None,
            "medicines_matched_count": len(matched_meds),
            "schemes_matched_count": len(mentioned_schemes),
            "welfare_schemes_matched_count": len(specialized_welfare_schemes),
            "hospitals_matched_count": len(matched_hospitals),
            "state_in_focus_kb": state_in_focus_kb,
            "crag_search_triggered": crag_search_reason is not None,
        },
        "unverified_kb_gaps": unverified_gaps,
    }
    return kb_facts, crag_search_reason, unverified_gaps
