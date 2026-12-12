from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from app.config import DATA_DIR
from app.engine.eligibility import (
    get_default_fallback_scheme,
    get_high_cost_relief_scheme,
    get_standard_cap_inr,
)
from app.engine.freshness import check_freshness
from app.engine.kb_store import search_medicines_fts_kb

# Deterministic financial ratio thresholds (KEEP_IN_CONFIG)
WITHIN_BENCHMARK_MULTIPLIER = 1.25
ELEVATED_MULTIPLIER = 2.0

# Strict dose-aware regex (KEEP_IN_CONFIG) covering mg, mcg, iu, ml with explicit `|` pipes
DOSE_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:mg|mcg|iu|ml))\b", re.IGNORECASE)
BARE_STRENGTH_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")


def _load_json(filename: str) -> Dict[str, Any]:
    path: Path = DATA_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


PROCEDURES_DB: Dict[str, Any] = _load_json("procedures.json")
MEDICINES_DB: Dict[str, Any] = _load_json("medicines.json")

_PROCS_BY_ID: Dict[str, Dict[str, Any]] = {
    p["id"].strip().lower(): p for p in PROCEDURES_DB["procedures"]
}

_NPPA_IMPLANTS_BY_SPECIALTY: Dict[str, List[Dict[str, Any]]] = {}
for _med in MEDICINES_DB["medicines"]:
    if _med.get("formulation") == "Implant" and _med.get("nppa_ceiling_inr"):
        cat = str(_med.get("category") or "").lower()
        if "cardiac" in cat:
            _NPPA_IMPLANTS_BY_SPECIALTY.setdefault("cardiology", []).append(_med)
        if "ortho" in cat:
            _NPPA_IMPLANTS_BY_SPECIALTY.setdefault("orthopaedics", []).append(_med)


def _normalize(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def get_pharmacist_confirmation_guardrail() -> str:
    return str(
        MEDICINES_DB["metadata"].get(
            "note",
            "Always confirm exact salt & strength with a licensed pharmacist or doctor before switching brands.",
        )
    )


def enrich_procedure(proc: Dict[str, Any]) -> Dict[str, Any]:
    """Adds uniform display/rate keys while preserving full provenance-tagged schema from data/procedures.json."""
    rates = proc.get("pmjay_tier_rates") or {}
    return {
        **proc,
        "name": proc.get("canonical_name") or proc.get("name"),
        "pmjay_min_inr": rates.get("min_inr", proc.get("pmjay_min_inr", 0)),
        "pmjay_max_inr": rates.get("max_inr", proc.get("pmjay_max_inr", 0)),
    }


def enrich_medicine(med: Dict[str, Any]) -> Dict[str, Any]:
    """Returns all 3 applicable channels (Jan Aushadhi MRP, AMRIT flag, NPPA ceiling) + guardrail."""
    branded = med.get("branded_mrp_approx_inr") or 0
    ja = med.get("jan_aushadhi_mrp_inr")
    nppa = med.get("nppa_ceiling_inr")
    amrit = bool(med.get("amrit_eligible"))

    savings_pct = 0
    best_channel = "Branded"
    best_price_inr: Optional[int] = None

    if ja is not None and branded > 0:
        savings_pct = round((1 - (ja / branded)) * 100)
        best_channel = "Jan Aushadhi"
        best_price_inr = int(ja)
    elif nppa is not None and branded > 0:
        savings_pct = round((1 - (nppa / branded)) * 100)
        best_channel = "NPPA Ceiling"
        best_price_inr = int(nppa)
    elif amrit:
        savings_pct = 50
        best_channel = "AMRIT Pharmacy (~up to 50% off)"
        best_price_inr = int(round(branded * 0.5)) if branded > 0 else None

    salt_label = (
        med["generic_salt"]
        if med.get("strength", "").lower() in med["generic_salt"].lower()
        else f"{med['generic_salt']} {med.get('strength', '')}".strip()
    )

    channels: Dict[str, Any] = {
        "jan_aushadhi_mrp_inr": ja,
        "amrit_eligible": amrit,
        "nppa_ceiling_inr": nppa,
        "branded_mrp_approx_inr": branded,
    }

    return {
        **med,
        "display_salt": salt_label,
        "jan_aushadhi_inr": ja,
        "typical_branded_inr": branded,
        "channels": channels,
        "best_channel": best_channel,
        "best_price_inr": best_price_inr,
        "estimated_savings_pct": max(savings_pct, 0),
        "pharmacist_confirmation_guardrail": get_pharmacist_confirmation_guardrail(),
    }


def get_default_doctor_questions() -> List[str]:
    return list(PROCEDURES_DB["metadata"].get("default_doctor_questions", []))


def get_jan_aushadhi_doctor_question() -> str:
    return str(PROCEDURES_DB["metadata"].get("jan_aushadhi_doctor_question", ""))


def build_cost_summary(
    quoted_amount: Optional[float],
    matched_proc: Optional[Dict[str, Any]],
    cost_verdict: str,
    ratio_to_pmjay_max: Optional[float] = None,
) -> Optional[str]:
    """Renders deterministic cost summary text using templates from data/procedures.json."""
    if quoted_amount is None:
        return None
    templates = PROCEDURES_DB["metadata"].get("cost_summary_templates", {})
    default_scheme_obj = get_default_fallback_scheme() or {}
    high_cost_obj = get_high_cost_relief_scheme() or {}
    default_scheme = default_scheme_obj.get("short_code") or default_scheme_obj.get("name") or "PM-JAY"
    high_cost_scheme = high_cost_obj.get("short_code") or high_cost_obj.get("name") or "RAN"
    cap = get_standard_cap_inr()

    template_key = cost_verdict
    if cost_verdict == "EXCEEDS_5L_CAP" and not matched_proc:
        template_key = "EXCEEDS_5L_CAP_UNMATCHED"

    template = templates.get(template_key) or templates.get("UNMATCHED_PROCEDURE_QUOTE")
    if not template:
        return None

    rates = (matched_proc or {}).get("pmjay_tier_rates") or {}
    pm_min = rates.get("min_inr", (matched_proc or {}).get("pmjay_min_inr", 0))
    pm_max = rates.get("max_inr", (matched_proc or {}).get("pmjay_max_inr", 0))
    return str(template).format(
        quoted=int(quoted_amount),
        cap=int(cap),
        pm_min=int(pm_min),
        pm_max=int(pm_max),
        ratio=ratio_to_pmjay_max if ratio_to_pmjay_max is not None else "",
        default_scheme=default_scheme,
        high_cost_scheme=high_cost_scheme,
    )


def match_procedure(
    procedure_id: Optional[str] = None,
    normalized_procedure: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Two-step deterministic lookup against data/procedures.json:
    1. Exact canonical `procedure_id` match.
    2. Fallback simple case-insensitive canonical name / alias match on Gemini's `normalized_procedure`.
    """
    if procedure_id:
        pid = _normalize(procedure_id)
        if pid in _PROCS_BY_ID:
            return enrich_procedure(_PROCS_BY_ID[pid])

    query = _normalize(normalized_procedure)
    if not query:
        return None

    # Step 2a: exact match on id, canonical_name, or alias
    for proc in PROCEDURES_DB["procedures"]:
        if query == _normalize(proc["id"]) or query == _normalize(proc["canonical_name"]):
            return enrich_procedure(proc)
        for alias in proc.get("aliases", []):
            if query == _normalize(alias):
                return enrich_procedure(proc)

    # Step 2b: simple case-insensitive substring match (prefer longest matching candidate)
    best_proc: Optional[Dict[str, Any]] = None
    best_len = 0
    for proc in PROCEDURES_DB["procedures"]:
        candidates = [_normalize(proc["canonical_name"])] + [_normalize(a) for a in proc.get("aliases", [])]
        for cand in candidates:
            if not cand or len(cand) < 3:
                continue
            if cand in query or query in cand:
                match_len = min(len(cand), len(query))
                if match_len > best_len:
                    best_len = match_len
                    best_proc = proc

    return enrich_procedure(best_proc) if best_proc else None


def _get_related_nppa_implants(matched_proc: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Returns NPPA-capped stent / knee implant records when a procedure uses NPPA-regulated implants."""
    if not matched_proc:
        return []
    pid = _normalize(matched_proc.get("id"))
    if pid == "cardiac_ptca":
        return [enrich_medicine(m) for m in _NPPA_IMPLANTS_BY_SPECIALTY.get("cardiology", [])]
    if pid == "ortho_tkr":
        return [enrich_medicine(m) for m in _NPPA_IMPLANTS_BY_SPECIALTY.get("orthopaedics", [])]
    return []


def _extract_dose_str(text: str) -> Optional[str]:
    m = DOSE_RE.search(text)
    return re.sub(r"\s+", "", m.group(1).lower()) if m else None


def _extract_dose_number(text: str) -> Optional[str]:
    m = DOSE_RE.search(text)
    if m:
        num = BARE_STRENGTH_RE.search(m.group(1))
        return num.group(1) if num else None
    nums = BARE_STRENGTH_RE.findall(text)
    return nums[-1] if nums else None


def _parse_medicine_input(item: Union[str, Dict[str, Any]]) -> Dict[str, str]:
    if isinstance(item, dict):
        brand = _normalize(item.get("brand"))
        salt = _normalize(item.get("generic_salt"))
        dose = _normalize(item.get("dose"))
        combined = " ".join(filter(None, [salt, brand, dose]))
        return {"brand": brand, "generic_salt": salt, "dose": dose, "combined": combined}
    raw = _normalize(str(item))
    return {"brand": raw, "generic_salt": raw, "dose": "", "combined": raw}


def match_medicines(
    medicines: Sequence[Union[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Two-step deterministic medicine lookup:
    Step 1: Gemini normalized generic_salt / brand.
    Step 2: Strict dose-aware match (`mg|mcg|iu|ml`) against data/medicines.json (never mismatch strengths).
    """
    matched: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for raw_item in medicines or []:
        parsed = _parse_medicine_input(raw_item)
        if not parsed["combined"]:
            continue

        item_unit_dose = _extract_dose_str(parsed["dose"] or parsed["combined"])
        item_num_dose = _extract_dose_number(parsed["dose"] or parsed["combined"])
        item_salt_base = DOSE_RE.sub("", parsed["generic_salt"]).strip()
        item_brand_base = DOSE_RE.sub("", parsed["brand"]).strip()

        best_med: Optional[Dict[str, Any]] = None
        best_priority = 0

        for med in MEDICINES_DB["medicines"]:
            salt_norm = _normalize(med["generic_salt"])
            strength_norm = _normalize(med.get("strength", ""))
            salt_full_norm = f"{salt_norm} {strength_norm}".strip()
            salt_unit_dose = _extract_dose_str(strength_norm or salt_full_norm)
            salt_num_dose = _extract_dose_number(strength_norm or salt_full_norm)
            salt_base = DOSE_RE.sub("", salt_norm).strip()
            aliases = [_normalize(a) for a in med.get("brand_aliases", []) if a]

            # Strict unit-dose guard: never mismatch explicit strengths (e.g. 10mg vs 20mg, 50mcg vs 100mcg)
            if item_unit_dose and salt_unit_dose and item_unit_dose != salt_unit_dose:
                continue
            # Bare numeric strength guard when input specifies a strength number (e.g. "Atorva 20" vs 10mg)
            if not item_unit_dose and item_num_dose and salt_num_dose and item_num_dose != salt_num_dose:
                continue

            priority = 0
            # Step 1: Normalized generic salt match
            if parsed["generic_salt"] and (
                parsed["generic_salt"] == salt_full_norm
                or parsed["generic_salt"] == salt_norm
                or (
                    item_salt_base
                    and len(item_salt_base) >= 4
                    and (item_salt_base == salt_base or item_salt_base in salt_base or salt_base in item_salt_base)
                )
            ):
                priority = 30 if (item_unit_dose and item_unit_dose == salt_unit_dose) else 20
                if item_num_dose and item_num_dose == salt_num_dose:
                    priority += 5

            # Step 2: Brand alias exact/substring match
            if priority == 0 and parsed["brand"]:
                for alias in aliases:
                    if parsed["brand"] == alias or parsed["combined"] == alias:
                        priority = 25
                        break
                    if (
                        (len(alias) >= 3 and alias in parsed["brand"])
                        or (item_brand_base and len(item_brand_base) >= 3 and item_brand_base in alias)
                    ):
                        priority = max(priority, 15)
                if priority > 0 and item_num_dose and item_num_dose == salt_num_dose:
                    priority += 5

            if priority > best_priority:
                best_priority = priority
                best_med = med

        # Fallback: FTS5 lookup across all 2,479 official PMBI Jan Aushadhi medicines (strict dose-aware)
        if best_med is None:
            fts_query_str = item_salt_base or parsed["generic_salt"] or parsed["brand"] or parsed["combined"]
            if len(fts_query_str) >= 4:
                for cand in search_medicines_fts_kb(fts_query_str, limit=15):
                    c_salt_norm = _normalize(cand.get("generic_salt"))
                    c_strength_norm = _normalize(cand.get("strength", ""))
                    c_full_norm = f"{c_salt_norm} {c_strength_norm}".strip()
                    c_unit_dose = _extract_dose_str(c_strength_norm or c_full_norm)
                    c_num_dose = _extract_dose_number(c_strength_norm or c_full_norm)
                    c_salt_base = DOSE_RE.sub("", c_salt_norm).strip()

                    if item_unit_dose and c_unit_dose and item_unit_dose != c_unit_dose:
                        continue
                    if not item_unit_dose and item_num_dose and c_num_dose and item_num_dose != c_num_dose:
                        continue

                    c_prio = 0
                    if item_salt_base and len(item_salt_base) >= 4 and (
                        item_salt_base == c_salt_base
                        or item_salt_base in c_salt_base
                        or c_salt_base in item_salt_base
                    ):
                        c_prio = 28 if (item_unit_dose and item_unit_dose == c_unit_dose) else 18
                        if item_num_dose and item_num_dose == c_num_dose:
                            c_prio += 5
                    if c_prio > best_priority:
                        best_priority = c_prio
                        best_med = cand

        if best_med and best_med["id"] not in seen_ids:
            seen_ids.add(best_med["id"])
            matched.append(enrich_medicine(best_med))

    return matched


def audit_medical_context(
    doc_data: Optional[Dict[str, Any]],
    *,
    procedure_id: Optional[str] = None,
    normalized_procedure: Optional[str] = None,
    quoted_amount_inr: Optional[float] = None,
    medicines: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
    is_opd_only: bool = False,
    today: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """Runs deterministic cost audit on Gemini-parsed slots and/or Vision OCR document data."""
    doc = doc_data or {}

    matched_proc = None
    if not is_opd_only:
        resolved_proc_id = procedure_id or doc.get("procedure_id")
        proc_candidates = [
            normalized_procedure,
            doc.get("diagnosis_or_procedure"),
            *(doc.get("procedures") or []),
        ]
        matched_proc = match_procedure(procedure_id=resolved_proc_id)
        if matched_proc is None:
            for cand in proc_candidates:
                if cand:
                    matched_proc = match_procedure(normalized_procedure=str(cand))
                    if matched_proc:
                        break

    quoted_amount = (
        quoted_amount_inr
        if quoted_amount_inr is not None
        else doc.get("quoted_amount_inr")
    )

    cost_verdict = "OPD_PRESCRIPTION_ONLY" if is_opd_only else "NO_QUOTE_PROVIDED"
    cost_summary = None
    exceeds_5l_cap = False
    ratio_to_pmjay_max: Optional[float] = None
    standard_cap = get_standard_cap_inr()

    if quoted_amount is not None:
        try:
            quoted_amount = float(quoted_amount)
        except (TypeError, ValueError):
            quoted_amount = None

    if quoted_amount is not None and not is_opd_only:
        exceeds_5l_cap = quoted_amount > standard_cap
        if matched_proc:
            pm_max = matched_proc["pmjay_max_inr"]
            ratio_to_pmjay_max = round(quoted_amount / pm_max, 2) if pm_max else None
            if exceeds_5l_cap:
                cost_verdict = "EXCEEDS_5L_CAP"
            elif quoted_amount <= pm_max * WITHIN_BENCHMARK_MULTIPLIER:
                cost_verdict = "WITHIN_BENCHMARK"
            elif quoted_amount <= pm_max * ELEVATED_MULTIPLIER:
                cost_verdict = "ELEVATED"
            else:
                cost_verdict = "SIGNIFICANTLY_HIGH"
        elif exceeds_5l_cap:
            cost_verdict = "EXCEEDS_5L_CAP"
        else:
            cost_verdict = "UNMATCHED_PROCEDURE_QUOTE"

        cost_summary = build_cost_summary(
            quoted_amount=quoted_amount,
            matched_proc=matched_proc,
            cost_verdict=cost_verdict,
            ratio_to_pmjay_max=ratio_to_pmjay_max,
        )

    med_inputs: List[Union[str, Dict[str, Any]]] = []
    if medicines:
        med_inputs.extend(medicines)
    if doc.get("medicines"):
        med_inputs.extend(doc["medicines"])
    matched_meds = match_medicines(med_inputs)
    nppa_implant_caps = _get_related_nppa_implants(matched_proc)

    doctor_questions: List[str] = []
    if matched_proc:
        doctor_questions.extend(matched_proc.get("doctor_questions", []))
    elif not is_opd_only:
        doctor_questions.extend(get_default_doctor_questions())
    if matched_meds:
        ja_q = get_jan_aushadhi_doctor_question()
        if ja_q:
            doctor_questions.append(ja_q)

    # Provenance freshness summary across matched audit records
    checked_records: List[Dict[str, Any]] = []
    if matched_proc:
        checked_records.append(matched_proc)
    checked_records.extend(matched_meds)
    checked_records.extend(nppa_implant_caps)
    freshness_summary = check_freshness(checked_records, today=today)

    return {
        "is_opd_only": bool(is_opd_only),
        "matched_procedure": matched_proc,
        "reserved_for_govt_hospital": bool((matched_proc or {}).get("reserved_for_govt_hospital", False)),
        "implant_cost_separate": (matched_proc or {}).get("implant_cost_separate"),
        "package_inclusions": list((matched_proc or {}).get("package_inclusions", [])),
        "nppa_implant_caps": nppa_implant_caps,
        "quoted_amount_inr": int(quoted_amount) if quoted_amount is not None else None,
        "cost_verdict": cost_verdict,
        "cost_summary": cost_summary,
        "ratio_to_pmjay_max": ratio_to_pmjay_max,
        "exceeds_5l_cap": exceeds_5l_cap,
        "matched_medicines": matched_meds,
        "amrit_eligible_any": any(m.get("amrit_eligible") for m in matched_meds)
        or any(m.get("amrit_eligible") for m in nppa_implant_caps),
        "pharmacist_confirmation_guardrail": get_pharmacist_confirmation_guardrail(),
        "doctor_questions": doctor_questions[:4],
        "freshness_summary": freshness_summary,
        "metadata": {
            "procedures_source": PROCEDURES_DB["metadata"]["source_url"],
            "procedures_verified": PROCEDURES_DB["metadata"]["last_verified_date"],
            "medicines_source": MEDICINES_DB["metadata"]["source_url"],
            "medicines_verified": MEDICINES_DB["metadata"]["last_verified_date"],
        },
    }
