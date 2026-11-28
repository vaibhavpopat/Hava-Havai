from __future__ import annotations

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

# Deterministic financial ratio thresholds (KEEP_IN_CONFIG)
WITHIN_BENCHMARK_MULTIPLIER = 1.25
ELEVATED_MULTIPLIER = 2.0

# Strict dosage guard regex (KEEP_IN_CONFIG) — preserves explicit `|` in (?:mg|mcg)
DOSE_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:mg|mcg))\b", re.IGNORECASE)
BARE_STRENGTH_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")


def _load_json(filename: str) -> Dict[str, Any]:
    path: Path = DATA_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


PROCEDURES_DB: Dict[str, Any] = _load_json("procedures_pmjay.json")
MEDICINES_DB: Dict[str, Any] = _load_json("medicines_nppa.json")

_PROCS_BY_ID: Dict[str, Dict[str, Any]] = {
    p["id"].strip().lower(): p for p in PROCEDURES_DB["procedures"]
}


def _normalize(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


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
    """Renders deterministic cost summary text using templates from data/procedures_pmjay.json."""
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

    pm_min = matched_proc["pmjay_min_inr"] if matched_proc else 0
    pm_max = matched_proc["pmjay_max_inr"] if matched_proc else 0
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
    """Two-step deterministic lookup:
    1. Exact canonical `procedure_id` match against data/procedures_pmjay.json.
    2. Fallback simple case-insensitive exact/substring match on Gemini's `normalized_procedure`.
    """
    if procedure_id:
        pid = _normalize(procedure_id)
        if pid in _PROCS_BY_ID:
            return _PROCS_BY_ID[pid]

    query = _normalize(normalized_procedure)
    if not query:
        return None

    # Step 2a: exact match on id, name, or alias
    for proc in PROCEDURES_DB["procedures"]:
        if query == _normalize(proc["id"]) or query == _normalize(proc["name"]):
            return proc
        for alias in proc.get("aliases", []):
            if query == _normalize(alias):
                return proc

    # Step 2b: simple case-insensitive substring match (prefer longest matching candidate)
    best_proc: Optional[Dict[str, Any]] = None
    best_len = 0
    for proc in PROCEDURES_DB["procedures"]:
        candidates = [_normalize(proc["name"])] + [_normalize(a) for a in proc.get("aliases", [])]
        for cand in candidates:
            if not cand or len(cand) < 3:
                continue
            if cand in query or query in cand:
                match_len = min(len(cand), len(query))
                if match_len > best_len:
                    best_len = match_len
                    best_proc = proc

    return best_proc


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
    """Matches Gemini-normalized medicine entries ({brand, generic_salt, dose} or string)
    against data/medicines_nppa.json with strict dosage guard."""
    matched: List[Dict[str, Any]] = []
    seen_salts: set[str] = set()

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
            salt_full = med["generic_salt"]
            salt_norm = _normalize(salt_full)
            salt_unit_dose = _extract_dose_str(salt_norm)
            salt_num_dose = _extract_dose_number(salt_norm)
            salt_base = DOSE_RE.sub("", salt_norm).strip()
            aliases = [_normalize(a) for a in med.get("brand_aliases", []) if a]

            # Strict unit-dose guard: never mismatch explicit strengths (e.g. 20mg vs 10mg, 50mcg vs 100mcg)
            if item_unit_dose and salt_unit_dose and item_unit_dose != salt_unit_dose:
                continue
            # Bare numeric dose guard when input specifies a strength number (e.g. "Atorva 20" vs "Atorvastatin 10mg")
            if not item_unit_dose and item_num_dose and salt_num_dose and item_num_dose != salt_num_dose:
                continue

            priority = 0
            # Step 1: Normalized generic salt match
            if parsed["generic_salt"] and (
                parsed["generic_salt"] == salt_norm
                or (item_salt_base and (item_salt_base == salt_base or item_salt_base in salt_base or salt_base in item_salt_base))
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

        if best_med and best_med["generic_salt"] not in seen_salts:
            seen_salts.add(best_med["generic_salt"])
            savings_pct = 0
            if best_med["typical_branded_inr"] > 0:
                savings_pct = round(
                    (1 - (best_med["jan_aushadhi_inr"] / best_med["typical_branded_inr"])) * 100
                )
            matched.append({**best_med, "estimated_savings_pct": max(savings_pct, 0)})

    return matched


def audit_medical_context(
    doc_data: Optional[Dict[str, Any]],
    *,
    procedure_id: Optional[str] = None,
    normalized_procedure: Optional[str] = None,
    quoted_amount_inr: Optional[float] = None,
    medicines: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Runs deterministic cost audit on Gemini-parsed slots and/or Vision OCR document data."""
    doc = doc_data or {}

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

    cost_verdict = "NO_QUOTE_PROVIDED"
    cost_summary = None
    exceeds_5l_cap = False
    ratio_to_pmjay_max: Optional[float] = None
    standard_cap = get_standard_cap_inr()

    if quoted_amount is not None:
        try:
            quoted_amount = float(quoted_amount)
        except (TypeError, ValueError):
            quoted_amount = None

    if quoted_amount is not None:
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

    doctor_questions: List[str] = []
    if matched_proc:
        doctor_questions.extend(matched_proc.get("doctor_questions", []))
    else:
        doctor_questions.extend(get_default_doctor_questions())
    if matched_meds:
        ja_q = get_jan_aushadhi_doctor_question()
        if ja_q:
            doctor_questions.append(ja_q)

    return {
        "matched_procedure": matched_proc,
        "quoted_amount_inr": int(quoted_amount) if quoted_amount is not None else None,
        "cost_verdict": cost_verdict,
        "cost_summary": cost_summary,
        "ratio_to_pmjay_max": ratio_to_pmjay_max,
        "exceeds_5l_cap": exceeds_5l_cap,
        "matched_medicines": matched_meds,
        "doctor_questions": doctor_questions[:4],
        "metadata": {
            "procedures_source": PROCEDURES_DB["metadata"]["source_url"],
            "procedures_verified": PROCEDURES_DB["metadata"]["last_verified_date"],
            "medicines_source": MEDICINES_DB["metadata"]["source_url"],
            "medicines_verified": MEDICINES_DB["metadata"]["last_verified_date"],
        },
    }
