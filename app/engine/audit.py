from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DATA_DIR


def _load_json(filename: str) -> Dict[str, Any]:
    path: Path = DATA_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


PROCEDURES_DB = _load_json("procedures_pmjay.json")
MEDICINES_DB = _load_json("medicines_nppa.json")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def match_procedure(query_text: str) -> Optional[Dict[str, Any]]:
    """Deterministically matches a diagnosis/procedure string against PM-JAY HBP 2022 benchmarks."""
    haystack = _normalize(query_text)
    if not haystack:
        return None

    best_match: Optional[Dict[str, Any]] = None
    best_score = 0

    for proc in PROCEDURES_DB["procedures"]:
        score = 0
        name_norm = _normalize(proc["name"])
        if name_norm in haystack:
            score += 10
        for alias in proc.get("aliases", []):
            alias_norm = _normalize(alias)
            if not alias_norm:
                continue
            if re.search(rf"(?<!\w){re.escape(alias_norm)}(?!\w)", haystack):
                score += 6 + min(len(alias_norm), 10)
            elif len(alias_norm) >= 4 and alias_norm in haystack:
                score += 4
        if score > best_score:
            best_score = score
            best_match = proc

    return best_match if best_score > 0 else None


def match_medicines(medicine_names: List[str], extra_text: str = "") -> List[Dict[str, Any]]:
    """Matches extracted or mentioned medicines against Jan Aushadhi / NPPA reference rates."""
    combined_items = [_normalize(m) for m in (medicine_names or []) if m]
    extra_norm = _normalize(extra_text)

    matched: List[Dict[str, Any]] = []
    seen_salts: set[str] = set()

    for med in MEDICINES_DB["medicines"]:
        salt = med["generic_salt"]
        if salt in seen_salts:
            continue
        salt_dose = re.search(r"\b(\d+\s*(?:mg|mcg))\b", salt.lower())
        salt_dose_val = salt_dose.group(1).replace(" ", "") if salt_dose else None
        aliases = [_normalize(a) for a in med.get("brand_aliases", [])] + [_normalize(salt)]
        hit = False
        for item in combined_items:
            item_dose = re.search(r"\b(\d+\s*(?:mg|mcg))\b", item)
            item_dose_val = item_dose.group(1).replace(" ", "") if item_dose else None
            if item_dose_val and salt_dose_val and item_dose_val != salt_dose_val:
                continue
            if any(a and (a in item or item in a) for a in aliases):
                hit = True
                break
        if not hit and extra_norm:
            if any(a and len(a) >= 4 and re.search(rf"(?<!\w){re.escape(a)}(?!\w)", extra_norm) for a in aliases):
                hit = True
        if hit:
            seen_salts.add(salt)
            savings_pct = 0
            if med["typical_branded_inr"] > 0:
                savings_pct = round(
                    (1 - (med["jan_aushadhi_inr"] / med["typical_branded_inr"])) * 100
                )
            matched.append({**med, "estimated_savings_pct": max(savings_pct, 0)})

    return matched


def audit_medical_context(
    doc_data: Optional[Dict[str, Any]],
    user_query: str = "",
) -> Dict[str, Any]:
    """Runs deterministic cost audit on uploaded document and/or user voice query."""
    doc = doc_data or {}
    proc_candidates = " ".join(
        filter(
            None,
            [
                str(doc.get("diagnosis_or_procedure") or ""),
                " ".join(doc.get("procedures") or []),
                user_query,
            ],
        )
    )
    matched_proc = match_procedure(proc_candidates)

    quoted_amount = doc.get("quoted_amount_inr")
    if quoted_amount is None:
        quoted_amount = _extract_amount_from_text(user_query)

    cost_verdict = "NO_QUOTE_PROVIDED"
    cost_summary = None
    exceeds_5l_cap = False
    ratio_to_pmjay_max: Optional[float] = None

    if quoted_amount is not None:
        try:
            quoted_amount = float(quoted_amount)
        except (TypeError, ValueError):
            quoted_amount = None

    if quoted_amount is not None:
        exceeds_5l_cap = quoted_amount > 500000
        if matched_proc:
            pm_min = matched_proc["pmjay_min_inr"]
            pm_max = matched_proc["pmjay_max_inr"]
            ratio_to_pmjay_max = round(quoted_amount / pm_max, 2) if pm_max else None
            if exceeds_5l_cap:
                cost_verdict = "EXCEEDS_5L_CAP"
                cost_summary = (
                    f"Quoted ₹{int(quoted_amount):,} exceeds the ₹5,00,000 standard PM-JAY cap "
                    f"(PM-JAY package reference: ₹{pm_min:,}–₹{pm_max:,}). Check state top-ups (e.g., ₹10L in Gujarat), RAN, and crowdfunding."
                )
            elif quoted_amount <= pm_max * 1.25:
                cost_verdict = "WITHIN_BENCHMARK"
                cost_summary = (
                    f"Quoted ₹{int(quoted_amount):,} is close to the indicative PM-JAY HBP benchmark "
                    f"(₹{pm_min:,}–₹{pm_max:,})."
                )
            elif quoted_amount <= pm_max * 2.0:
                cost_verdict = "ELEVATED"
                cost_summary = (
                    f"Quoted ₹{int(quoted_amount):,} is noticeably above the indicative PM-JAY package range "
                    f"(₹{pm_min:,}–₹{pm_max:,}). Ask for an itemized estimate and check cashless empanelled options."
                )
            else:
                cost_verdict = "SIGNIFICANTLY_HIGH"
                cost_summary = (
                    f"Quoted ₹{int(quoted_amount):,} is {ratio_to_pmjay_max}x the upper PM-JAY government package rate "
                    f"(₹{pm_min:,}–₹{pm_max:,}). Strongly advise requesting an itemized bill breakdown and checking an empanelled hospital."
                )
        elif exceeds_5l_cap:
            cost_verdict = "EXCEEDS_5L_CAP"
            cost_summary = (
                f"Quoted ₹{int(quoted_amount):,} exceeds the ₹5,00,000 PM-JAY ceiling. "
                "Explore state top-up schemes, Rashtriya Arogya Nidhi, and verified medical crowdfunding."
            )
        else:
            cost_verdict = "UNMATCHED_PROCEDURE_QUOTE"
            cost_summary = (
                f"Quoted ₹{int(quoted_amount):,}. This procedure was not matched in our local PM-JAY table; "
                "ask the billing desk for the exact PM-JAY package code and an itemized estimate."
            )

    matched_meds = match_medicines(doc.get("medicines") or [], extra_text=user_query)

    doctor_questions: List[str] = []
    if matched_proc:
        doctor_questions.extend(matched_proc.get("doctor_questions", []))
    else:
        doctor_questions.extend(
            [
                "Can you give us an itemized written cost estimate separating room, doctor fees, tests, and consumables?",
                "Is this procedure covered cashlessly under Ayushman Bharat (PM-JAY) or our state health card here?",
                "Can we get copies of all diagnostic reports so we can check empanelled government/charitable hospital options too?",
            ]
        )
    if matched_meds:
        doctor_questions.append(
            "Can the pharmacist dispense the exact same generic salt from a Jan Aushadhi Kendra to reduce medicine costs?"
        )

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


def _extract_amount_from_text(text: str) -> Optional[float]:
    """Best-effort extraction of INR amounts like '2.8 lakh', '2,50,000', '18 lakhs', '₹3L'."""
    if not text:
        return None
    lower = text.lower().replace(",", "")
    # Match lakhs: e.g., 2.8 lakh / 2.5L / 18 lakhs
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l\b|लाख|ಲಕ್ಷ|લાખ)", lower)
    if m:
        return float(m.group(1)) * 100000
    # Match crores
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:crore|crores|cr\b)", lower)
    if m:
        return float(m.group(1)) * 10000000
    # Match explicit rupee amounts >= 1000
    m = re.search(r"(?:rs\.?|inr|₹)\s*(\d{4,8})", lower)
    if m:
        return float(m.group(1))
    return None
