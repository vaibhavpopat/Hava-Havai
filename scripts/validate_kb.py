"""Strict Knowledge Base Validator for Raahat's 6 provenance-tagged JSON datasets under data/:
  1. data/sources.json
  2. data/schemes.json
  3. data/procedures.json
  4. data/medicines.json
  5. data/hospitals.json
  6. data/playbooks.json

Checks schema integrity, unique IDs, valid source_id references against sources.json,
valid ISO verified_date, positive ttl_days, verification_status enum, supporting_quote,
and cross-file referential integrity (e.g. hospital accepted_schemes -> schemes.json).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

VALID_VERIFICATION_STATUSES = {"verified", "needs_confirmation"}
VALID_HOSPITAL_RESTRICTIONS = {
    "empanelled_any",
    "govt_only",
    "govt_or_empanelled",
    "govt_coe_only",
    "charitable_trust",
    "pharmacy_only",
}
VALID_FACILITY_TYPES = {"Government", "Regional Cancer Centre", "Private", "Charitable Trust"}
VALID_PROC_CATEGORIES = {"inpatient", "diagnostic"}

REQUIRED_SOURCE_DOMAINS = {
    "pmjay.gov.in",
    "beneficiary.nha.gov.in",
    "hem.nha.gov.in",
    "myscheme.gov.in",
    "pmbi.co.in",
    "lifecarehll.com",
    "nppa.gov.in",
    "jeevandayee.gov.in",
    "sast.karnataka.gov.in",
    "ma.gujarat.gov.in",
    "mohfw.gov.in",
    "pib.gov.in",
    "charity.maharashtra.gov.in",
}

REQUIRED_SCHEME_IDS = {
    "pmjay",
    "ayushman_vay_vandana",
    "pmjay_ma_gujarat",
    "mjpjay_maharashtra",
    "ab_ark_karnataka",
    "yeshasvini_karnataka",
    "esic",
    "cghs_echs",
    "bocw_welfare",
    "ran_central",
    "cmrf_karnataka",
    "cmrf_maharashtra",
    "cmrf_gujarat",
    "mh_section_41aa",
    "crowdfunding",
}

REQUIRED_PLAYBOOK_IDS = {
    "cashless_refusal",
    "extra_cash_demand",
    "discharge_withholding",
    "charity_bed_refusal",
}


def _load(filename: str) -> Dict[str, Any]:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing required KB file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_iso_date(val: Any, ctx: str, errors: List[str]) -> None:
    if not isinstance(val, str):
        errors.append(f"{ctx}: verified_date must be ISO string, got {val!r}")
        return
    try:
        dt.date.fromisoformat(val)
    except ValueError:
        errors.append(f"{ctx}: invalid ISO verified_date {val!r}")


def _validate_provenance(
    rec: Dict[str, Any],
    ctx: str,
    valid_source_ids: Set[str],
    expected_ttl: Set[int],
    errors: List[str],
) -> None:
    sid = rec.get("source_id")
    if not isinstance(sid, str) or sid not in valid_source_ids:
        errors.append(f"{ctx}: invalid or unknown source_id {sid!r}")

    _validate_iso_date(rec.get("verified_date"), ctx, errors)

    ttl = rec.get("ttl_days")
    if not isinstance(ttl, int) or ttl <= 0:
        errors.append(f"{ctx}: ttl_days must be a positive int, got {ttl!r}")
    elif expected_ttl and ttl not in expected_ttl:
        errors.append(f"{ctx}: ttl_days={ttl} not in expected set {sorted(expected_ttl)}")

    vs = rec.get("verification_status")
    if vs not in VALID_VERIFICATION_STATUSES:
        errors.append(f"{ctx}: invalid verification_status {vs!r}")

    quote = rec.get("supporting_quote")
    if not isinstance(quote, str) or len(quote.strip()) < 15:
        errors.append(f"{ctx}: supporting_quote missing or too short")


def main() -> int:
    errors: List[str] = []

    # 1. sources.json
    sources_doc = _load("sources.json")
    sources = sources_doc.get("sources") or []
    valid_source_ids: Set[str] = set()
    seen_domains: Set[str] = set()
    for idx, src in enumerate(sources):
        ctx = f"sources.json[{idx}]"
        for field in ("source_id", "name", "base_domain", "url", "geography", "categories", "trust_level"):
            if not src.get(field):
                errors.append(f"{ctx}: missing required field '{field}'")
        sid = src.get("source_id")
        if sid in valid_source_ids:
            errors.append(f"{ctx}: duplicate source_id '{sid}'")
        elif isinstance(sid, str):
            valid_source_ids.add(sid)
        if isinstance(src.get("base_domain"), str):
            seen_domains.add(src["base_domain"].lower())
        if not isinstance(src.get("categories"), list) or not src["categories"]:
            errors.append(f"{ctx}: categories must be a non-empty list")

    missing_domains = REQUIRED_SOURCE_DOMAINS - seen_domains
    if missing_domains:
        errors.append(f"sources.json: missing required official domains: {sorted(missing_domains)}")

    # 2. schemes.json
    schemes_doc = _load("schemes.json")
    s_meta = schemes_doc.get("metadata") or {}
    for mk in ("focus_states", "default_national_fallback_id", "handoff_links"):
        if not s_meta.get(mk):
            errors.append(f"schemes.json.metadata: missing '{mk}'")
    schemes = schemes_doc.get("schemes") or []
    scheme_ids: Set[str] = set()
    for idx, sch in enumerate(schemes):
        sid = sch.get("id")
        ctx = f"schemes.json[{sid or idx}]"
        if not isinstance(sid, str) or not sid:
            errors.append(f"{ctx}: missing id")
        elif sid in scheme_ids:
            errors.append(f"{ctx}: duplicate id '{sid}'")
        else:
            scheme_ids.add(sid)
        for req in ("name", "tier", "states", "required_docs", "helpline", "official_url"):
            if not sch.get(req):
                errors.append(f"{ctx}: missing required field '{req}'")
        if not isinstance(sch.get("min_age"), int) or sch["min_age"] < 0:
            errors.append(f"{ctx}: invalid min_age {sch.get('min_age')!r}")
        if not isinstance(sch.get("requires_bpl_or_ration"), bool):
            errors.append(f"{ctx}: requires_bpl_or_ration must be bool")
        if not isinstance(sch.get("opd_covered"), bool):
            errors.append(f"{ctx}: opd_covered must be bool")
        if sch.get("hospital_restriction") not in VALID_HOSPITAL_RESTRICTIONS:
            errors.append(f"{ctx}: invalid hospital_restriction {sch.get('hospital_restriction')!r}")
        if not isinstance(sch.get("stackable_with"), list):
            errors.append(f"{ctx}: stackable_with must be a list")
        if sch.get("annual_cap_inr") is not None and (not isinstance(sch["annual_cap_inr"], int) or sch["annual_cap_inr"] <= 0):
            errors.append(f"{ctx}: annual_cap_inr must be positive int or null")
        if sch.get("triggers_above_inr") is not None and (not isinstance(sch["triggers_above_inr"], int) or sch["triggers_above_inr"] <= 0):
            errors.append(f"{ctx}: triggers_above_inr must be positive int or null")
        _validate_provenance(sch, ctx, valid_source_ids, {30, 60}, errors)

    missing_schemes = REQUIRED_SCHEME_IDS - scheme_ids
    if missing_schemes:
        errors.append(f"schemes.json: missing required schemes: {sorted(missing_schemes)}")
    if s_meta.get("default_national_fallback_id") not in scheme_ids:
        errors.append("schemes.json.metadata.default_national_fallback_id does not match a scheme id")

    # 3. procedures.json
    procs_doc = _load("procedures.json")
    p_meta = procs_doc.get("metadata") or {}
    if not isinstance(p_meta.get("default_doctor_questions"), list) or len(p_meta["default_doctor_questions"]) < 3:
        errors.append("procedures.json.metadata: default_doctor_questions missing or < 3 items")
    procs = procs_doc.get("procedures") or []
    proc_ids: Set[str] = set()
    inpatient_count = 0
    diag_count = 0
    for idx, proc in enumerate(procs):
        pid = proc.get("id")
        ctx = f"procedures.json[{pid or idx}]"
        if not isinstance(pid, str) or not pid:
            errors.append(f"{ctx}: missing id")
        elif pid in proc_ids:
            errors.append(f"{ctx}: duplicate id '{pid}'")
        else:
            proc_ids.add(pid)
        for req in ("canonical_name", "specialty", "aliases", "package_inclusions"):
            if not proc.get(req):
                errors.append(f"{ctx}: missing required field '{req}'")
        cat = proc.get("category")
        if cat not in VALID_PROC_CATEGORIES:
            errors.append(f"{ctx}: invalid category {cat!r}")
        elif cat == "inpatient":
            inpatient_count += 1
        else:
            diag_count += 1
        rates = proc.get("pmjay_tier_rates")
        if not isinstance(rates, dict) or not all(k in rates for k in ("tier_x", "tier_y", "tier_z", "min_inr", "max_inr")):
            errors.append(f"{ctx}: pmjay_tier_rates must include tier_x, tier_y, tier_z, min_inr, max_inr")
        elif rates["min_inr"] > rates["max_inr"] or rates["min_inr"] <= 0:
            errors.append(f"{ctx}: invalid pmjay_tier_rates min/max: {rates}")
        imp = proc.get("implant_cost_separate")
        if not isinstance(imp, dict) or not isinstance(imp.get("applicable"), bool) or not imp.get("note"):
            errors.append(f"{ctx}: implant_cost_separate must be dict with bool 'applicable' and non-empty 'note'")
        if not isinstance(proc.get("reserved_for_govt_hospital"), bool):
            errors.append(f"{ctx}: reserved_for_govt_hospital must be bool")
        _validate_provenance(proc, ctx, valid_source_ids, {90}, errors)

    if not (40 <= inpatient_count <= 50):
        errors.append(f"procedures.json: expected 40-50 inpatient procedures, found {inpatient_count}")
    if not (10 <= diag_count <= 15):
        errors.append(f"procedures.json: expected 10-15 diagnostics, found {diag_count}")

    # 4. medicines.json
    meds_doc = _load("medicines.json")
    meds = meds_doc.get("medicines") or []
    med_ids: Set[str] = set()
    implant_count = 0
    for idx, med in enumerate(meds):
        mid = med.get("id")
        ctx = f"medicines.json[{mid or idx}]"
        if not isinstance(mid, str) or not mid:
            errors.append(f"{ctx}: missing id")
        elif mid in med_ids:
            errors.append(f"{ctx}: duplicate id '{mid}'")
        else:
            med_ids.add(mid)
        for req in ("generic_salt", "strength", "formulation", "pack_size", "brand_aliases", "availability_note"):
            if not med.get(req):
                errors.append(f"{ctx}: missing required field '{req}'")
        if not isinstance(med.get("branded_mrp_approx_inr"), (int, float)) or med["branded_mrp_approx_inr"] <= 0:
            errors.append(f"{ctx}: invalid branded_mrp_approx_inr {med.get('branded_mrp_approx_inr')!r}")
        if med.get("jan_aushadhi_mrp_inr") is not None and med["jan_aushadhi_mrp_inr"] <= 0:
            errors.append(f"{ctx}: invalid jan_aushadhi_mrp_inr {med.get('jan_aushadhi_mrp_inr')!r}")
        if med.get("nppa_ceiling_inr") is not None and med["nppa_ceiling_inr"] <= 0:
            errors.append(f"{ctx}: invalid nppa_ceiling_inr {med.get('nppa_ceiling_inr')!r}")
        if not isinstance(med.get("amrit_eligible"), bool):
            errors.append(f"{ctx}: amrit_eligible must be bool")
        is_implant = med.get("formulation") == "Implant"
        if is_implant:
            implant_count += 1
        _validate_provenance(med, ctx, valid_source_ids, {90} if is_implant else {30}, errors)

    if not (80 <= len(meds) <= 100):
        errors.append(f"medicines.json: expected 80-100 medicines/implants, found {len(meds)}")
    if implant_count < 4:
        errors.append(f"medicines.json: expected NPPA-capped stents & knee implants, found only {implant_count}")

    # 5. hospitals.json
    hosps_doc = _load("hospitals.json")
    hosps = hosps_doc.get("hospitals") or []
    hubs: Dict[tuple[str, str], int] = {}
    rcc_names: Set[str] = set()
    for idx, h in enumerate(hosps):
        hname = h.get("name")
        ctx = f"hospitals.json[{hname or idx}]"
        for req in ("name", "district", "state", "specialties", "accepted_schemes"):
            if not h.get(req):
                errors.append(f"{ctx}: missing required field '{req}'")
        ftype = h.get("facility_type")
        if ftype not in VALID_FACILITY_TYPES:
            errors.append(f"{ctx}: invalid facility_type {ftype!r}")
        if ftype == "Regional Cancer Centre":
            rcc_names.add(str(hname))
        if not isinstance(h.get("has_amrit_pharmacy"), bool) or not isinstance(h.get("has_jan_aushadhi"), bool):
            errors.append(f"{ctx}: has_amrit_pharmacy and has_jan_aushadhi must be bool")
        lat = h.get("lat")
        lng = h.get("lng")
        if not isinstance(lat, (int, float)) or isinstance(lat, bool) or not (6.0 <= float(lat) <= 38.0):
            errors.append(f"{ctx}: invalid or missing lat {lat!r} (expected India latitude 6.0..38.0)")
        if not isinstance(lng, (int, float)) or isinstance(lng, bool) or not (68.0 <= float(lng) <= 98.0):
            errors.append(f"{ctx}: invalid or missing lng {lng!r} (expected India longitude 68.0..98.0)")
        for sid in h.get("accepted_schemes") or []:
            if sid not in scheme_ids:
                errors.append(f"{ctx}: accepted_schemes references unknown scheme id '{sid}'")
        hub_key = (str(h.get("state")), str(h.get("district")))
        hubs[hub_key] = hubs.get(hub_key, 0) + 1
        _validate_provenance(h, ctx, valid_source_ids, {14}, errors)

    if not (12 <= len(hubs) <= 16):
        errors.append(f"hospitals.json: expected 12-15 hubs, found {len(hubs)}")
    for hub, count in hubs.items():
        if not (3 <= count <= 5):
            errors.append(f"hospitals.json: hub {hub} has {count} facilities (expected 3-5)")
    for key_hub_marker in ("Kidwai", "Tata Memorial", "Gujarat Cancer"):
        if not any(key_hub_marker in r for r in rcc_names):
            errors.append(f"hospitals.json: missing explicit Regional Cancer Centre tag for '{key_hub_marker}'")

    # 6. playbooks.json
    pb_doc = _load("playbooks.json")
    pbs = pb_doc.get("playbooks") or []
    pb_ids: Set[str] = set()
    bracket_re = re.compile(r"\[[^\]]+\]")
    for idx, pb in enumerate(pbs):
        pbid = pb.get("id")
        ctx = f"playbooks.json[{pbid or idx}]"
        if not isinstance(pbid, str) or not pbid:
            errors.append(f"{ctx}: missing id")
        elif pbid in pb_ids:
            errors.append(f"{ctx}: duplicate id '{pbid}'")
        else:
            pb_ids.add(pbid)
        for req in ("title", "what_to_say_at_desk", "steps", "grievance_template", "escalation_helplines"):
            if not pb.get(req):
                errors.append(f"{ctx}: missing required field '{req}'")
        tmpl = str(pb.get("grievance_template") or "")
        if bracket_re.search(tmpl):
            errors.append(f"{ctx}: grievance_template must NOT contain raw [brackets]: {tmpl}")
        _validate_provenance(pb, ctx, valid_source_ids, {60}, errors)

    missing_pbs = REQUIRED_PLAYBOOK_IDS - pb_ids
    if missing_pbs:
        errors.append(f"playbooks.json: missing required playbooks: {sorted(missing_pbs)}")

    if errors:
        print(f"KB VALIDATION FAILED ({len(errors)} error(s)):")
        for err in errors:
            print("  -", err)
        return 1

    print("ALL 6 KNOWLEDGE BASE FILES PASSED STRICT SCHEMA & PROVENANCE VALIDATION!")
    print(f"  1. data/sources.json    : {len(sources)} trusted official/institutional sources")
    print(f"  2. data/schemes.json    : {len(schemes)} schemes across 5 policy tiers")
    print(f"  3. data/procedures.json : {len(procs)} total ({inpatient_count} inpatient + {diag_count} diagnostics)")
    print(f"  4. data/medicines.json  : {len(meds)} total ({len(meds) - implant_count} medicines + {implant_count} NPPA implants)")
    print(f"  5. data/hospitals.json  : {len(hosps)} facilities across {len(hubs)} KA/MH/GJ hubs ({len(rcc_names)} RCCs)")
    print(f"  6. data/playbooks.json  : {len(pbs)} hospital-refusal & patient-rights playbooks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
