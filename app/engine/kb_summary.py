"""Zero-key Knowledge Base explorer & deterministic offline auditor for Raahat's web UI.

Strictly imports ONLY local deterministic engine modules and data/*.json — NEVER instantiates
or imports Gemini, Sarvam, or Meta WhatsApp API clients.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.engine.audit import (
    MEDICINES_DB,
    PROCEDURES_DB,
    audit_medical_context,
    enrich_medicine,
    enrich_procedure,
)
from app.engine.eligibility import (
    HOSPITALS_DB,
    SCHEMES_DB,
    evaluate_eligibility,
    get_focus_states,
    verify_hospital_in_kb,
)
from app.engine.freshness import SOURCES_DB, check_freshness
from app.engine.playbooks import PLAYBOOKS_DB, render_playbook
from app.storage.card_codec import encode_card_token

SUPPORTED_UI_LANGS = {"en-IN", "hi-IN", "mr-IN", "kn-IN", "gu-IN"}


def _record_freshness_badge(records: List[Dict[str, Any]], fallback_date: str = "2026-11-29", fallback_ttl: int = 60) -> Dict[str, Any]:
    dates = [str(r.get("verified_date")) for r in records if r.get("verified_date")]
    ttls = [int(r.get("ttl_days")) for r in records if r.get("ttl_days") is not None]
    return {
        "verified_date": min(dates) if dates else fallback_date,
        "ttl_days": min(ttls) if ttls else fallback_ttl,
    }


def get_kb_summary() -> Dict[str, Any]:
    """Returns live counts, provenance badges, browseable previews across all 6 data/*.json files,
    and dynamic form catalogs for the zero-key Offline Auditor.
    """
    schemes = SCHEMES_DB.get("schemes") or []
    procedures = PROCEDURES_DB.get("procedures") or []
    medicines = MEDICINES_DB.get("medicines") or []
    hospitals = HOSPITALS_DB.get("hospitals") or []
    playbooks = PLAYBOOKS_DB.get("playbooks") or []
    sources = SOURCES_DB.get("sources") or []

    all_tagged = list(schemes) + list(procedures) + list(medicines) + list(hospitals) + list(playbooks)
    overall_fresh = check_freshness(all_tagged)
    sources_verified_date = str((SOURCES_DB.get("metadata") or {}).get("last_verified_date") or overall_fresh.get("oldest_verified_date") or "2026-11-29")

    counts = {
        "schemes": len(schemes),
        "procedures": len(procedures),
        "medicines": len(medicines),
        "hospitals": len(hospitals),
        "playbooks": len(playbooks),
        "sources": len(sources),
    }

    scheme_badge = _record_freshness_badge(schemes)
    proc_badge = _record_freshness_badge(procedures)
    med_badge = _record_freshness_badge(medicines)
    hosp_badge = _record_freshness_badge(hospitals)
    pb_badge = _record_freshness_badge(playbooks)

    schemes_preview = [
        {
            "id": s.get("id"),
            "name": s.get("name"),
            "short_code": s.get("short_code") or s.get("id"),
            "role": s.get("role"),
            "states": s.get("states") or [],
            "annual_cap_inr": s.get("annual_cap_inr"),
            "eligibility_summary": s.get("eligibility_summary") or "",
            "exclusions_or_conditions": s.get("exclusions_or_conditions") or s.get("exclusivity_note") or "",
            "hospital_restriction": s.get("hospital_restriction") or "",
            "helpline": s.get("helpline") or "",
            "official_url": s.get("official_url") or "",
            "verified_date": s.get("verified_date"),
            "ttl_days": s.get("ttl_days"),
        }
        for s in schemes
    ]

    procedures_preview = []
    for raw_p in procedures:
        p = enrich_procedure(raw_p)
        procedures_preview.append(
            {
                "id": p.get("id"),
                "name": p.get("name"),
                "specialty": p.get("specialty") or "General",
                "pmjay_min_inr": p.get("pmjay_min_inr"),
                "pmjay_max_inr": p.get("pmjay_max_inr"),
                "nppa_implant_cap_applicable": bool(p.get("nppa_implant_cap_applicable")),
                "govt_reserved_in_states": p.get("govt_reserved_in_states") or [],
                "verified_date": p.get("verified_date"),
                "ttl_days": p.get("ttl_days"),
            }
        )

    medicines_preview = []
    for raw_m in medicines:
        m = enrich_medicine(raw_m)
        medicines_preview.append(
            {
                "id": m.get("id"),
                "display_salt": m.get("display_salt"),
                "generic_salt": m.get("generic_salt"),
                "strength": m.get("strength") or "",
                "formulation": m.get("formulation") or "",
                "category": m.get("category") or "",
                "brand_aliases": (m.get("brand_aliases") or [])[:4],
                "jan_aushadhi_mrp_inr": m.get("jan_aushadhi_mrp_inr"),
                "branded_mrp_approx_inr": m.get("branded_mrp_approx_inr"),
                "nppa_ceiling_inr": m.get("nppa_ceiling_inr"),
                "amrit_eligible": bool(m.get("amrit_eligible")),
                "best_channel": m.get("best_channel"),
                "estimated_savings_pct": m.get("estimated_savings_pct", 0),
                "verified_date": m.get("verified_date"),
                "ttl_days": m.get("ttl_days"),
            }
        )

    hospitals_preview = [
        {
            "id": h.get("id"),
            "name": h.get("name"),
            "state": h.get("state"),
            "district": h.get("district"),
            "facility_type": h.get("facility_type") or h.get("type") or "Government",
            "lat": h.get("lat"),
            "lng": h.get("lng"),
            "has_amrit_pharmacy": bool(h.get("has_amrit_pharmacy")),
            "has_jan_aushadhi": bool(h.get("has_jan_aushadhi")),
            "accepted_schemes": h.get("accepted_schemes") or [],
            "verified_date": h.get("verified_date"),
            "ttl_days": h.get("ttl_days"),
        }
        for h in hospitals
    ]

    playbooks_preview = [
        {
            "id": pb.get("id"),
            "title": pb.get("title"),
            "applicable_states": pb.get("applicable_states") or [],
            "trigger_summary": pb.get("trigger_summary") or "",
            "escalation_helplines": pb.get("escalation_helplines") or {},
            "verified_date": pb.get("verified_date"),
            "ttl_days": pb.get("ttl_days"),
        }
        for pb in playbooks
    ]

    sources_preview = [
        {
            "source_id": src.get("source_id"),
            "name": src.get("name"),
            "base_domain": src.get("base_domain"),
            "url": src.get("url"),
            "geography": src.get("geography"),
            "trust_level": src.get("trust_level"),
            "categories": src.get("categories") or [],
            "verified_date": sources_verified_date,
            "ttl_days": 90,
        }
        for src in sources
    ]

    # Dynamic dropdown catalogs for Panel 2
    focus_states = sorted(get_focus_states())
    districts_by_state: Dict[str, List[str]] = {}
    for h in hospitals:
        st = str(h.get("state") or "").strip()
        dist = str(h.get("district") or "").strip()
        if st and dist:
            districts_by_state.setdefault(st, [])
            if dist not in districts_by_state[st]:
                districts_by_state[st].append(dist)
    for st in districts_by_state:
        districts_by_state[st].sort()

    opd_medicines_options = [
        {
            "id": m["id"],
            "label": (
                f"{m['display_salt']} ({m['brand_aliases'][0].title()})"
                if m["brand_aliases"]
                else m["display_salt"]
            ),
            "query_value": (
                f"{m['brand_aliases'][0].title()} {m['strength']}".strip()
                if m["brand_aliases"] and m["strength"].lower() not in m["brand_aliases"][0].lower()
                else (m["brand_aliases"][0].title() if m["brand_aliases"] else m["display_salt"])
            ),
            "category": m["category"],
            "formulation": m["formulation"],
        }
        for m in medicines_preview
        if str(m.get("formulation") or "").lower() != "implant"
    ]

    categories = [
        {
            "key": "schemes",
            "title": "Health Schemes",
            "file": "data/schemes.json",
            "count": counts["schemes"],
            "verified_date": scheme_badge["verified_date"],
            "ttl_days": scheme_badge["ttl_days"],
            "items": schemes_preview,
        },
        {
            "key": "procedures",
            "title": "PM-JAY Procedures",
            "file": "data/procedures.json",
            "count": counts["procedures"],
            "verified_date": proc_badge["verified_date"],
            "ttl_days": proc_badge["ttl_days"],
            "items": procedures_preview,
        },
        {
            "key": "medicines",
            "title": "Medicines & Implants",
            "file": "data/medicines.json",
            "count": counts["medicines"],
            "verified_date": med_badge["verified_date"],
            "ttl_days": med_badge["ttl_days"],
            "items": medicines_preview,
        },
        {
            "key": "hospitals",
            "title": "Empanelled Hospitals",
            "file": "data/hospitals.json",
            "count": counts["hospitals"],
            "verified_date": hosp_badge["verified_date"],
            "ttl_days": hosp_badge["ttl_days"],
            "items": hospitals_preview,
        },
        {
            "key": "playbooks",
            "title": "Refusal Playbooks",
            "file": "data/playbooks.json",
            "count": counts["playbooks"],
            "verified_date": pb_badge["verified_date"],
            "ttl_days": pb_badge["ttl_days"],
            "items": playbooks_preview,
        },
        {
            "key": "sources",
            "title": "Official Sources",
            "file": "data/sources.json",
            "count": counts["sources"],
            "verified_date": sources_verified_date,
            "ttl_days": 90,
            "items": sources_preview,
        },
    ]

    return {
        "counts": counts,
        "total_records": sum(counts.values()),
        "oldest_verified_date": overall_fresh.get("oldest_verified_date") or sources_verified_date,
        "categories": categories,
        "form_options": {
            "states": focus_states + ["Other"],
            "districts_by_state": districts_by_state,
            "procedures": procedures_preview,
            "medicines": opd_medicines_options,
        },
    }


def run_offline_audit(
    payload: Dict[str, Any],
    *,
    public_base_url: str = "",
) -> Dict[str, Any]:
    """Executes Raahat's full deterministic Cost Audit, Scheme Eligibility, Refusal Playbook,
    and Mobile Action Card generator with ZERO external API keys.
    """
    lang_code = str(payload.get("lang_code") or "en-IN").strip()
    if lang_code not in SUPPORTED_UI_LANGS:
        lang_code = "en-IN"

    state = str(payload.get("state") or "").strip() or None
    if state and state.lower() == "other":
        state = None
    district = str(payload.get("district") or "").strip() or None
    hospital_name = str(payload.get("hospital_name") or "").strip() or None
    procedure_id = str(payload.get("procedure_id") or "").strip() or None
    normalized_procedure = str(payload.get("procedure") or "").strip() or None

    raw_age = payload.get("age")
    age: Optional[int] = None
    if raw_age not in (None, ""):
        try:
            age = int(float(raw_age))
        except (TypeError, ValueError):
            age = None

    raw_quote = payload.get("quoted_amount_inr")
    quoted_amount_inr: Optional[float] = None
    if raw_quote not in (None, ""):
        try:
            q_val = float(raw_quote)
            if q_val > 0:
                quoted_amount_inr = q_val
        except (TypeError, ValueError):
            quoted_amount_inr = None

    raw_rc = str(payload.get("ration_card_type") or "").strip().upper()
    ration_card_type: Optional[str] = raw_rc if raw_rc in {"BPL", "APL", "AAY"} else None

    raw_meds = payload.get("medicines") or []
    medicines: List[str] = []
    if isinstance(raw_meds, str):
        medicines = [m.strip() for m in raw_meds.split(",") if m.strip()]
    elif isinstance(raw_meds, list):
        for m in raw_meds:
            if isinstance(m, str) and m.strip():
                medicines.append(m.strip())
            elif isinstance(m, dict):
                label = " ".join(
                    str(m.get(k) or "").strip() for k in ("brand", "generic_salt", "dose") if m.get(k)
                ).strip()
                if label:
                    medicines.append(label)

    is_opd_only = bool(payload.get("is_opd_only"))
    if not procedure_id and not normalized_procedure and quoted_amount_inr is None and medicines:
        is_opd_only = True

    hv = verify_hospital_in_kb(hospital_name, state=state, district=district)

    slots: Dict[str, Any] = {
        "procedure_id": None if is_opd_only else procedure_id,
        "procedure": None if is_opd_only else normalized_procedure,
        "quote_inr": None if is_opd_only else quoted_amount_inr,
        "state": state,
        "district": district,
        "age": age,
        "is_opd_only": is_opd_only,
        "ration_card": True if ration_card_type else None,
        "ration_card_type": ration_card_type,
        "hospital_name": hv.get("hospital_name"),
        "hospital_verified": bool(hv.get("hospital_verified")),
        "medicines": medicines,
    }

    doc_data: Dict[str, Any] = {
        "is_opd_only": is_opd_only,
        "procedure_id": slots["procedure_id"],
        "diagnosis_or_procedure": slots["procedure"],
        "quoted_amount_inr": slots["quote_inr"],
        "state": state,
        "district": district,
        "medicines": medicines,
    }

    audit_result = audit_medical_context(
        doc_data,
        procedure_id=slots["procedure_id"],
        normalized_procedure=slots["procedure"],
        quoted_amount_inr=slots["quote_inr"],
        medicines=medicines,
        is_opd_only=is_opd_only,
    )
    eligibility_result = evaluate_eligibility(slots, audit_result, doc_data)

    all_records: List[Dict[str, Any]] = []
    if audit_result.get("matched_procedure"):
        all_records.append(audit_result["matched_procedure"])
    all_records.extend(audit_result.get("matched_medicines") or [])
    all_records.extend(audit_result.get("nppa_implant_caps") or [])
    all_records.extend(eligibility_result.get("eligible_schemes") or [])
    all_records.extend(eligibility_result.get("nearby_hospitals") or [])
    freshness = check_freshness(all_records)
    audit_result["freshness_summary"] = freshness
    eligibility_result["freshness_summary"] = freshness

    # Render hospital refusal playbooks for inpatient cases
    playbooks: List[Dict[str, Any]] = []
    if not bool(eligibility_result.get("is_opd_only") or is_opd_only):
        resolved_state = (eligibility_result.get("resolved_profile") or {}).get("state") or state
        resolved_district = (eligibility_result.get("resolved_profile") or {}).get("district") or district
        proc_name = (
            (audit_result.get("matched_procedure") or {}).get("name")
            or normalized_procedure
            or "your advised treatment"
        )
        schemes = eligibility_result.get("eligible_schemes") or []
        top_scheme = schemes[0]["name"] if schemes else None
        pb_ids = ["cashless_refusal", "extra_cash_demand"]
        if (resolved_state or "").strip().lower() == "maharashtra":
            pb_ids.append("charity_bed_refusal")
        for pid in pb_ids:
            pb = render_playbook(
                pid,
                hospital_name=hv.get("hospital_name"),
                hospital_verified=bool(hv.get("hospital_verified")),
                city_or_district=resolved_district or resolved_state,
                state_name=resolved_state,
                procedure_name=proc_name,
                scheme_name=top_scheme,
            )
            if pb:
                playbooks.append(pb)

    card_payload = {
        "lang_code": lang_code,
        "wants_crowdfunding": False,
        "user_query": (
            f"Offline audit: {audit_result.get('matched_procedure', {}).get('name') or 'OPD Medicines'}"
            if audit_result.get("matched_procedure")
            else f"Offline OPD medicine check: {', '.join(medicines)}"
        ),
        "document": doc_data,
        "slots": slots,
        "audit": audit_result,
        "eligibility": eligibility_result,
        "crowdfunding_kit": None,
        "live_gov_notes": None,
        "freshness_summary": freshness,
        "spoken_reply": audit_result.get("cost_summary") or "",
    }
    card_token = encode_card_token(card_payload)
    card_path = f"/card/{card_token}"
    base = (public_base_url or "").strip().rstrip("/")
    card_url = f"{base}{card_path}" if base else card_path

    return {
        "ok": True,
        "lang_code": lang_code,
        "is_opd_only": bool(eligibility_result.get("is_opd_only") or is_opd_only),
        "slots": slots,
        "hospital_verification": hv,
        "audit": audit_result,
        "eligibility": eligibility_result,
        "playbooks": playbooks,
        "freshness": freshness,
        "card_token": card_token,
        "card_path": card_path,
        "card_url": card_url,
    }
