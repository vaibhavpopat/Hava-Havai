from __future__ import annotations

import base64
import json
import re
import zlib
from typing import Any, Dict, List, Optional
from urllib.parse import quote, quote_plus

from app.engine.audit import (
    MEDICINES_DB,
    PROCEDURES_DB,
    build_cost_summary,
    enrich_medicine,
    enrich_procedure,
    get_default_doctor_questions,
    get_jan_aushadhi_doctor_question,
)
from app.engine.crowdfunding import (
    build_crowdfunding_fallback_draft,
    sanitize_crowdfunding_text,
)
from app.engine.eligibility import (
    HOSPITALS_DB,
    SCHEMES_DB,
    format_hospital_for_display,
    get_crowdfunding_platform_names,
    get_crowdfunding_platforms,
    get_default_fallback_scheme,
    get_handoff_links,
)
from app.engine.freshness import OFFICIAL_GOV_TRUST_LEVELS, SOURCES_DB, check_freshness
from app.engine.playbooks import PLAYBOOKS_DB, render_playbook
from app.engine.ui_copy import get_card_ui

TOKEN_PREFIX = "v1."
MAX_DECOMPRESSED_BYTES = 32768

_PROCS_BY_ID = {p["id"]: p for p in PROCEDURES_DB["procedures"]}
_MEDS_BY_ID = {m["id"]: m for m in MEDICINES_DB["medicines"]}
_MEDS_BY_DISPLAY_SALT = {
    f"{m['generic_salt']} {m.get('strength', '')}".strip(): m for m in MEDICINES_DB["medicines"]
}
_SCHEMES_BY_ID = {s["id"]: s for s in SCHEMES_DB["schemes"]}
_HOSPITALS_BY_NAME = {h["name"]: h for h in HOSPITALS_DB["hospitals"]}
_SOURCES_BY_ID = {s["source_id"]: s for s in SOURCES_DB.get("sources", [])}


def _clean_tel_digits(raw_num: str) -> str:
    return re.sub(r"[^0-9+]", "", raw_num or "")


def _format_hospital_card(hosp: Dict[str, Any]) -> Dict[str, Any]:
    """Hydrates a hospital dict with Google Maps tap-to-navigate URL and clean UI badges."""
    base = format_hospital_for_display(hosp) if "schemes" not in hosp else dict(hosp)
    if not base.get("maps_url"):
        query_parts = [base.get("name"), base.get("district"), base.get("state")]
        maps_query = " ".join(str(p).strip() for p in query_parts if p)
        base["maps_url"] = (
            f"https://maps.google.com/?q={quote_plus(maps_query)}"
            if maps_query
            else "https://hem.nha.gov.in/search"
        )

    fac_raw = str(base.get("facility_type") or base.get("type") or "Government").strip()
    fac_label = "Govt" if fac_raw.lower() == "government" else fac_raw

    badges: List[Dict[str, str]] = []
    if fac_label:
        style = (
            "navy"
            if fac_label in {"Govt", "Regional Cancer Centre"}
            else ("teal" if fac_label == "Charitable Trust" else "slate")
        )
        badges.append({"label": fac_label, "style": style})
    if base.get("has_amrit_pharmacy"):
        badges.append({"label": "AMRIT Pharmacy", "style": "navy_soft"})
    if base.get("has_jan_aushadhi"):
        badges.append({"label": "Jan Aushadhi", "style": "green"})

    base["display_facility_badge"] = fac_label
    base["badges"] = badges
    return base


def _build_helplines(
    state: Optional[str],
    *,
    is_opd_only: bool = False,
    has_medicines: bool = False,
) -> List[Dict[str, Any]]:
    """Builds tap-to-call tel: helplines from data/playbooks.json metadata.
    On OPD-only cards, inpatient PM-JAY/state SHA helplines are strictly omitted."""
    helpline_meta = PLAYBOOKS_DB.get("metadata", {}).get("escalation_helplines", {})
    out: List[Dict[str, Any]] = []
    seen_tel: set[str] = set()

    def _add(label: str, display: str, portal: Optional[str] = None, primary: bool = False) -> None:
        digits = _clean_tel_digits(display)
        if not digits or digits in seen_tel:
            return
        seen_tel.add(digits)
        out.append(
            {
                "label": label,
                "display": display.strip(),
                "tel_href": f"tel:{digits}",
                "portal": portal,
                "primary": primary,
            }
        )

    if not is_opd_only:
        nat = helpline_meta.get("National", {})
        _add(
            "National PM-JAY",
            str(nat.get("helpline") or "14555"),
            portal=nat.get("portal") or "https://cgrms.pmjay.gov.in/",
            primary=True,
        )

        if state:
            state_norm = state.strip().lower()
            for key, entry in helpline_meta.items():
                if key.lower() == state_norm:
                    scheme_short = key
                    if key == "Maharashtra":
                        scheme_short = "MJPJAY Maharashtra"
                    elif key == "Karnataka":
                        scheme_short = "SAST / AB-ArK"
                    elif key == "Gujarat":
                        scheme_short = "PMJAY-MA Gujarat"

                    raw_nums = [p.strip() for p in str(entry.get("helpline") or "").split("/") if p.strip()]
                    for idx, num in enumerate(raw_nums):
                        lbl = scheme_short if idx == 0 else f"{scheme_short} Toll-Free"
                        _add(lbl, num, portal=entry.get("portal"), primary=(idx == 0))

                    if entry.get("charity_commissioner_helpline"):
                        _add(
                            "MH Charity Commissioner",
                            str(entry["charity_commissioner_helpline"]),
                            portal=entry.get("charity_portal"),
                            primary=False,
                        )
                    break

    if is_opd_only or has_medicines:
        _add(
            "Jan Aushadhi Helpline",
            "1800-180-8080",
            portal="https://pmbi.co.in/",
            primary=is_opd_only,
        )

    return out


def _enrich_funding_waterfall(
    wf: Optional[Dict[str, Any]],
    *,
    state: Optional[str],
    nearby_hospitals: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Enriches funding_waterfall with CSS stacked horizontal bar percentages and clear breakdown."""
    if not isinstance(wf, dict):
        return None
    total = int(wf.get("total_estimated_bill_inr") or 0)
    if total <= 0:
        return None

    primary_inr = min(max(int(wf.get("primary_scheme_inr") or 0), 0), total)
    remaining_after_primary = max(total - primary_inr, 0)

    ggr = dict(wf.get("govt_gap_relief") or {})
    ran_cap = int(ggr.get("ran_hmcpf_max_inr") or 1500000)
    cmrf_cap = ggr.get("state_cmrf_max_inr")
    cmrf_cap_int = int(cmrf_cap) if cmrf_cap else None

    # Realistic Govt Gap Relief segment for visual bar: State CMRF cap (or ₹3L illustrative RAN/CMRF slice)
    if remaining_after_primary > 0:
        base_govt_slice = cmrf_cap_int if cmrf_cap_int else 300000
        govt_gap_bar_inr = min(remaining_after_primary, base_govt_slice)
    else:
        govt_gap_bar_inr = 0

    crowdfunding_gap_inr = max(remaining_after_primary - govt_gap_bar_inr, 0)

    primary_pct = round((primary_inr / total) * 100, 1)
    govt_gap_pct = round((govt_gap_bar_inr / total) * 100, 1)
    remaining_pct = round(max(100.0 - primary_pct - govt_gap_pct, 0.0), 1)

    ran_hospitals = ggr.get("ran_eligible_hospitals") or [
        h["name"]
        for h in nearby_hospitals
        if h.get("facility_type") in {"Regional Cancer Centre", "Government"}
    ]
    ggr.setdefault("ran_hmcpf_scheme", "Rashtriya Arogya Nidhi (RAN) & HMCPF Cancer Fund")
    ggr["ran_hmcpf_max_inr"] = ran_cap
    ggr["ran_eligible_hospitals"] = ran_hospitals
    if not ggr.get("summary"):
        cmrf_part = (
            f" + {ggr['state_cmrf_scheme']} (up to ₹{cmrf_cap_int:,})"
            if ggr.get("state_cmrf_scheme") and cmrf_cap_int
            else ""
        )
        ggr["summary"] = (
            f"Apply for RAN / HMCPF (up to ₹{ran_cap:,} strictly at Govt Hospitals / Regional Cancer Centres)"
            f"{cmrf_part}."
        )

    platforms = " / ".join(get_crowdfunding_platform_names())
    gap_channels = list(
        wf.get("gap_funding_channels")
        or [
            f"Verified Medical Crowdfunding ({platforms})",
            "Charitable Trust Hospitals & Hospital Medical Social Worker (MSW) Funds",
        ]
    )
    if (state or "").strip().lower() == "maharashtra" and not any(
        "41AA" in c for c in gap_channels
    ):
        gap_channels.append("Maharashtra Section 41AA Charitable Hospital Free/Concessional Beds")

    return {
        **wf,
        "total_estimated_bill_inr": total,
        "primary_scheme_name": wf.get("primary_scheme_name") or "Ayushman Bharat (PM-JAY)",
        "primary_scheme_inr": primary_inr,
        "govt_gap_relief": ggr,
        "govt_gap_bar_inr": govt_gap_bar_inr,
        "remaining_gap_inr": remaining_after_primary,
        "crowdfunding_gap_inr": crowdfunding_gap_inr,
        "primary_pct": primary_pct,
        "govt_gap_pct": govt_gap_pct,
        "remaining_pct": remaining_pct,
        "gap_funding_channels": gap_channels,
    }


def _collect_verified_sources(
    records: List[Dict[str, Any]],
    *,
    is_opd_only: bool = False,
) -> List[Dict[str, str]]:
    """Resolves deduplicated official .gov.in / regulator links from data/sources.json."""
    source_ids: List[str] = []
    seen: set[str] = set()

    def _add_sid(sid: Optional[str]) -> None:
        if sid and sid in _SOURCES_BY_ID and sid not in seen:
            seen.add(sid)
            source_ids.append(sid)

    for rec in records:
        if isinstance(rec, dict):
            _add_sid(rec.get("source_id"))

    if is_opd_only:
        _add_sid("pmbi_janaushadhi")
        _add_sid("hll_amrit")
        _add_sid("nppa_india")
    else:
        _add_sid("nha_pmjay")
        _add_sid("nha_beneficiary")

    resolved: List[Dict[str, str]] = []
    for sid in source_ids:
        src = _SOURCES_BY_ID[sid]
        if src.get("trust_level") not in OFFICIAL_GOV_TRUST_LEVELS:
            continue
        resolved.append(
            {
                "source_id": sid,
                "name": src["name"],
                "base_domain": src["base_domain"],
                "url": src["url"],
            }
        )

    # Prioritize .gov.in and .nic.in links first
    resolved.sort(
        key=lambda item: (
            0 if (".gov.in" in item["base_domain"] or ".nic.in" in item["base_domain"]) else 1,
            item["base_domain"],
        )
    )
    return resolved[:6]


def _infer_state(card: Dict[str, Any]) -> Optional[str]:
    elig = card.get("eligibility") or {}
    profile = elig.get("resolved_profile") or {}
    if profile.get("state"):
        return str(profile["state"])
    for h in elig.get("nearby_hospitals") or []:
        if h.get("state"):
            return str(h["state"])
    for s in elig.get("eligible_schemes") or []:
        states = [st for st in (s.get("states") or []) if st and st != "ALL"]
        if len(states) == 1:
            return str(states[0])
    return None


def _format_scheme_cover_display(scheme: Dict[str, Any]) -> str:
    """Formats a crisp, single-line cover / cap label for a scheme item on /card/{token}."""
    sid = str(scheme.get("id") or "").strip().lower()
    status = str(scheme.get("status") or "").strip().upper()
    cap = scheme.get("annual_cap_inr")

    if sid == "ab_ark_karnataka" and status == "CO_PAY_ELIGIBLE":
        return "30% Co-pay · Up to ₹1.5 Lakh"
    if sid == "ayushman_vay_vandana":
        return "Separate ₹5 Lakh (70+)"
    if sid == "mh_section_41aa":
        return "10% Free / 10% Concessional Beds"
    if sid == "esic_health":
        return "100% Cashless (No Cap)"
    if sid == "crowdfunding_guidance":
        return "0% Platform Fee Crowdfunding"

    if isinstance(cap, (int, float)) and cap > 0:
        if cap >= 100000:
            lakhs = cap / 100000.0
            lakh_str = f"{lakhs:.1f}".rstrip("0").rstrip(".")
            return f"Up to ₹{lakh_str} Lakh"
        return f"Up to ₹{int(cap):,}"

    return "Cashless / Relief Support"


def enrich_card_for_display(card: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures any card (stateless token or legacy DB payload) has all desk-ready companion fields
    and clean conditional visibility flags for a 1-screen collapsible mobile experience."""
    out = dict(card)
    audit = dict(out.get("audit") or {})
    elig = dict(out.get("eligibility") or {})
    doc = dict(out.get("document") or {})
    slots = dict(out.get("slots") or {})
    profile = dict(elig.get("resolved_profile") or {})

    lang_code = out.get("lang_code") or "en-IN"
    is_opd_only = bool(elig.get("is_opd_only") or audit.get("is_opd_only"))
    state = _infer_state(out)
    district = profile.get("district") or slots.get("district") or doc.get("district")
    age = profile.get("age") or slots.get("age")
    quoted_inr = audit.get("quoted_amount_inr")
    wants_cf = bool(out.get("wants_crowdfunding"))
    allow_high_cost = bool((quoted_inr is not None and quoted_inr > 500000) or wants_cf)

    # Hydrate scheme metadata, crisp cover_display, and deduplicated documents_to_carry
    hydrated_schemes: List[Dict[str, Any]] = []
    documents_to_carry: List[str] = []
    seen_docs: set[str] = set()
    for raw_s in elig.get("eligible_schemes") or []:
        s_copy = dict(raw_s)
        cat = _SCHEMES_BY_ID.get(s_copy.get("id") or "")
        if cat:
            s_copy.setdefault("annual_cap_inr", cat.get("annual_cap_inr"))
            s_copy.setdefault("eligibility_summary", cat.get("eligibility_summary"))
            s_copy.setdefault(
                "exclusions_or_conditions",
                cat.get("exclusions_or_conditions") or cat.get("exclusivity_note"),
            )
            s_copy.setdefault("hospital_restriction", cat.get("hospital_restriction"))
            s_copy.setdefault("required_docs", list(cat.get("required_docs") or []))
            s_copy.setdefault("official_url", cat.get("official_url"))
        s_copy["cover_display"] = _format_scheme_cover_display(s_copy)
        req_docs = list(s_copy.get("required_docs") or s_copy.get("required_documents") or [])
        s_copy["required_docs"] = req_docs
        for d in req_docs:
            d_clean = str(d or "").strip()
            d_key = d_clean.lower()
            if d_clean and d_key not in seen_docs:
                seen_docs.add(d_key)
                documents_to_carry.append(d_clean)
        hydrated_schemes.append(s_copy)
    elig["eligible_schemes"] = hydrated_schemes

    # Hydrate Tap-to-Navigate hospital cards (suppressed on OPD-only display)
    raw_hospitals = [] if is_opd_only else (elig.get("nearby_hospitals") or [])
    hydrated_hospitals = [_format_hospital_card(h) for h in raw_hospitals]
    elig["nearby_hospitals"] = hydrated_hospitals
    elig.setdefault("handoff_links", get_handoff_links())
    elig.setdefault("last_verified_date", SCHEMES_DB["metadata"]["last_verified_date"])

    # Hydrate Funding Waterfall bar metrics ONLY when >₹5L or explicitly requested
    wf = (
        _enrich_funding_waterfall(
            elig.get("funding_waterfall"),
            state=state,
            nearby_hospitals=hydrated_hospitals,
        )
        if allow_high_cost
        else None
    )
    elig["funding_waterfall"] = wf

    # Sanitize & enrich crowdfunding launch kit ONLY when >₹5L or explicitly requested
    cf = out.get("crowdfunding_kit") if allow_high_cost else None
    if isinstance(cf, dict):
        cf = {
            **cf,
            "campaign_title": sanitize_crowdfunding_text(str(cf.get("campaign_title") or "")),
            "english_story": sanitize_crowdfunding_text(str(cf.get("english_story") or "")),
        }
    elif allow_high_cost and wf is not None:
        cf = build_crowdfunding_fallback_draft(
            doc,
            {"state": state, "procedure": doc.get("diagnosis_or_procedure")},
            audit,
        )
    else:
        cf = None

    if isinstance(cf, dict):
        # 1. Auto-calculate suggested goal from funding waterfall gap (respecting ₹10,000 platform floor)
        suggested_goal: Optional[int] = None
        for cand in (
            (wf or {}).get("crowdfunding_gap_inr"),
            (wf or {}).get("remaining_gap_inr"),
            quoted_inr,
        ):
            try:
                val = int(round(float(cand))) if cand is not None else 0
            except (TypeError, ValueError):
                val = 0
            if val >= 10000:
                suggested_goal = val
                break

        # 2. Ensure recommended platforms (Milaap, Ketto, ImpactGuru) are always hydrated
        platforms_list = cf.get("recommended_platforms") or get_crowdfunding_platforms()
        if not cf.get("ngo_trust_grants"):
            from app.engine.eligibility import get_crowdfunding_scheme
            cf["ngo_trust_grants"] = list(get_crowdfunding_scheme().get("ngo_trust_grants", []))

        # 3. Build 1-tap WhatsApp appeal share URL
        wa_appeal = sanitize_crowdfunding_text(
            str(cf.get("whatsapp_share_text") or "")
        ).strip()
        if not wa_appeal:
            goal_part = f" (Goal: ₹{suggested_goal:,})" if suggested_goal else ""
            wa_appeal = (
                f"{cf.get('campaign_title') or 'Urgent Medical Fundraiser'}{goal_part}\n\n"
                f"{cf.get('english_story') or ''}"
            ).strip()
        wa_appeal_url = f"https://wa.me/?text={quote(wa_appeal[:1800])}" if wa_appeal else None

        # 4. Interactive Document Readiness Checklist (auto-mark estimate if quote/doc already present)
        raw_docs = list(cf.get("verification_checklist") or [])
        has_estimate = bool(quoted_inr is not None or doc.get("raw_summary_en"))
        checklist_items = [
            {
                "label": str(item),
                "ready": bool(has_estimate and ("estimate" in str(item).lower() or idx == 0)),
            }
            for idx, item in enumerate(raw_docs)
        ]

        cf = {
            **cf,
            "suggested_goal_inr": suggested_goal,
            "recommended_platforms": platforms_list,
            "whatsapp_share_text": wa_appeal,
            "whatsapp_appeal_url": wa_appeal_url,
            "checklist_items": checklist_items,
            "platform_criteria": (
                "Min goal ₹10,000+ · 0% platform fee (~2–3% payment gateway) · "
                "Direct hospital bank transfer preferred · Verified in 4–24 hrs"
            ),
        }
        out["crowdfunding_kit"] = cf
    else:
        out["crowdfunding_kit"] = None

    # Hydrate concise hospital-refusal desk playbook(s) for inpatient cards
    refusal_playbooks: List[Dict[str, Any]] = []
    if not is_opd_only and (hydrated_schemes or audit.get("matched_procedure") or quoted_inr is not None):
        proc_name = (
            (audit.get("matched_procedure") or {}).get("name")
            or doc.get("diagnosis_or_procedure")
        )
        top_scheme_name = hydrated_schemes[0]["name"] if hydrated_schemes else None
        pb_ids = ["cashless_refusal"]
        if (state or "").strip().lower() == "maharashtra":
            pb_ids.append("charity_bed_refusal")
        for pid in pb_ids:
            pb = render_playbook(
                pid,
                hospital_name=None,
                hospital_verified=False,
                city_or_district=district or state,
                state_name=state,
                procedure_name=proc_name,
                scheme_name=top_scheme_name,
            )
            if pb:
                refusal_playbooks.append(pb)

    # Compact patient context pills for the 1-screen top summary header
    context_pills: List[str] = []
    loc_label = ", ".join(p for p in [district, state] if p)
    if loc_label:
        context_pills.append(loc_label)
    if age not in (None, ""):
        context_pills.append(f"Age {age}")
    if is_opd_only:
        context_pills.append("OPD")
    elif (audit.get("matched_procedure") or {}).get("name"):
        proc_short = str(audit["matched_procedure"]["name"]).split("(")[0].strip()
        context_pills.append(proc_short)

    matched_meds = audit.get("matched_medicines") or []
    max_med_savings_pct = max(
        (int(m.get("estimated_savings_pct") or 0) for m in matched_meds),
        default=0,
    )

    # Collect provenance records for Freshness Stamp & official .gov.in source links
    prov_records: List[Dict[str, Any]] = []
    if audit.get("matched_procedure"):
        prov_records.append(audit["matched_procedure"])
    prov_records.extend(matched_meds)
    prov_records.extend(hydrated_schemes)
    prov_records.extend(hydrated_hospitals)

    existing_fresh = out.get("freshness") or elig.get("freshness_summary") or {}
    computed_fresh = check_freshness(prov_records)
    oldest_verified_date = (
        existing_fresh.get("oldest_verified_date")
        or computed_fresh.get("oldest_verified_date")
        or elig.get("last_verified_date")
        or SCHEMES_DB["metadata"]["last_verified_date"]
    )
    verified_sources = _collect_verified_sources(prov_records, is_opd_only=is_opd_only)

    out["lang_code"] = lang_code
    out["state"] = state
    out["is_opd_only"] = is_opd_only
    out["wants_crowdfunding"] = wants_cf
    out["audit"] = audit
    out["eligibility"] = elig
    out["context_pills"] = context_pills
    out["documents_to_carry"] = documents_to_carry
    out["refusal_playbooks"] = refusal_playbooks
    out["max_med_savings_pct"] = max_med_savings_pct
    out["helplines"] = _build_helplines(
        state,
        is_opd_only=is_opd_only,
        has_medicines=bool(matched_meds),
    )
    out["freshness"] = {
        "oldest_verified_date": oldest_verified_date,
        "verified_sources": verified_sources,
    }
    out["sections"] = {
        "show_cost_audit": bool(quoted_inr is not None or audit.get("matched_procedure")),
        "show_medicines": bool(matched_meds),
        "show_waterfall": bool(allow_high_cost and wf is not None),
        "show_crowdfunding": bool(allow_high_cost and cf is not None),
        "show_hospitals": bool((not is_opd_only) and hydrated_hospitals),
        "show_schemes": bool((not is_opd_only) and hydrated_schemes),
        "show_documents": bool((not is_opd_only) and documents_to_carry),
        "show_refusal_playbook": bool((not is_opd_only) and refusal_playbooks),
        "show_opd_channels": bool(is_opd_only and (elig.get("opd_savings_channels") or [])),
        "show_doctor_questions": bool(audit.get("doctor_questions")),
    }
    return out


def build_share_wa_url(
    card: Dict[str, Any],
    card_url: str,
    lang_code: Optional[str] = None,
) -> str:
    """Builds a localized 1-tap WhatsApp Family Group share URL (https://wa.me/?text=...)."""
    active_lang = lang_code or card.get("lang_code") or "en-IN"
    share_copy = get_card_ui(active_lang)["share_wa"]

    audit = card.get("audit") or {}
    elig = card.get("eligibility") or {}
    doc = card.get("document") or {}
    proc = audit.get("matched_procedure") or {}

    title = proc.get("name") or doc.get("diagnosis_or_procedure") or share_copy["default_title"]
    parts = [share_copy["header"].format(title=title)]
    if audit.get("quoted_amount_inr"):
        parts.append(share_copy["quoted"].format(amount=f"{int(audit['quoted_amount_inr']):,}"))
    if proc.get("pmjay_max_inr"):
        parts.append(
            share_copy["benchmark"].format(
                min_amt=f"{int(proc.get('pmjay_min_inr') or 0):,}",
                max_amt=f"{int(proc['pmjay_max_inr']):,}",
            )
        )
    schemes = elig.get("eligible_schemes") or []
    if schemes and not card.get("is_opd_only"):
        scheme_names = ", ".join(s.get("short_code") or s.get("name") for s in schemes[:2])
        parts.append(share_copy["schemes"].format(schemes=scheme_names))
    elif card.get("is_opd_only"):
        parts.append(share_copy["opd_savings"])
    parts.append(share_copy["full_card"].format(url=card_url))

    message = "\n".join(parts)
    return f"https://wa.me/?text={quote(message, safe='')}"


def _pack_minimal(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Packs only dynamic turn data + compact catalog IDs + lang_code ('l') so stateless URLs stay well < 2,000 chars."""
    doc = payload.get("document") or {}
    slots = payload.get("slots") or {}
    audit = payload.get("audit") or {}
    elig = payload.get("eligibility") or {}
    profile = elig.get("resolved_profile") or {}
    proc = audit.get("matched_procedure") or None
    cf = payload.get("crowdfunding_kit") or None
    fresh = (
        payload.get("freshness_summary")
        or audit.get("freshness_summary")
        or elig.get("freshness_summary")
        or {}
    )

    packed: Dict[str, Any] = {
        "l": payload.get("lang_code") or "en-IN",
    }

    is_opd = bool(elig.get("is_opd_only") or audit.get("is_opd_only") or slots.get("is_opd_only"))
    if is_opd:
        packed["opd"] = 1

    wants_cf = bool(payload.get("wants_crowdfunding"))
    if wants_cf:
        packed["wcf"] = 1

    state = profile.get("state") or slots.get("state") or doc.get("state")
    if state:
        packed["st"] = str(state)[:40]

    if proc and proc.get("id") in _PROCS_BY_ID:
        packed["p"] = proc["id"]
    elif doc.get("diagnosis_or_procedure"):
        packed["pt"] = str(doc["diagnosis_or_procedure"])[:110]

    if doc.get("hospital_or_city"):
        packed["hc"] = str(doc["hospital_or_city"])[:90]
    if doc.get("raw_summary_en") and not (proc and proc.get("id") in _PROCS_BY_ID):
        packed["rs"] = str(doc["raw_summary_en"])[:160]

    quoted_amount = audit.get("quoted_amount_inr")
    if quoted_amount is not None:
        packed["q"] = int(quoted_amount)
    if audit.get("cost_verdict"):
        packed["v"] = audit["cost_verdict"]

    med_ids = [
        m["id"]
        for m in (audit.get("matched_medicines") or [])[:6]
        if m.get("id") in _MEDS_BY_ID
    ]
    if med_ids:
        packed["m"] = med_ids

    if not is_opd:
        scheme_pairs = []
        for s in (elig.get("eligible_schemes") or [])[:5]:
            sid = s.get("id")
            if sid in _SCHEMES_BY_ID:
                scheme_pairs.append([sid, s.get("status", "CHECK_ELIGIBILITY")])
        if scheme_pairs:
            packed["s"] = scheme_pairs

        hosp_names = [
            h["name"]
            for h in (elig.get("nearby_hospitals") or [])[:4]
            if h.get("name") in _HOSPITALS_BY_NAME
        ]
        if hosp_names:
            packed["h"] = hosp_names

    allow_high_cost = bool((quoted_amount is not None and quoted_amount > 500000) or wants_cf)
    wf = elig.get("funding_waterfall") if allow_high_cost else None
    if isinstance(wf, dict) and wf.get("total_estimated_bill_inr"):
        ggr = wf.get("govt_gap_relief") or {}
        packed["wf"] = {
            "t": int(wf["total_estimated_bill_inr"]),
            "p": int(wf.get("primary_scheme_inr") or 0),
            "pn": str(wf.get("primary_scheme_name") or "")[:65],
            "r": int(ggr.get("ran_hmcpf_max_inr") or 1500000),
            "c": int(ggr["state_cmrf_max_inr"]) if ggr.get("state_cmrf_max_inr") else None,
            "cn": (str(ggr["state_cmrf_scheme"])[:55] if ggr.get("state_cmrf_scheme") else None),
        }

    oldest_date = fresh.get("oldest_verified_date") or elig.get("last_verified_date")
    if oldest_date:
        packed["ovd"] = str(oldest_date)[:10]

    if allow_high_cost and cf:
        clean_title = sanitize_crowdfunding_text(str(cf.get("campaign_title") or ""))[:110]
        clean_story = sanitize_crowdfunding_text(str(cf.get("english_story") or ""))[:600]
        packed["cf"] = {"t": clean_title, "s": clean_story}

    return packed


def _hydrate_minimal(packed: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuilds the full desk-ready template context from a compact stateless payload + local catalogs."""
    lang_code = packed.get("l") or "en-IN"
    is_opd = bool(packed.get("opd"))
    wants_cf = bool(packed.get("wcf"))
    state = packed.get("st")
    raw_proc = _PROCS_BY_ID.get(packed.get("p")) if packed.get("p") else None
    proc = enrich_procedure(raw_proc) if raw_proc else None
    quoted_amount = packed.get("q")
    verdict = packed.get("v") or ("OPD_PRESCRIPTION" if is_opd else "NO_QUOTE_PROVIDED")

    ratio = None
    if quoted_amount is not None and proc and proc.get("pmjay_max_inr"):
        ratio = round(quoted_amount / proc["pmjay_max_inr"], 2)

    cost_summary = build_cost_summary(
        quoted_amount=quoted_amount,
        matched_proc=proc,
        cost_verdict=verdict,
        ratio_to_pmjay_max=ratio,
    )

    matched_meds: List[Dict[str, Any]] = []
    for key in packed.get("m") or []:
        med = _MEDS_BY_ID.get(key) or _MEDS_BY_DISPLAY_SALT.get(key)
        if med:
            matched_meds.append(enrich_medicine(med))

    default_qs = get_default_doctor_questions()
    doctor_questions = list(proc.get("doctor_questions", default_qs)) if proc else list(default_qs)
    if matched_meds:
        ja_q = get_jan_aushadhi_doctor_question()
        if ja_q and ja_q not in doctor_questions:
            doctor_questions.append(ja_q)

    eligible_schemes: List[Dict[str, Any]] = []
    if not is_opd:
        for pair in packed.get("s") or []:
            if isinstance(pair, list) and len(pair) == 2 and pair[0] in _SCHEMES_BY_ID:
                s_obj = dict(_SCHEMES_BY_ID[pair[0]])
                s_obj["status"] = pair[1]
                s_obj["required_documents"] = list(s_obj.get("required_docs") or [])
                eligible_schemes.append(s_obj)
        if not eligible_schemes:
            default_scheme = get_default_fallback_scheme()
            if default_scheme:
                s_obj = dict(default_scheme)
                s_obj["status"] = "CHECK_ELIGIBILITY"
                s_obj["required_documents"] = list(s_obj.get("required_docs") or [])
                eligible_schemes.append(s_obj)

    nearby_hospitals = (
        []
        if is_opd
        else [
            _format_hospital_card(_HOSPITALS_BY_NAME[name])
            for name in (packed.get("h") or [])
            if name in _HOSPITALS_BY_NAME
        ]
    )

    allow_high_cost = bool((quoted_amount is not None and quoted_amount > 500000) or wants_cf)
    wf_raw = packed.get("wf") if allow_high_cost else None
    funding_waterfall = None
    if isinstance(wf_raw, dict) and wf_raw.get("t"):
        funding_waterfall = {
            "total_estimated_bill_inr": int(wf_raw["t"]),
            "primary_scheme_inr": int(wf_raw.get("p") or 0),
            "primary_scheme_name": wf_raw.get("pn") or "Ayushman Bharat (PM-JAY)",
            "govt_gap_relief": {
                "ran_hmcpf_max_inr": int(wf_raw.get("r") or 1500000),
                "state_cmrf_max_inr": wf_raw.get("c"),
                "state_cmrf_scheme": wf_raw.get("cn"),
            },
        }

    doc_out = {
        "diagnosis_or_procedure": (proc["name"] if proc else packed.get("pt")),
        "hospital_or_city": packed.get("hc"),
        "raw_summary_en": packed.get("rs"),
        "state": state,
    }

    cf_raw = packed.get("cf") if allow_high_cost else None
    crowdfunding_kit = None
    if isinstance(cf_raw, dict):
        fallback_cf = build_crowdfunding_fallback_draft(
            doc_out,
            {"state": state, "procedure": doc_out.get("diagnosis_or_procedure")},
            {"quoted_amount_inr": quoted_amount, "matched_procedure": proc},
        )
        crowdfunding_kit = {
            **fallback_cf,
            "campaign_title": sanitize_crowdfunding_text(cf_raw.get("t") or fallback_cf["campaign_title"]),
            "english_story": sanitize_crowdfunding_text(cf_raw.get("s") or fallback_cf["english_story"]),
        }

    opd_channels = []
    if is_opd:
        handoff = get_handoff_links()
        opd_channels.append(
            {
                "channel": "Jan Aushadhi Kendra (PMBJP)",
                "details": "50–85% savings on identical generic salts; check stock via Jan Aushadhi Sugam app or toll-free 1800-180-8080.",
                "url": handoff.get("janaushadhi_portal"),
            }
        )
        if any(m.get("amrit_eligible") for m in matched_meds):
            opd_channels.append(
                {
                    "channel": "AMRIT Pharmacy (HLL / MoHFW)",
                    "details": "Up to 50% discount off MRP on high-cost oncology/cardiac branded drugs even on private prescriptions.",
                    "url": handoff.get("amrit_portal"),
                }
            )

    base_card: Dict[str, Any] = {
        "lang_code": lang_code,
        "is_opd_only": is_opd,
        "wants_crowdfunding": wants_cf,
        "document": doc_out,
        "audit": {
            "is_opd_only": is_opd,
            "matched_procedure": proc,
            "quoted_amount_inr": quoted_amount,
            "cost_verdict": verdict,
            "cost_summary": cost_summary,
            "ratio_to_pmjay_max": ratio,
            "matched_medicines": matched_meds,
            "doctor_questions": doctor_questions[:4],
        },
        "eligibility": {
            "is_opd_only": is_opd,
            "resolved_profile": {"state": state},
            "last_verified_date": packed.get("ovd") or SCHEMES_DB["metadata"]["last_verified_date"],
            "eligible_schemes": eligible_schemes,
            "opd_savings_channels": opd_channels,
            "funding_waterfall": funding_waterfall,
            "nearby_hospitals": nearby_hospitals,
            "handoff_links": get_handoff_links(),
        },
        "freshness": {
            "oldest_verified_date": packed.get("ovd"),
        },
        "crowdfunding_kit": crowdfunding_kit,
    }
    return enrich_card_for_display(base_card)


def encode_card_token(payload: Dict[str, Any]) -> str:
    """Encodes an audit card into a compact, stateless compressed URL-safe base64 token."""
    minimal = _pack_minimal(payload)
    raw_json = json.dumps(minimal, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw_json, level=9)
    b64 = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
    return f"{TOKEN_PREFIX}{b64}"


def decode_card_token(token: str) -> Optional[Dict[str, Any]]:
    """Decodes a stateless v1.<base64> audit card token, returning None if invalid or legacy."""
    if not token or not token.startswith(TOKEN_PREFIX):
        return None
    b64_part = token[len(TOKEN_PREFIX) :]
    try:
        padding = "=" * (-len(b64_part) % 4)
        compressed = base64.urlsafe_b64decode(b64_part + padding)
        decomp = zlib.decompressobj()
        raw = decomp.decompress(compressed, MAX_DECOMPRESSED_BYTES + 1)
        if len(raw) > MAX_DECOMPRESSED_BYTES or decomp.unconsumed_tail:
            return None
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            return None
        if "audit" in data and "eligibility" in data:
            return enrich_card_for_display(data)
        return _hydrate_minimal(data)
    except Exception:
        return None
