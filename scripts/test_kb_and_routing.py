"""Comprehensive Verification Suite for Raahat's Upgraded 6-File KB, Smart Lookup,
TTL Freshness Engine, Declarative Policy Routing, OPD Guard, Funding Waterfall & Zero-Bracket Crowdfunding.

Tests all 5 scenarios (deterministic offline + live Gemini parser & pipeline checks):
  1. 74yo in Pune (angioplasty ₹2.5L) -> Vay Vandana + MJPJAY + Section 41AA, zero Tier C clutter
  2. APL family in Hubli (knee replacement, 62yo) -> AB-ArK Cat B (30% co-pay + govt referral) + Yeshasvini check + NPPA knee implant cap
  3. OPD prescription (Atorva 20mg + Telma 40mg) -> exact-dose Jan Aushadhi match, zero inpatient PM-JAY pitch
  4. ₹18L cancer estimate in Ahmedabad (58yo) -> Gujarat PMJAY-MA ₹10L + RAN/GCRI RCC + AMRIT flag + Funding Waterfall + zero-[bracket] crowdfunding draft
  5. Simulated stale record (verified_date older than ttl_days) -> flags needs_live_check == True cleanly
"""
from __future__ import annotations

import datetime as dt
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.engine.audit import audit_medical_context
from app.engine.crowdfunding import (
    build_crowdfunding_fallback_draft,
    sanitize_crowdfunding_kit,
    should_generate_crowdfunding_kit,
)
from app.engine.eligibility import evaluate_eligibility
from app.engine.freshness import check_freshness, get_allowed_gov_source_domains
from app.pipeline import run_turn
from app.services.llm_gemini import parse_request
from app.services.sarvam import MEDICAL_KEYTERMS
from app.storage.sessions import SessionStore

TIER_C_IDS = {"yeshasvini_karnataka", "esic", "cghs_echs", "bocw_welfare"}
RAW_BRACKET_RE = re.compile(r"\[[^\]]+\]")


def run_offline_routing_tests() -> None:
    print("=== PART 1: Deterministic Engine, Policy Routing, Waterfall & TTL Freshness ===")

    # Check dynamic Sarvam STT keyterms (capped <= 50, balanced across all 4 KB files)
    assert 35 <= len(MEDICAL_KEYTERMS) <= 50, f"Unexpected keyterm count: {len(MEDICAL_KEYTERMS)}"
    assert any(k in MEDICAL_KEYTERMS for k in ("PM-JAY", "MJPJAY", "AB-ArK", "PMJAY-MA")), MEDICAL_KEYTERMS
    assert any(k in MEDICAL_KEYTERMS for k in ("Bengaluru", "Pune", "Ahmedabad", "Hubli-Dharwad")), MEDICAL_KEYTERMS

    # Check strict sources.json gov allowlist (must include official gov domains & exclude milaap.org)
    gov_domains = get_allowed_gov_source_domains()
    assert "pmjay.gov.in" in gov_domains and "nppaindia.nic.in" in gov_domains
    assert "charity.maharashtra.gov.in" in gov_domains
    assert "milaap.org" not in gov_domains, gov_domains

    # ------------------------------------------------------------------
    # SCENARIO 1: 74yo in Pune (angioplasty ₹2.5L)
    # ------------------------------------------------------------------
    slots1 = {
        "procedure_id": "cardiac_ptca",
        "procedure": "Coronary Angioplasty",
        "quote_inr": 250000,
        "age": 74,
        "state": "Maharashtra",
        "district": "Pune",
    }
    audit1 = audit_medical_context(
        None,
        procedure_id=slots1["procedure_id"],
        normalized_procedure=slots1["procedure"],
        quoted_amount_inr=slots1["quote_inr"],
    )
    elig1 = evaluate_eligibility(slots1, audit1)
    s1_ids = [s["id"] for s in elig1["eligible_schemes"]]

    assert audit1["matched_procedure"]["id"] == "cardiac_ptca"
    assert audit1["cost_verdict"] == "SIGNIFICANTLY_HIGH"
    assert len(audit1["package_inclusions"]) >= 4
    assert audit1["implant_cost_separate"]["applicable"] is True
    assert any(m["id"] == "nppa_stent_des" and m["nppa_ceiling_inr"] == 38933 for m in audit1["nppa_implant_caps"])
    assert "ayushman_vay_vandana" in s1_ids, s1_ids
    assert "mjpjay_maharashtra" in s1_ids, s1_ids
    assert "mh_section_41aa" in s1_ids, s1_ids
    assert not (set(s1_ids) & TIER_C_IDS), f"Tier C clutter leaked into Scenario 1: {s1_ids}"
    assert elig1["conditional_tier_c_check"] is None
    assert elig1["funding_waterfall"] is None
    print("[PASS 1/5 Offline] 74yo Pune Angioplasty ₹2.5L -> Vay Vandana + MJPJAY + Section 41AA + NPPA DES cap, ZERO Tier C clutter")

    # ------------------------------------------------------------------
    # SCENARIO 2: APL family in Hubli (knee replacement, 62yo)
    # ------------------------------------------------------------------
    slots2 = {
        "procedure_id": "ortho_tkr",
        "procedure": "Total Knee Replacement",
        "quote_inr": 260000,
        "age": 62,
        "state": "Karnataka",
        "district": "Hubli-Dharwad",
        "ration_card_type": "APL",
    }
    audit2 = audit_medical_context(
        None,
        procedure_id=slots2["procedure_id"],
        normalized_procedure=slots2["procedure"],
        quoted_amount_inr=slots2["quote_inr"],
    )
    elig2 = evaluate_eligibility(slots2, audit2)
    s2_ids = [s["id"] for s in elig2["eligible_schemes"]]
    ab_ark = next(s for s in elig2["eligible_schemes"] if s["id"] == "ab_ark_karnataka")

    assert audit2["matched_procedure"]["id"] == "ortho_tkr"
    assert ab_ark["status"] == "CO_PAY_ELIGIBLE", ab_ark
    assert "30%" in ab_ark["match_reason"] and "referral" in ab_ark["match_reason"].lower(), ab_ark["match_reason"]
    assert "pmjay" not in s2_ids, f"APL under-70 family should not be pitched BPL PM-JAY: {s2_ids}"
    assert not (set(s2_ids) & TIER_C_IDS), f"Should NOT dump Tier C directly when occupation_group is None: {s2_ids}"
    assert elig2["conditional_tier_c_check"] is not None
    assert elig2["conditional_tier_c_check"]["scheme_id"] == "yeshasvini_karnataka", elig2["conditional_tier_c_check"]
    assert any(m["id"] == "nppa_knee_cobalt_chromium" and m["nppa_ceiling_inr"] == 54720 for m in audit2["nppa_implant_caps"])
    assert any("KIMS" in h["name"] for h in elig2["nearby_hospitals"])
    print("[PASS 2/5 Offline] APL Hubli 62yo Knee Replacement -> AB-ArK Cat B (30% co-pay + referral) + Yeshasvini check + NPPA knee implant cap (₹54,720)")

    # ------------------------------------------------------------------
    # SCENARIO 3: OPD prescription (Atorva 20mg + Telma 40mg)
    # ------------------------------------------------------------------
    slots3 = {
        "is_opd_only": True,
        "medicines": [
            {"brand": "Atorva", "generic_salt": "Atorvastatin", "dose": "20mg"},
            {"brand": "Telma", "generic_salt": "Telmisartan", "dose": "40mg"},
        ],
    }
    audit3 = audit_medical_context(None, medicines=slots3["medicines"], is_opd_only=True)
    elig3 = evaluate_eligibility(slots3, audit3)
    m3_ids = [m["id"] for m in audit3["matched_medicines"]]

    assert audit3["is_opd_only"] is True and audit3["cost_verdict"] == "OPD_PRESCRIPTION_ONLY"
    assert m3_ids == ["atorvastatin_20mg", "telmisartan_40mg"], m3_ids
    assert "atorvastatin_10mg" not in m3_ids and "atorvastatin_40mg" not in m3_ids
    assert all(m["jan_aushadhi_mrp_inr"] is not None for m in audit3["matched_medicines"])
    assert all("pharmacist" in m["pharmacist_confirmation_guardrail"].lower() for m in audit3["matched_medicines"])
    assert elig3["is_opd_only"] is True
    assert elig3["eligible_schemes"] == [], f"OPD-only MUST NOT pitch inpatient schemes: {elig3['eligible_schemes']}"
    assert elig3["opd_savings_channels"] and any("Jan Aushadhi" in c["channel"] for c in elig3["opd_savings_channels"])
    print("[PASS 3/5 Offline] OPD Atorva 20mg + Telma 40mg -> exact-dose Jan Aushadhi match + guardrail, ZERO inpatient PM-JAY pitch")

    # ------------------------------------------------------------------
    # SCENARIO 4: ₹18L cancer estimate in Ahmedabad (58yo)
    # ------------------------------------------------------------------
    slots4 = {
        "procedure_id": "onco_major_surgery",
        "procedure": "Cancer Resection Surgery",
        "quote_inr": 1800000,
        "age": 58,
        "state": "Gujarat",
        "district": "Ahmedabad",
        "medicines": [{"brand": "Glivec", "generic_salt": "Imatinib", "dose": "400mg"}],
    }
    audit4 = audit_medical_context(
        None,
        procedure_id=slots4["procedure_id"],
        normalized_procedure=slots4["procedure"],
        quoted_amount_inr=slots4["quote_inr"],
        medicines=slots4["medicines"],
    )
    elig4 = evaluate_eligibility(slots4, audit4)
    s4_ids = [s["id"] for s in elig4["eligible_schemes"]]
    wf = elig4["funding_waterfall"]

    assert audit4["cost_verdict"] == "EXCEEDS_5L_CAP"
    assert audit4["amrit_eligible_any"] is True
    assert audit4["matched_medicines"][0]["id"] == "imatinib_400mg"
    assert audit4["matched_medicines"][0]["amrit_eligible"] is True
    assert "pmjay_ma_gujarat" in s4_ids and "ran_central" in s4_ids and "cmrf_gujarat" in s4_ids and "crowdfunding" in s4_ids
    assert elig4["nearby_hospitals"][0]["facility_type"] == "Regional Cancer Centre"
    assert "Gujarat Cancer" in elig4["nearby_hospitals"][0]["name"]
    assert wf is not None
    assert wf["primary_scheme_inr"] == 1000000, wf
    assert wf["govt_gap_relief"]["ran_hmcpf_max_inr"] == 1500000, wf
    assert "Gujarat Cancer & Research Institute (GCRI)" in wf["govt_gap_relief"]["ran_eligible_hospitals"], wf
    assert wf["remaining_gap_inr"] == 800000, wf

    assert should_generate_crowdfunding_kit(wants_crowdfunding=False, audit_result=audit4, eligibility_result=elig4)
    cf4 = build_crowdfunding_fallback_draft(None, slots4, audit4)
    assert "(58 years old)" in cf4["english_story"], cf4["english_story"]
    for field in ("campaign_title", "english_story", "whatsapp_share_text"):
        assert not RAW_BRACKET_RE.search(cf4[field]), f"Raw [bracket] found in {field}: {cf4[field]}"
    # Also verify sanitizer strips hostile LLM bracket placeholders cleanly
    dirty_sanitized = sanitize_crowdfunding_kit(
        {
            "campaign_title": "Help [Patient Name] at [Hospital]",
            "english_story": "[Patient Name] needs [Amount] at [Hospital Name] in [City].",
            "whatsapp_share_text": "Donate at [Campaign Link] now!",
        },
        slots=slots4,
        audit_result=audit4,
    )
    for field in ("campaign_title", "english_story", "whatsapp_share_text"):
        assert not RAW_BRACKET_RE.search(dirty_sanitized[field]), dirty_sanitized[field]
    print("[PASS 4/5 Offline] ₹18L Ahmedabad Oncology (58yo) -> PMJAY-MA ₹10L + RAN/GCRI RCC #1 + AMRIT + Funding Waterfall (₹10L/₹8L gap) + zero-[bracket] crowdfunding")

    # ------------------------------------------------------------------
    # SCENARIO 5: Simulated stale record (verified_date older than ttl_days)
    # ------------------------------------------------------------------
    stale_record = {
        "id": "stale_scheme_test",
        "verified_date": "2026-01-01",
        "ttl_days": 30,
    }
    fresh_record = {
        "id": "fresh_scheme_test",
        "verified_date": "2026-11-29",
        "ttl_days": 30,
    }
    fr_stale = check_freshness([stale_record, fresh_record], today=dt.date(2026, 11, 29))
    assert fr_stale["needs_live_check"] is True, fr_stale
    assert fr_stale["stale_record_ids"] == ["stale_scheme_test"], fr_stale
    assert fr_stale["oldest_verified_date"] == "2026-01-01", fr_stale

    # Also simulate future date past hospital/procedure TTL via audit_medical_context(today=...)
    audit_future = audit_medical_context(
        None,
        procedure_id="cardiac_ptca",
        quoted_amount_inr=250000,
        today=dt.date(2027, 6, 1),
    )
    assert audit_future["freshness_summary"]["needs_live_check"] is True
    assert "cardiac_ptca" in audit_future["freshness_summary"]["stale_record_ids"]
    print("[PASS 5/5 Offline] Staleness & TTL Engine -> flags needs_live_check == True cleanly on expired records")


def run_live_gemini_parser_and_e2e_checks() -> None:
    print("\n=== PART 2: Live Gemini Parser & Pipeline End-to-End Verification ===")
    settings = get_settings()
    empty_sess = {
        "stage": "INTAKE",
        "pending_slot": None,
        "asked_slots": [],
        "has_doc": False,
        "previous_lang": "en-IN",
        "known_slots": {},
        "history": [],
    }

    # Check 1: Gemini parser extracts 74yo Pune angioplasty ₹2.5L
    p1 = parse_request(
        user_text="My grandfather is 74 years old in Pune and hospital quoted 2.5 lakh for angioplasty.",
        session_summary=empty_sess,
        settings=settings,
    )
    assert p1.procedure_id == "cardiac_ptca", p1
    assert p1.patient_age == 74 and p1.state == "Maharashtra" and p1.district == "Pune", p1
    assert int(p1.quoted_amount_inr or 0) == 250000 and p1.is_opd_only is False, p1
    print(f"[PASS Gemini Parser 1] Pune 74yo Angioplasty -> proc_id={p1.procedure_id}, state={p1.state}, age={p1.patient_age}, quote={p1.quoted_amount_inr}")

    # Check 2: Gemini parser detects APL + Hubli + Knee Replacement + 62yo
    p2 = parse_request(
        user_text="We are an APL ration card family in Hubli. My 62 year old mother needs total knee replacement.",
        session_summary=empty_sess,
        settings=settings,
    )
    assert p2.procedure_id == "ortho_tkr", p2
    assert p2.ration_card_type == "APL" and p2.state == "Karnataka" and p2.patient_age == 62, p2
    print(f"[PASS Gemini Parser 2] APL Hubli 62yo TKR -> proc_id={p2.procedure_id}, rc={p2.ration_card_type}, state={p2.state}, district={p2.district}")

    # Check 3: Live E2E OPD prescription turn (must skip INTAKE & emit ZERO inpatient PM-JAY pitch!)
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        store = SessionStore(tmp_db.name)
        t_opd = run_turn(
            phone="kb_routing_opd_user",
            user_query="My doctor gave monthly BP and cholesterol tablets: Atorva 20mg and Telma 40mg. How much do generic medicines cost at Jan Aushadhi?",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"[LIVE OPD TURN] stage={t_opd['stage']} | is_opd_only={t_opd['eligibility']['is_opd_only']} | meds={[m['id'] for m in t_opd['audit']['matched_medicines']]}")
        print("  TEXT:", t_opd["whatsapp_text"][:320])
        assert t_opd["stage"] == "AUDIT", f"OPD query should jump straight to AUDIT, got {t_opd['stage']}"
        assert t_opd["eligibility"]["is_opd_only"] is True
        assert t_opd["eligibility"]["eligible_schemes"] == []
        opd_med_ids = [m["id"] for m in t_opd["audit"]["matched_medicines"]]
        assert "atorvastatin_20mg" in opd_med_ids and "telmisartan_40mg" in opd_med_ids, opd_med_ids
        assert not re.search(r"\b(pm-?jay|mjpjay|ab-ark|ayushman bharat)\b", t_opd["whatsapp_text"], re.IGNORECASE), (
            f"OPD reply leaked inpatient scheme: {t_opd['whatsapp_text']}"
        )
    print("[PASS Live E2E 3] OPD prescription -> straight to AUDIT, exact Atorvastatin 20mg + Telmisartan 40mg, ZERO inpatient PM-JAY pitch")

    # Check 4: Live E2E ₹18L Ahmedabad Oncology (58yo) -> Waterfall + GCRI + zero-[bracket] crowdfunding draft
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        store = SessionStore(tmp_db.name)
        t_onco = run_turn(
            phone="kb_routing_onco_user",
            user_query="My 58 year old uncle in Ahmedabad has a ₹18 lakh estimate for cancer surgery and Glivec 400mg. We cannot afford this.",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"[LIVE ONCO TURN] stage={t_onco['stage']} | waterfall={t_onco['eligibility']['funding_waterfall']['primary_scheme_inr']}/{t_onco['eligibility']['funding_waterfall']['remaining_gap_inr']} | top_hosp={t_onco['eligibility']['nearby_hospitals'][0]['name']}")
        assert t_onco["stage"] == "AUDIT"
        assert t_onco["eligibility"]["funding_waterfall"]["primary_scheme_inr"] == 1000000
        assert t_onco["eligibility"]["funding_waterfall"]["remaining_gap_inr"] == 800000
        assert "Gujarat Cancer" in t_onco["eligibility"]["nearby_hospitals"][0]["name"]
        assert t_onco["crowdfunding_kit"] is not None
        for f in ("campaign_title", "english_story", "whatsapp_share_text"):
            assert not RAW_BRACKET_RE.search(t_onco["crowdfunding_kit"][f]), (
                f"Raw bracket found in live crowdfunding {f}: {t_onco['crowdfunding_kit'][f]}"
            )
    print("[PASS Live E2E 4] ₹18L Ahmedabad Oncology -> PMJAY-MA ₹10L waterfall + GCRI RCC + AMRIT + zero-[bracket] live Gemini crowdfunding kit")


if __name__ == "__main__":
    run_offline_routing_tests()
    run_live_gemini_parser_and_e2e_checks()
    print("\nALL KB, SMART LOOKUP, ROUTING, WATERFALL & TTL FRESHNESS TESTS PASSED!")
