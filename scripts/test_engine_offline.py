"""Offline unit test for deterministic two-step audit, declarative eligibility, crowdfunding,
stateless card codec, dynamic STT keyterms, ui_copy.json, and SQLite sessions."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.engine.audit import audit_medical_context, match_medicines, match_procedure
from app.engine.crowdfunding import (
    build_crowdfunding_fallback_draft,
    should_generate_crowdfunding_kit,
)
from app.engine.eligibility import evaluate_eligibility, get_focus_states
from app.engine.ui_copy import get_fallback_text, get_reset_copy, get_slot_buttons
from app.services.sarvam import MEDICAL_KEYTERMS
from app.storage.card_codec import decode_card_token, encode_card_token
from app.storage.sessions import SessionStore


def run_tests() -> None:
    print("=== Raahat Offline Deterministic Engine Tests ===")

    # Test 0: Declarative config & dynamic data/*.json loading
    focus_states = get_focus_states()
    assert {"Karnataka", "Maharashtra", "Gujarat"}.issubset(focus_states) and len(focus_states) >= 18, focus_states
    assert 10 < len(MEDICAL_KEYTERMS) <= 50, f"Unexpected keyterm count: {len(MEDICAL_KEYTERMS)}"
    assert get_slot_buttons("state", "mr-IN") == []
    age_btns = get_slot_buttons("age", "mr-IN")
    assert [b["id"] for b in age_btns] == ["slot:age:under_70", "slot:age:70+"], age_btns
    assert get_fallback_text("stt_empty", "hi-IN") != get_fallback_text("stt_empty", "en-IN")
    assert get_reset_copy("kn-IN")["voice_script"]
    print(f"[PASS] Scenario 0: Declarative FOCUS_STATES ({len(focus_states)} states), ui_copy.json, dynamic MEDICAL_KEYTERMS ({len(MEDICAL_KEYTERMS)} <= 50)")

    # Test 1: 72-year-old father in Hubli with ₹2.8L Angioplasty quote (Gemini-parsed structured slots)
    doc1 = {
        "document_type": "quotation",
        "procedure_id": "cardiac_ptca",
        "diagnosis_or_procedure": "Coronary Angioplasty (PTCA) with DES Stent",
        "procedures": ["PTCA"],
        "quoted_amount_inr": 280000,
        "medicines": ["Atorva 20", "Clopilet 75", "Pan 40"],
        "hospital_or_city": "Private Heart Care, Hubli",
        "state": "Karnataka",
        "district": "Hubli-Dharwad",
    }
    slots1 = {
        "procedure_id": "cardiac_ptca",
        "procedure": "Coronary Angioplasty",
        "quote_inr": 280000,
        "age": 72,
        "state": "Karnataka",
        "district": "Hubli-Dharwad",
        "medicines": [
            {"brand": "Atorva", "generic_salt": "Atorvastatin", "dose": "20mg"},
            {"brand": "Clopilet", "generic_salt": "Clopidogrel", "dose": "75mg"},
            {"brand": "Pan 40", "generic_salt": "Pantoprazole", "dose": "40mg"},
        ],
    }

    # Verify two-step procedure lookup: Step 1 exact procedure_id & Step 2 fallback normalized_procedure
    assert match_procedure(procedure_id="cardiac_ptca")["id"] == "cardiac_ptca"
    assert match_procedure(procedure_id=None, normalized_procedure="Coronary Angioplasty")["id"] == "cardiac_ptca"
    assert match_procedure(procedure_id="unknown_id", normalized_procedure="Cataract Surgery")["id"] == "ophth_cataract"

    # Verify strict dosage guard (Atorvastatin 20mg MUST match 20mg, NOT 10mg; Levothyroxine 50mcg MUST match 50mcg)
    meds_strict = match_medicines([
        {"brand": "Atorva", "generic_salt": "Atorvastatin", "dose": "20mg"},
        {"brand": "Thyronorm", "generic_salt": "Levothyroxine", "dose": "50mcg"},
        {"brand": "Herceptin", "generic_salt": "Trastuzumab", "dose": "440mg"},
        {"brand": "DES Stent", "generic_salt": "Drug-Eluting Coronary Stent", "dose": None},
    ])
    med_ids_strict = [m["id"] for m in meds_strict]
    assert "atorvastatin_20mg" in med_ids_strict and "atorvastatin_10mg" not in med_ids_strict, med_ids_strict
    assert "levothyroxine_50mcg" in med_ids_strict and "levothyroxine_100mcg" not in med_ids_strict, med_ids_strict
    assert "trastuzumab_440mg_inj" in med_ids_strict, med_ids_strict
    assert "nppa_stent_des" in med_ids_strict, med_ids_strict

    audit1 = audit_medical_context(
        doc1,
        procedure_id=slots1["procedure_id"],
        normalized_procedure=slots1["procedure"],
        quoted_amount_inr=slots1["quote_inr"],
        medicines=slots1["medicines"],
    )
    assert audit1["matched_procedure"]["id"] == "cardiac_ptca"
    assert audit1["cost_verdict"] == "SIGNIFICANTLY_HIGH", audit1["cost_verdict"]
    assert len(audit1["matched_medicines"]) == 3, [m["display_salt"] for m in audit1["matched_medicines"]]
    assert len(audit1["doctor_questions"]) >= 3

    elig1 = evaluate_eligibility(slots1, audit1, doc1)
    scheme_ids = [s["id"] for s in elig1["eligible_schemes"]]
    assert "ayushman_vay_vandana" in scheme_ids, scheme_ids
    assert "ab_ark_karnataka" in scheme_ids, scheme_ids
    assert any("KIMS" in h["name"] for h in elig1["nearby_hospitals"]), elig1["nearby_hospitals"]
    print("[PASS] Scenario 1: Two-step lookup + 3-channel dose/NPPA/AMRIT guard + Hubli 72yo ₹2.8L Angioplasty + Vay Vandana + AB-ArK + KIMS")

    # Test 2: ₹18L Cancer Surgery in Ahmedabad -> Exceeds 5L cap + PMJAY-MA (10L) + RAN + GJ CMRF + Crowdfunding (with canonical 'age')
    doc2 = {
        "document_type": "quotation",
        "diagnosis_or_procedure": "Cancer Resection Surgery",
        "quoted_amount_inr": 1800000,
        "medicines": ["Glivec"],
        "hospital_or_city": "Ahmedabad",
        "state": "Gujarat",
        "district": "Ahmedabad",
    }
    slots2 = {
        "procedure_id": "onco_major_surgery",
        "procedure": "Cancer Resection Surgery",
        "quote_inr": 1800000,
        "age": 58,
        "state": "Gujarat",
        "district": "Ahmedabad",
    }
    audit2 = audit_medical_context(
        doc2,
        procedure_id=slots2["procedure_id"],
        normalized_procedure=slots2["procedure"],
        quoted_amount_inr=slots2["quote_inr"],
    )
    assert audit2["cost_verdict"] == "EXCEEDS_5L_CAP", audit2["cost_verdict"]
    elig2 = evaluate_eligibility(slots2, audit2, doc2)
    elig2_ids = [s["id"] for s in elig2["eligible_schemes"]]
    assert "pmjay_ma_gujarat" in elig2_ids and "ran_central" in elig2_ids and "cmrf_gujarat" in elig2_ids, elig2_ids
    assert any("GCRI" in h["name"] and h["facility_type"] == "Regional Cancer Centre" for h in elig2["nearby_hospitals"])
    assert not should_generate_crowdfunding_kit(wants_crowdfunding=False, audit_result=audit2, eligibility_result=elig2)
    assert should_generate_crowdfunding_kit(wants_crowdfunding=True, audit_result=audit2, eligibility_result=elig2)
    assert should_generate_crowdfunding_kit(wants_crowdfunding=True, audit_result=audit1, eligibility_result=elig1)
    assert not should_generate_crowdfunding_kit(wants_crowdfunding=False, audit_result=audit1, eligibility_result=elig1)
    cf2 = build_crowdfunding_fallback_draft(doc2, slots2, audit2)
    assert "1,800,000" in cf2["english_story"]
    assert "(58 years old)" in cf2["english_story"], f"Expected canonical age in story: {cf2['english_story']}"
    assert len(cf2["recommended_platforms"]) == 3
    assert len(cf2["verification_checklist"]) >= 4

    # Verify playbooks render with ZERO raw [brackets]
    from app.engine.playbooks import render_playbook
    pb = render_playbook(
        "charity_bed_refusal",
        hospital_name="Deenanath Mangeshkar Hospital",
        city_or_district="Pune",
        state_name="Maharashtra",
        procedure_name="Coronary Angioplasty",
        scheme_name="Maharashtra Section 41AA",
    )
    assert pb and "[" not in pb["grievance_template"] and "Deenanath Mangeshkar Hospital" in pb["grievance_template"]
    print("[PASS] Scenario 2: Ahmedabad ₹18L Oncology + PMJAY-MA + RAN + CMRF + GCRI (RCC) + Crowdfunding + Zero-bracket Playbook")

    # Test 3: Stateless card codec round-trip (uses centralized cost_summary & default doctor questions)
    token_v1 = encode_card_token({
        "lang_code": "kn-IN",
        "document": doc1,
        "audit": audit1,
        "eligibility": elig1,
        "crowdfunding_kit": None,
    })
    hydrated = decode_card_token(token_v1)
    assert hydrated is not None
    assert hydrated["audit"]["cost_summary"] == audit1["cost_summary"]
    assert hydrated["audit"]["matched_procedure"]["id"] == "cardiac_ptca"
    assert len(hydrated["eligibility"]["eligible_schemes"]) >= 2
    print("[PASS] Scenario 3: Stateless v1 card codec round-trip & centralized data helpers")

    # Test 4: SQLite session linking, structured medicine merge & deduplication
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        store = SessionStore(tmp.name)
        assert store.mark_message_processed("wamid.abc123") is True
        assert store.mark_message_processed("wamid.abc123") is False
        store.save_session("919876543210", lang_code="kn-IN", doc=doc1, update_doc=True, slots=slots1)
        loaded = store.get_session("919876543210")
        assert loaded["lang_code"] == "kn-IN"
        assert loaded["doc"]["quoted_amount_inr"] == 280000
        assert loaded["slots"]["age"] == 72
        assert loaded["slots"]["procedure_id"] == "cardiac_ptca"
        assert len(loaded["slots"]["medicines"]) == 3
        # Verify non-destructive merge never overwrites age or duplicates structured medicines
        store.save_session(
            "919876543210",
            slots={
                "age": None,
                "procedure": "Coronary Angioplasty",
                "medicines": [{"brand": "Atorva", "generic_salt": "Atorvastatin", "dose": "20mg"}],
            },
        )
        loaded2 = store.get_session("919876543210")
        assert loaded2["slots"]["age"] == 72 and loaded2["slots"]["procedure"] == "Coronary Angioplasty"
        assert len(loaded2["slots"]["medicines"]) == 3, loaded2["slots"]["medicines"]
        token = store.save_audit_card("919876543210", {"audit": audit1, "eligibility": elig1})
        assert store.get_audit_card(token)["audit"]["cost_verdict"] == "SIGNIFICANTLY_HIGH"
    print("[PASS] Scenario 4: SQLite session linking, dedup, structured medicine merge & audit card persistence")

    print("\nALL OFFLINE DETERMINISTIC TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
