"""Offline unit test for deterministic audit, eligibility, guardrails, SQLite sessions, and HTML card rendering."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.engine.audit import audit_medical_context
from app.engine.crowdfunding import (
    build_crowdfunding_fallback_draft,
    should_generate_crowdfunding_kit,
)
from app.engine.eligibility import evaluate_eligibility, extract_slots_heuristically
from app.engine.guardrails import detect_medical_advice_request
from app.storage.sessions import SessionStore


def run_tests() -> None:
    print("=== Havai Offline Deterministic Engine Tests ===")

    # Test 1: 72-year-old father in Hubli with ₹2.8L Angioplasty quote
    doc1 = {
        "document_type": "quotation",
        "diagnosis_or_procedure": "Coronary Angioplasty (PTCA) with DES Stent",
        "procedures": ["PTCA"],
        "quoted_amount_inr": 280000,
        "medicines": ["Atorva 20", "Clopilet 75", "Pan 40"],
        "hospital_or_city": "Private Heart Care, Hubli",
    }
    query1 = "My father is 72 years old in Hubli. Doctor quoted 2.8 lakh, is this rate normal?"
    slots1 = extract_slots_heuristically(query1)
    assert slots1["patient_age"] == 72, f"Expected age 72, got {slots1}"
    assert slots1["state"] == "Karnataka", f"Expected Karnataka, got {slots1}"
    assert slots1["district"] == "Hubli-Dharwad", f"Expected Hubli-Dharwad, got {slots1}"

    audit1 = audit_medical_context(doc1, query1)
    assert audit1["matched_procedure"]["id"] == "cardiac_ptca"
    assert audit1["cost_verdict"] == "SIGNIFICANTLY_HIGH", audit1["cost_verdict"]
    assert len(audit1["matched_medicines"]) >= 3, audit1["matched_medicines"]
    assert len(audit1["doctor_questions"]) >= 3

    elig1 = evaluate_eligibility(slots1, audit1, doc1)
    scheme_ids = [s["id"] for s in elig1["eligible_schemes"]]
    assert "ayushman_vay_vandana" in scheme_ids, scheme_ids
    assert "ab_ark_karnataka" in scheme_ids, scheme_ids
    assert any("KIMS" in h["name"] for h in elig1["nearby_hospitals"]), elig1["nearby_hospitals"]
    print("[PASS] Scenario 1: Hubli 72yo ₹2.8L Angioplasty → PM-JAY audit + Vay Vandana 70+ + AB-ArK + KIMS Hubli + 3 Jan Aushadhi drugs")

    # Test 2: ₹18L Cancer Surgery in Ahmedabad → Exceeds 5L cap + PMJAY-MA (10L) + RAN + Crowdfunding
    doc2 = {
        "document_type": "quotation",
        "diagnosis_or_procedure": "Cancer Resection Surgery",
        "quoted_amount_inr": 1800000,
        "medicines": ["Glivec"],
        "hospital_or_city": "Ahmedabad",
    }
    query2 = "We are in Ahmedabad, estimate is 18 lakh, we cannot afford this."
    slots2 = extract_slots_heuristically(query2)
    audit2 = audit_medical_context(doc2, query2)
    assert audit2["cost_verdict"] == "EXCEEDS_5L_CAP", audit2["cost_verdict"]
    elig2 = evaluate_eligibility(slots2, audit2, doc2)
    assert any(s["id"] == "pmjay_ma_gujarat" for s in elig2["eligible_schemes"])
    assert any("GCRI" in h["name"] for h in elig2["nearby_hospitals"])
    assert should_generate_crowdfunding_kit(query2, audit2, elig2)
    cf2 = build_crowdfunding_fallback_draft(doc2, slots2, audit2)
    assert "1,800,000" in cf2["english_story"]
    print("[PASS] Scenario 2: Ahmedabad ₹18L Oncology → Exceeds ₹5L cap + PMJAY-MA + GCRI + Crowdfunding kit")

    # Test 3: Strict Medical Advice Guardrail Detector
    assert detect_medical_advice_request("Should I stop taking my blood pressure tablets?")
    assert detect_medical_advice_request("Doctor bola surgery karo, is this surgery necessary?")
    assert not detect_medical_advice_request("Is ₹2.5 lakh normal for angioplasty?")
    print("[PASS] Scenario 3: Medical advice guardrail trigger detection")

    # Test 4: SQLite session linking & deduplication
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        store = SessionStore(tmp.name)
        assert store.mark_message_processed("wamid.abc123") is True
        assert store.mark_message_processed("wamid.abc123") is False
        store.save_session("919876543210", lang_code="kn-IN", doc=doc1, update_doc=True, slots=slots1)
        loaded = store.get_session("919876543210")
        assert loaded["lang_code"] == "kn-IN"
        assert loaded["doc"]["quoted_amount_inr"] == 280000
        assert loaded["slots"]["patient_age"] == 72
        token = store.save_audit_card("919876543210", {"audit": audit1, "eligibility": elig1})
        assert store.get_audit_card(token)["audit"]["cost_verdict"] == "SIGNIFICANTLY_HIGH"
    print("[PASS] Scenario 4: SQLite session linking, dedup, and audit card persistence")

    print("\nALL OFFLINE DETERMINISTIC TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
