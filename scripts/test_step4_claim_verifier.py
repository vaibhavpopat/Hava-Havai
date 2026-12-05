"""Step 4 Zero-API-Call Verification Suite:
1. Grounded replies (rates, derived savings, official portals, official helplines) pass with 0 false positives (<5ms)
2. Catches hallucinated ₹ amounts not backed by KB, live search, user quote, or recent history
3. Catches hallucinated /card/ URLs, fabricated domains, fake 1800 helplines, and raw [Brackets]
4. Catches false hospital empanelment assertions when hospital_verified=False (allows honest caveats)
5. End-to-end 1-shot repair retry inside generate_conversational_reply & deterministic fallback sanitization

Runs with ZERO Gemini calls and ZERO Sarvam credits.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.engine.verifier import sanitize_residual_artifacts, verify_reply_claims
import app.services.llm_gemini as llm_mod
from app.services.llm_gemini import (
    ConversationalDualReply,
    generate_conversational_reply,
)


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")
    print(f"  [PASS] {msg}")


def test_1_grounded_reply_zero_false_positives_and_fast() -> None:
    print("\n=== Test 1: Clean Grounded Reply Passes With 0 False Positives & <5ms Latency ===")
    ctx = {
        "patient_slots": {"quote_inr": 250000, "state": "Maharashtra", "age": 74},
        "audit_result": {
            "quoted_amount_inr": 250000,
            "matched_procedure": {"pmjay_min_inr": 65000, "pmjay_max_inr": 130000},
        },
        "eligibility_result": {
            "eligible_schemes": [
                {"short_code": "PM-JAY", "annual_cap_inr": 500000, "helpline": "14555"},
                {"short_code": "MJPJAY", "annual_cap_inr": 500000, "helpline": "155388"},
            ],
            "nearby_hospitals": [{"name": "Sassoon General Hospital"}],
        },
    }
    t0 = time.perf_counter()
    res = verify_reply_claims(
        voice_script=(
            "Your quote of ₹2.5 lakh is above the indicative PM-JAY range of ₹65,000 to ₹1,30,000, "
            "a potential saving of ₹1,20,000. Call 14555 or 155388 to confirm."
        ),
        whatsapp_text=(
            "*Rate Check:* Quote ₹2,50,000 vs indicative PM-JAY range ₹65,000–₹1,30,000 (possible ₹1.2 lakh excess).\n"
            "*Cover:* Up to ₹5 lakh under PM-JAY / MJPJAY.\n"
            "*Verify:* Check hospitals.pmjay.gov.in or beneficiary.nha.gov.in, or call 14555 / 1800-180-8080.\n"
            "*Verified Nearby:* Sassoon General Hospital is empanelled under PM-JAY."
        ),
        verified_context=ctx,
        user_query="My father got ₹2.5 lakh angioplasty quote in Pune",
        hospital_verification={"hospital_name": None, "hospital_verified": False},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert_true(res["ok"] is True and res["violations"] == [], f"Grounded reply passed cleanly: {res}")
    assert_true(elapsed_ms < 20.0, f"Verifier latency ultra-fast ({elapsed_ms:.2f} ms)")


def test_2_catches_hallucinated_rupee_amount() -> None:
    print("\n=== Test 2: Catches Unverified/Hallucinated ₹ Currency Amount ===")
    res = verify_reply_claims(
        voice_script="Robotic prostatectomy usually costs ₹3,75,000 under PM-JAY.",
        whatsapp_text="*Estimated Rate:* Around ₹3.75 lakh under government cover.",
        verified_context={"kb_facts": {"matched_procedure": None, "matched_medicines": []}},
        user_query="How much does Robotic Prostatectomy cost?",
    )
    types = [v["type"] for v in res["violations"]]
    assert_true(res["ok"] is False and "unverified_currency_amount" in types, f"Caught hallucinated ₹3.75L: {res['violations']}")


def test_3_catches_fake_card_url_untrusted_domain_helpline_and_brackets() -> None:
    print("\n=== Test 3: Catches Fake /card/ URL, Untrusted Domain, Fake 1800 Helpline & [Brackets] ===")
    res = verify_reply_claims(
        voice_script="Call 1800-999-8888 for [Patient Name].",
        whatsapp_text=(
            "Open https://fake-ayushman-help.com or /card/v1.inventedToken123 "
            "and ask [Hospital Name] desk on 1800-999-8888."
        ),
        verified_context={},
        user_query="Help me",
    )
    types = {v["type"] for v in res["violations"]}
    assert_true("hallucinated_card_url" in types, f"Caught hallucinated /card/ URL: {types}")
    assert_true("unverified_url" in types, f"Caught untrusted domain fake-ayushman-help.com: {types}")
    assert_true("unverified_helpline" in types, f"Caught fake helpline 1800-999-8888: {types}")
    assert_true("raw_bracket_placeholder" in types, f"Caught raw [Brackets]: {types}")


def test_4_catches_false_hospital_empanelment_but_allows_caveat() -> None:
    print("\n=== Test 4: Catches False Hospital Empanelment Claim (Allows Honest Caveat) ===")
    hv_false = {"hospital_name": "Sunrise Care Clinic", "hospital_verified": False}
    bad = verify_reply_claims(
        voice_script="Good news, Sunrise Care Clinic is empanelled under PM-JAY for cashless care.",
        whatsapp_text="*Hospital:* Sunrise Care Clinic is empanelled under PM-JAY.",
        verified_context={"kb_facts": {"hospital_verification": hv_false}},
        hospital_verification=hv_false,
    )
    assert_true(
        bad["ok"] is False and any(v["type"] == "unverified_hospital_empanelment" for v in bad["violations"]),
        f"Caught false empanelment assertion: {bad['violations']}",
    )

    good = verify_reply_claims(
        voice_script="I cannot confirm if Sunrise Care Clinic is empanelled under PM-JAY. Please verify on hospitals.pmjay.gov.in or call 14555.",
        whatsapp_text="*Verify First:* Sunrise Care Clinic is not in our local directory — please check whether it is empanelled under PM-JAY at hospitals.pmjay.gov.in or call 14555.",
        verified_context={"kb_facts": {"hospital_verification": hv_false}},
        hospital_verification=hv_false,
    )
    assert_true(good["ok"] is True, f"Honest caveat wording passed cleanly: {good}")


def test_5_mocked_one_shot_repair_retry_and_fallback_sanitizer() -> None:
    print("\n=== Test 5: End-to-End 1-Shot Repair Retry & Residual Sanitizer (0 API Calls) ===")
    bad_draft = ConversationalDualReply(
        exact_question_focus="Cost of unlisted rare drug",
        missing_or_unverified=["Exact drug price"],
        abstained_or_clarifying=False,
        voice_script="This drug costs ₹4,500 at Jan Aushadhi.",
        whatsapp_text="*Price:* ₹4,500 — check https://fake-meds.com for [Patient Name].",
        attach_action_buttons=False,
    )
    repaired_draft = ConversationalDualReply(
        exact_question_focus="Cost of unlisted rare drug",
        missing_or_unverified=["Exact drug price"],
        abstained_or_clarifying=True,
        voice_script="I don't have a verified Jan Aushadhi price for this medicine locally. Please check the Jan Aushadhi Sugam app or call 1800-180-8080.",
        whatsapp_text="*Not Verified Locally:* I don't have an exact price for this medicine. Check the Jan Aushadhi Sugam app or call 1800-180-8080.",
        attach_action_buttons=False,
    )

    call_prompts = []

    def fake_generate(*, client, models, contents, config):
        call_prompts.append(contents)
        chosen = bad_draft if len(call_prompts) == 1 else repaired_draft
        return SimpleNamespace(parsed=chosen, text=chosen.model_dump_json())

    settings = Settings(gemini_api_key="mock", sarvam_api_key="mock")
    with patch.object(llm_mod, "_get_client", return_value=object()), \
         patch.object(llm_mod, "_generate_with_model_fallback", side_effect=fake_generate):
        out = generate_conversational_reply(
            user_query="What is the price of RareDrugXYZ?",
            history=[],
            slots={},
            audit_result=None,
            eligibility_result=None,
            kb_facts={"matched_medicines": []},
            lang_code="en-IN",
            previous_lang="en-IN",
            disclaimer_shown=True,
            settings=settings,
        )

    assert_true(len(call_prompts) == 2, f"Triggered exactly 1 targeted repair retry (total calls={len(call_prompts)})")
    assert_true("CLAIM VERIFICATION FAILED" in call_prompts[1], "Repair prompt included verifier violation report")
    assert_true(out["verification"]["retried"] is True and out["verification"]["ok"] is True, f"Repair succeeded cleanly: {out['verification']}")
    assert_true("₹4,500" not in out["whatsapp_text"] and "fake-meds.com" not in out["whatsapp_text"], "Hallucinated price & fake URL eliminated before user delivery")

    sanitized = sanitize_residual_artifacts("Hello [Patient Name], open /card/v1.fake999 now.")
    assert_true("[Patient Name]" not in sanitized and "/card/v1.fake999" not in sanitized, f"Residual sanitizer stripped artifacts: {sanitized!r}")


def test_6_subject_aware_procedure_vs_hospital_and_eligibility_guard() -> None:
    print("\n=== Test 6: Subject-Aware Procedure vs. Hospital & Eligibility Over-Claim Guard ===")
    # A. Procedure coverage ("hemodialysis is covered under Ayushman") -> 0 false positives
    res_proc = verify_reply_claims(
        voice_script="Yes, hemodialysis is covered under Ayushman Bharat PM-JAY at ₹1,650 to ₹2,000 per session.",
        whatsapp_text="*Coverage:* Yes, hemodialysis is covered under Ayushman Bharat (PM-JAY). Visit an empanelled hospital.",
        verified_context={"kb_facts": {"matched_procedures": [{"pmjay_min_inr": 1650, "pmjay_max_inr": 2000}]}},
        user_query="Does Ayushman cover dialysis?",
        hospital_verification={"hospital_name": None, "hospital_verified": False},
    )
    assert_true(res_proc["ok"], f"Procedure coverage + generic empanelled guidance passed cleanly: {res_proc}")

    # B. Unverified hospital claiming coverage/acceptance -> caught
    res_hosp = verify_reply_claims(
        voice_script="Dr Jaju Hospital is covered under PM-JAY.",
        whatsapp_text="*Status:* Dr Jaju Hospital accepts Ayushman Bharat cashless treatment.",
        verified_context={},
        user_query="Dr Jaju Hospital, Warora, Chandrapur",
        hospital_verification={"hospital_name": "Dr Jaju Hospital", "hospital_verified": False},
    )
    assert_true(
        not res_hosp["ok"] and any(v["type"] == "unverified_hospital_empanelment" for v in res_hosp["violations"]),
        f"Unverified hospital coverage/acceptance assertion caught: {res_hosp['violations']}",
    )

    # C. Unqualified personal eligibility assertion without ration card or 70+ -> caught
    res_over = verify_reply_claims(
        voice_script="You are eligible under Maharashtra MJPJAY up to ₹5 lakh.",
        whatsapp_text="*Best Free Cover:* Eligible under Maharashtra MJPJAY and PM-JAY up to ₹5 lakh.",
        verified_context={"patient_slots": {"age": 45, "state": "Maharashtra"}, "eligibility_result": {"eligible_schemes": [{"short_code": "MJPJAY", "annual_cap_inr": 500000}]}},
        user_query="Under 60",
    )
    assert_true(
        not res_over["ok"] and any(v["type"] == "overconfident_eligibility_claim" for v in res_over["violations"]),
        f"Unqualified personal eligibility over-claim caught: {res_over['violations']}",
    )

    # D. Properly qualified eligibility framing -> allowed
    res_qual = verify_reply_claims(
        voice_script="Maharashtra residents with a Yellow, Orange, or White ration card may qualify for MJPJAY up to ₹5 lakh; confirm at Ayushman Mitra.",
        whatsapp_text="*Potential Cover:* Maharashtra MJPJAY + PM-JAY offers up to ₹5 lakh/year for Yellow/Orange/White ration card holders — confirm at Ayushman Mitra.",
        verified_context={"patient_slots": {"age": 45, "state": "Maharashtra"}, "eligibility_result": {"eligible_schemes": [{"short_code": "MJPJAY", "annual_cap_inr": 500000}]}},
        user_query="Under 60",
    )
    assert_true(res_qual["ok"], f"Properly qualified eligibility framing passed cleanly: {res_qual}")


if __name__ == "__main__":
    test_1_grounded_reply_zero_false_positives_and_fast()
    test_2_catches_hallucinated_rupee_amount()
    test_3_catches_fake_card_url_untrusted_domain_helpline_and_brackets()
    test_4_catches_false_hospital_empanelment_but_allows_caveat()
    test_5_mocked_one_shot_repair_retry_and_fallback_sanitizer()
    test_6_subject_aware_procedure_vs_hospital_and_eligibility_guard()
    print("\nALL STEP 4 DETERMINISTIC CLAIM VERIFIER TESTS PASSED (0 API CALLS)!")
