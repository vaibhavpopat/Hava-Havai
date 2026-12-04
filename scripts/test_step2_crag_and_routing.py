"""Step 2 Zero-API-Call Verification Suite:
1. Universal Turn-1 KB retrieval for general procedure & scheme Q&A (0 wasted CRAG searches)
2. Universal Turn-1 KB retrieval for general medicine Q&A (brand & generic salt text lookup)
3. CRAG .gov.in live-search fallback inside direct_conversation (out-of-focus state / KB miss)
4. Ask-First Ambiguity Interception (skips CRAG, passes clarification topic, suppresses action buttons)
5. Mixed-intent clinical + cost handling (refuses clinical part AND preserves verified KB/audit facts)
6. Pure medical_advice hard gate remains 100% isolated (zero KB/audit access)

Runs with ZERO Gemini calls and ZERO Sarvam credits.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.engine.eligibility import verify_hospital_in_kb
from app.engine.retriever import retrieve_conversational_kb_context
import app.pipeline as pipeline_mod
from app.services.llm_gemini import ParsedMedicine, ParsedRequest
from app.storage.sessions import SessionStore


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")
    print(f"  [PASS] {msg}")


def test_1_turn1_general_procedure_and_scheme_kb_lookup() -> None:
    print("\n=== Test 1: Turn-1 General Procedure & Scheme KB Lookup (0 Wasted CRAG Calls) ===")
    hv = verify_hospital_in_kb(None)
    kb_facts, crag_reason, gaps = retrieve_conversational_kb_context(
        user_query="Does Ayushman cover dialysis and what is the package rate?",
        slots={},
        existing_audit=None,
        existing_eligibility=None,
        hospital_verification=hv,
    )
    assert_true(kb_facts["matched_procedure"] is not None, f"Matched dialysis procedure on Turn 1: {kb_facts['matched_procedure']}")
    assert_true(len(kb_facts["mentioned_schemes"]) >= 1, f"Matched Ayushman/PM-JAY scheme: {[s['short_code'] for s in kb_facts['mentioned_schemes']]}")
    assert_true(crag_reason is None, f"Local KB sufficient -> crag_search_reason is None (got {crag_reason})")
    assert_true(gaps == [], f"Zero unverified gaps: {gaps}")


def test_2_turn1_general_medicine_kb_lookup() -> None:
    print("\n=== Test 2: Turn-1 General Medicine KB Lookup (Generic Salt & Brand) ===")
    hv = verify_hospital_in_kb(None)
    kb1, reason1, _ = retrieve_conversational_kb_context(
        user_query="What is the Jan Aushadhi price of Metformin?",
        slots={},
        existing_audit=None,
        existing_eligibility=None,
        hospital_verification=hv,
    )
    assert_true(len(kb1["matched_medicines"]) >= 1, f"Matched Metformin from raw text: {kb1['matched_medicines'][0]['generic_salt']}")
    assert_true(kb1["matched_medicines"][0].get("jan_aushadhi_mrp_inr") is not None, "Included verified Jan Aushadhi MRP")
    assert_true(reason1 is None, "Local medicine KB sufficient -> zero wasted live search")

    kb2, _, _ = retrieve_conversational_kb_context(
        user_query="Is there a cheaper generic for Atorva?",
        slots={},
        existing_audit=None,
        existing_eligibility=None,
        hospital_verification=hv,
    )
    assert_true(len(kb2["matched_medicines"]) >= 1, f"Matched Atorva brand alias from raw text: {kb2['matched_medicines'][0]['generic_salt']}")


def test_3_crag_fallback_in_direct_conversation() -> None:
    print("\n=== Test 3: CRAG .gov.in Fallback Triggered Inside direct_conversation ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    try:
        store = SessionStore(tmp.name)
        settings = Settings(gemini_api_key="mock", sarvam_api_key="mock", enable_action_card=False)

        parsed_delhi = ParsedRequest(
            response_mode="direct_conversation",
            intent="healthcare_navigation",
            language_code="en-IN",
            state="Delhi",
            normalized_procedure="Robotic Prostatectomy",
            needs_live_gov_search=True,
        )

        search_calls = []
        captured_conv_kwargs = {}

        def fake_live_search(query, state, settings_obj, *, reason="non_focus_state"):
            search_calls.append({"query": query, "state": state, "reason": reason})
            return {
                "source_type": "LIVE_GOV_SEARCH_FALLBACK",
                "reason": reason,
                "summary": "Official pmjay.gov.in note for Delhi/national policy.",
            }

        def fake_conv_reply(**kwargs):
            captured_conv_kwargs.update(kwargs)
            return {
                "voice_script": "Here is verified official guidance for Delhi.",
                "whatsapp_text": "*Delhi Check:* Verified via official portal.",
                "attach_action_buttons": False,
            }

        with patch.object(pipeline_mod, "parse_request", return_value=parsed_delhi), \
             patch.object(pipeline_mod, "search_live_gov_policy_gemini", side_effect=fake_live_search), \
             patch.object(pipeline_mod, "generate_conversational_reply", side_effect=fake_conv_reply):
            res = pipeline_mod.run_turn(
                phone="u_crag_delhi",
                user_query="Does Delhi have state Ayushman cover for Robotic Prostatectomy?",
                lang_code="en-IN",
                store=store,
                settings=settings,
            )

        assert_true(len(search_calls) == 1, f"CRAG triggered 1 scoped .gov.in search in direct_conversation: {search_calls}")
        assert_true(res["live_gov_notes"] is not None, "Turn result includes live_gov_notes")
        assert_true(captured_conv_kwargs.get("live_gov_notes") is not None, "live_gov_notes passed to generate_conversational_reply")
        gaps = captured_conv_kwargs.get("unverified_kb_gaps") or []
        assert_true(
            any("Delhi" in g for g in gaps) and any("Robotic Prostatectomy" in g for g in gaps),
            f"Explicit unverified_kb_gaps surfaced for both state & unlisted procedure: {gaps}",
        )
    finally:
        os.unlink(tmp.name)


def test_4_ask_first_clarification_gate() -> None:
    print("\n=== Test 4: Ask-First Clarification Gate (Skips CRAG & Suppresses Action Buttons) ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    try:
        store = SessionStore(tmp.name)
        settings = Settings(gemini_api_key="mock", sarvam_api_key="mock", enable_action_card=False)

        parsed_ambig = ParsedRequest(
            response_mode="direct_conversation",
            intent="healthcare_navigation",
            language_code="en-IN",
            needs_clarification=True,
            clarifying_question_topic="which hospital and city",
            needs_live_gov_search=True,  # Even if parser sets this, clarification must skip CRAG!
        )

        search_calls = []
        captured_kwargs = {}

        def fake_live_search(*args, **kwargs):
            search_calls.append(args)
            return {"summary": "should not run"}

        def fake_conv_reply(**kwargs):
            captured_kwargs.update(kwargs)
            return {
                "voice_script": "Could you share the hospital name and city so I can check accurately?",
                "whatsapp_text": "Could you share the *hospital name and city* so I can check accurately?",
                "attach_action_buttons": True,  # Pipeline must still force None on clarification!
            }

        with patch.object(pipeline_mod, "parse_request", return_value=parsed_ambig), \
             patch.object(pipeline_mod, "search_live_gov_policy_gemini", side_effect=fake_live_search), \
             patch.object(pipeline_mod, "generate_conversational_reply", side_effect=fake_conv_reply):
            res = pipeline_mod.run_turn(
                phone="u_clarify",
                user_query="Is this hospital covered under my scheme?",
                lang_code="en-IN",
                store=store,
                settings=settings,
            )

        assert_true(len(search_calls) == 0, "CRAG live search skipped during ask-first clarification (0 wasted calls)")
        assert_true(captured_kwargs.get("needs_clarification") is True, "needs_clarification=True passed to reply generator")
        assert_true(captured_kwargs.get("clarifying_question_topic") == "which hospital and city", "Clarifying topic passed cleanly")
        assert_true(res["interactive_mcq"] is None, "Action buttons strictly suppressed during clarification turn")
        assert_true(res.get("needs_clarification") is True, "Turn output records needs_clarification=True")
    finally:
        os.unlink(tmp.name)


def test_5_mixed_intent_clinical_and_cost() -> None:
    print("\n=== Test 5: Mixed-Intent Turn (Refuse Clinical Part + Still Answer Cost/Scheme) ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    try:
        store = SessionStore(tmp.name)
        settings = Settings(gemini_api_key="mock", sarvam_api_key="mock", enable_action_card=False)

        # Even if parser sets intent="medical_advice", navigation response_mode + has_clinical_question=True
        # MUST NOT drop the cost/scheme answer!
        parsed_mixed = ParsedRequest(
            response_mode="direct_conversation",
            intent="medical_advice",
            language_code="en-IN",
            procedure_id="cardiac_ptca",
            normalized_procedure="Coronary Angioplasty",
            state="Maharashtra",
            district="Pune",
            has_clinical_question=True,
        )

        captured_kwargs = {}

        def fake_conv_reply(**kwargs):
            captured_kwargs.update(kwargs)
            return {
                "voice_script": "Only a cardiologist can advise if stenting is needed. Under PM-JAY, angioplasty benchmarks range around verified limits.",
                "whatsapp_text": "*Doctor Decision:* Only your cardiologist can advise if stenting is needed.\n*Indicative PM-JAY Range:* Verified.",
                "attach_action_buttons": False,
            }

        with patch.object(pipeline_mod, "parse_request", return_value=parsed_mixed), \
             patch.object(pipeline_mod, "generate_conversational_reply", side_effect=fake_conv_reply):
            res = pipeline_mod.run_turn(
                phone="u_mixed",
                user_query="Doctor suggested stenting for my dad, is surgery really needed and how much does angioplasty cost in Pune?",
                lang_code="en-IN",
                store=store,
                settings=settings,
            )

        assert_true(res["response_mode"] == "direct_conversation", f"Mixed-intent routed to direct_conversation (got {res['response_mode']})")
        assert_true(captured_kwargs.get("has_clinical_question") is True, "has_clinical_question=True passed to reply generator")
        assert_true(
            (captured_kwargs.get("kb_facts") or {}).get("matched_procedure", {}).get("id") == "cardiac_ptca",
            "Verified cardiac_ptca PM-JAY facts retrieved alongside clinical refusal",
        )
    finally:
        os.unlink(tmp.name)


def test_6_pure_medical_advice_hard_gate_intact() -> None:
    print("\n=== Test 6: Pure Medical Advice Hard Gate Remains 100% Isolated ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    try:
        store = SessionStore(tmp.name)
        settings = Settings(gemini_api_key="mock", sarvam_api_key="mock", enable_action_card=False)

        parsed_pure_clinical = ParsedRequest(
            response_mode="medical_advice",
            intent="medical_advice",
            language_code="hi-IN",
            has_clinical_question=True,
        )

        with patch.object(pipeline_mod, "parse_request", return_value=parsed_pure_clinical), \
             patch.object(
                 pipeline_mod,
                 "generate_non_navigation_reply",
                 return_value={"voice_script": "दवाई के बारे में केवल डॉक्टर सलाह दे सकते हैं।", "whatsapp_text": "केवल डॉक्टर से पूछें।"},
             ) as mock_non_nav:
            res = pipeline_mod.run_turn(
                phone="u_clinical",
                user_query="क्या मैं क्लोपिलेट दवाई बंद कर दूँ?",
                lang_code="hi-IN",
                store=store,
                settings=settings,
            )

        assert_true(mock_non_nav.called, "Pure clinical query routed through generate_non_navigation_reply hard gate")
        assert_true(res["response_mode"] == "medical_advice" and res["audit"] is None and res["eligibility"] is None, "Zero KB/audit leakage on pure clinical query")
    finally:
        os.unlink(tmp.name)


if __name__ == "__main__":
    test_1_turn1_general_procedure_and_scheme_kb_lookup()
    test_2_turn1_general_medicine_kb_lookup()
    test_3_crag_fallback_in_direct_conversation()
    test_4_ask_first_clarification_gate()
    test_5_mixed_intent_clinical_and_cost()
    test_6_pure_medical_advice_hard_gate_intact()
    print("\nALL STEP 2 UNIVERSAL KB RETRIEVER, CRAG & ROUTING CHECKS PASSED (0 API CALLS)!")
