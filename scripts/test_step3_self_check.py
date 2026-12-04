"""Step 3 Zero-API-Call Verification Suite:
1. Structured Self-Check field ordering in DualReply & ConversationalDualReply JSON schemas
   (reasoning/verification fields strictly precede voice_script & whatsapp_text so the model
    verifies focus and unverified gaps BEFORE writing user-facing text, at 0 extra latency)
2. Backwards compatibility when fallback JSON omits optional self-check fields
3. _finalize_dual_reply exposes clean `self_check` metadata without leaking into user text
4. generate_conversational_reply auto-suppresses action buttons whenever abstained_or_clarifying=True
5. SYSTEM_GUARDRAIL contains relevance lock, honest abstention, and zero 'exactly two keys' conflict

Runs with ZERO Gemini calls and ZERO Sarvam credits.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.engine.guardrails import SYSTEM_GUARDRAIL
import app.services.llm_gemini as llm_mod
from app.services.llm_gemini import (
    ConversationalDualReply,
    DualReply,
    _finalize_dual_reply,
    generate_conversational_reply,
)


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")
    print(f"  [PASS] {msg}")


def test_1_schema_field_ordering() -> None:
    print("\n=== Test 1: Self-Check Fields Strictly Precede User Output Fields ===")
    dual_keys = list(DualReply.model_fields.keys())
    conv_keys = list(ConversationalDualReply.model_fields.keys())

    assert_true(
        dual_keys.index("exact_question_focus") < dual_keys.index("voice_script")
        and dual_keys.index("missing_or_unverified") < dual_keys.index("voice_script"),
        f"DualReply generates self-check BEFORE voice_script: {dual_keys}",
    )
    assert_true(
        conv_keys.index("exact_question_focus") < conv_keys.index("voice_script")
        and conv_keys.index("missing_or_unverified") < conv_keys.index("voice_script")
        and conv_keys.index("abstained_or_clarifying") < conv_keys.index("voice_script"),
        f"ConversationalDualReply generates self-check BEFORE voice_script: {conv_keys}",
    )

    # Backwards compatibility: minimal legacy JSON with only voice_script & whatsapp_text still validates
    legacy_dual = DualReply.model_validate({"voice_script": "Hello.", "whatsapp_text": "*Hello*"})
    assert_true(legacy_dual.exact_question_focus == "" and legacy_dual.missing_or_unverified == [], "DualReply stays 100% backwards-compatible")

    legacy_conv = ConversationalDualReply.model_validate({"voice_script": "Hello.", "whatsapp_text": "Hello"})
    assert_true(legacy_conv.abstained_or_clarifying is False and legacy_conv.attach_action_buttons is False, "ConversationalDualReply stays 100% backwards-compatible")


def test_2_finalize_dual_reply_and_no_leak() -> None:
    print("\n=== Test 2: _finalize_dual_reply Exposes self_check Without Leaking Internal Text ===")
    parsed = DualReply(
        exact_question_focus="PM-JAY dialysis package range",
        missing_or_unverified=["Exact hospital empanelment status"],
        voice_script="Under PM-JAY, indicative dialysis rates are verified in official packages.",
        whatsapp_text="*PM-JAY Dialysis:* Indicative verified package range applies.",
    )
    resp = SimpleNamespace(parsed=parsed, text=parsed.model_dump_json())
    out = _finalize_dual_reply(resp)
    assert_true(out["self_check"]["exact_question_focus"] == "PM-JAY dialysis package range", f"Captured exact_question_focus: {out['self_check']}")
    assert_true(out["self_check"]["missing_or_unverified"] == ["Exact hospital empanelment status"], "Captured missing_or_unverified list")
    assert_true("exact_question_focus" not in out["whatsapp_text"] and "missing_or_unverified" not in out["voice_script"], "Internal fields never leak to user text")


def test_3_conversational_abstention_suppresses_buttons() -> None:
    print("\n=== Test 3: abstained_or_clarifying=True Auto-Suppresses Action Buttons (0 API Calls) ===")
    mock_parsed = ConversationalDualReply(
        exact_question_focus="Check unnamed hospital empanelment",
        missing_or_unverified=["Hospital name and city"],
        abstained_or_clarifying=True,
        voice_script="Please share the hospital name and city so I can check our verified directory.",
        whatsapp_text="Could you share the *hospital name and city* so I can check accurately?",
        attach_action_buttons=True,  # Even if LLM sets True, abstention guard MUST override to False!
    )
    fake_resp = SimpleNamespace(parsed=mock_parsed, text=mock_parsed.model_dump_json())
    settings = Settings(gemini_api_key="mock", sarvam_api_key="mock")

    with patch.object(llm_mod, "_get_client", return_value=object()), \
         patch.object(llm_mod, "_generate_with_model_fallback", return_value=fake_resp):
        out = generate_conversational_reply(
            user_query="Is my hospital covered?",
            history=[],
            slots={},
            audit_result=None,
            eligibility_result=None,
            kb_facts={},
            lang_code="en-IN",
            previous_lang="en-IN",
            disclaimer_shown=True,
            settings=settings,
        )

    assert_true(out["attach_action_buttons"] is False, "attach_action_buttons overridden to False when abstained_or_clarifying=True")
    assert_true(out["self_check"]["abstained_or_clarifying"] is True, "self_check reports abstained_or_clarifying=True")
    assert_true(out["self_check"]["missing_or_unverified"] == ["Hospital name and city"], "self_check preserves missing_or_unverified")


def test_4_system_guardrail_consistency() -> None:
    print("\n=== Test 4: SYSTEM_GUARDRAIL Relevance Lock & Schema Alignment ===")
    assert_true("exactly two keys" not in SYSTEM_GUARDRAIL.lower(), "Removed conflicting 'exactly two keys' instruction")
    assert_true("RELEVANCE LOCK" in SYSTEM_GUARDRAIL, "Includes explicit RELEVANCE LOCK rule")
    assert_true("exact_question_focus" in SYSTEM_GUARDRAIL and "missing_or_unverified" in SYSTEM_GUARDRAIL, "References structured self-check fields")
    assert_true("HONEST ABSTENTION" in SYSTEM_GUARDRAIL, "Includes explicit HONEST ABSTENTION guidance")


if __name__ == "__main__":
    test_1_schema_field_ordering()
    test_2_finalize_dual_reply_and_no_leak()
    test_3_conversational_abstention_suppresses_buttons()
    test_4_system_guardrail_consistency()
    print("\nALL STEP 3 STRUCTURED SELF-CHECK & RELEVANCE LOCK TESTS PASSED (0 API CALLS)!")
