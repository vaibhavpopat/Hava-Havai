"""Step 1 Zero-API-Call Verification Suite:
1. SQLite case_notes persistence, deduplication, 8-note cap & legacy schema auto-migration
2. Automatic stale-session TTL expiry (preserves active language, wipes stale case slots)
3. Mid-chat `is_new_case=True` topic-switch reset inside run_turn() (0 old-patient slot bleed)
4. Gemini 429/404 in-process model cooldown (avoids hammering exhausted primary models)

Runs with ZERO Gemini calls and ZERO Sarvam credits.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings
import app.pipeline as pipeline_mod
from app.services.llm_gemini import (
    ParsedRequest,
    _generate_with_model_fallback,
    reset_model_cooldowns,
)
from app.storage.sessions import SessionStore


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")
    print(f"  [PASS] {msg}")


def test_1_case_notes_and_legacy_migration() -> None:
    print("\n=== Test 1: SQLite case_notes & Legacy Schema Migration ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    try:
        # Simulate an older DB created before case_notes_json existed
        conn = sqlite3.connect(tmp.name)
        conn.execute(
            """
            CREATE TABLE sessions (
                phone TEXT PRIMARY KEY,
                stage TEXT NOT NULL DEFAULT 'INTAKE',
                lang_code TEXT NOT NULL DEFAULT 'hi-IN',
                doc_json TEXT,
                slots_json TEXT NOT NULL DEFAULT '{}',
                asked_slots_json TEXT NOT NULL DEFAULT '[]',
                pending_slot TEXT,
                pending_action TEXT,
                completed_actions_json TEXT NOT NULL DEFAULT '[]',
                covered_topics_json TEXT NOT NULL DEFAULT '[]',
                audit_result_json TEXT,
                eligibility_result_json TEXT,
                history_json TEXT NOT NULL DEFAULT '[]',
                last_card_token TEXT,
                disclaimer_shown INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.commit()
        conn.close()

        store = SessionStore(tmp.name)
        s0 = store.get_session("u_notes")
        assert_true(s0["case_notes"] == [], "Legacy DB auto-migrated with empty case_notes")

        notes = [f"Note {i}" for i in range(1, 11)] + ["note 10", "  "]
        saved = store.save_session("u_notes", case_notes=notes)
        assert_true(len(saved["case_notes"]) == 8, f"case_notes deduped & capped at 8: {saved['case_notes']}")
        assert_true(saved["case_notes"][0] == "Note 3" and saved["case_notes"][-1] == "Note 10", "Keeps most recent 8 unique notes")
    finally:
        os.unlink(tmp.name)


def test_2_session_ttl_expiry() -> None:
    print("\n=== Test 2: Stale-Session TTL Expiry Preserves Language ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    try:
        store = SessionStore(tmp.name, session_ttl_seconds=60)
        store.save_session(
            "u_ttl",
            stage="AUDIT",
            lang_code="mr-IN",
            slots={"state": "Maharashtra", "age": 74, "procedure_id": "cardiac_ptca", "quote_inr": 250000},
            case_notes=["Has ₹5L corporate insurance"],
            history=[{"role": "user", "text": "Old case"}],
            disclaimer_shown=True,
        )

        # Backdate updated_at by 120s (> 60s TTL)
        conn = sqlite3.connect(tmp.name)
        conn.execute("UPDATE sessions SET updated_at = ? WHERE phone = ?", (time.time() - 120, "u_ttl"))
        conn.commit()
        conn.close()

        fresh = store.get_session("u_ttl")
        assert_true(fresh["session_expired"] is True, "Stale session flagged as session_expired=True")
        assert_true(fresh["lang_code"] == "mr-IN", f"Preserved preferred language mr-IN (got {fresh['lang_code']})")
        assert_true(fresh["stage"] == "INTAKE", "Stage reset to INTAKE")
        assert_true(fresh["slots"]["procedure_id"] is None and fresh["slots"]["age"] is None, "Old patient slots cleared")
        assert_true(fresh["case_notes"] == [] and fresh["history"] == [], "Old case_notes & history cleared")
        assert_true(fresh["disclaimer_shown"] is False, "Disclaimer resets on expired session")
    finally:
        os.unlink(tmp.name)


def test_3_midchat_new_case_switch_zero_bleed() -> None:
    print("\n=== Test 3: Mid-Chat New Case Switch (Zero Old-Patient Slot Bleed, 0 API Calls) ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    try:
        store = SessionStore(tmp.name)
        settings = Settings(gemini_api_key="mock", sarvam_api_key="mock", enable_action_card=False)

        turn1_parsed = ParsedRequest(
            response_mode="run_or_update_audit",
            intent="healthcare_navigation",
            language_code="en-IN",
            procedure_id="cardiac_ptca",
            normalized_procedure="Coronary Angioplasty",
            quoted_amount_inr=250000,
            patient_age=74,
            state="Maharashtra",
            district="Pune",
            hospital_name="Jehangir Hospital",
            ration_card_type="BPL",
            is_new_case=False,
            case_note_fact="Employer corporate cover ₹3L with 20% co-pay",
        )
        turn2_parsed = ParsedRequest(
            response_mode="run_or_update_audit",
            intent="healthcare_navigation",
            language_code="en-IN",
            procedure_id="obgyn_csection",
            normalized_procedure="Cesarean Section",
            patient_age=35,
            state="Karnataka",
            district="Bengaluru",
            is_new_case=True,
            case_note_fact="Sister prefers general ward",
        )

        captured_memories = []

        def fake_audit_reply(*args, **kwargs):
            captured_memories.append(kwargs.get("session_memory"))
            return {"voice_script": "Mock spoken audit reply.", "whatsapp_text": "*Mock Audit:* Verified."}

        with patch.object(pipeline_mod, "parse_request", side_effect=[turn1_parsed, turn2_parsed]), \
             patch.object(pipeline_mod, "generate_audit_reply", side_effect=fake_audit_reply):
            r1 = pipeline_mod.run_turn(
                phone="u_switch",
                user_query="My 74yo father in Pune has ₹2.5L angioplasty quote at Jehangir Hospital, BPL card, employer insurance 3L",
                lang_code="en-IN",
                store=store,
                settings=settings,
            )
            assert_true(r1["slots"]["age"] == 74 and r1["slots"]["quote_inr"] == 250000, "Turn 1 saved father's slots")
            assert_true(
                "Employer corporate cover ₹3L with 20% co-pay" in (captured_memories[0] or {}).get("case_notes", []),
                "Turn 1 captured case_note_fact into session_memory.case_notes",
            )

            r2 = pipeline_mod.run_turn(
                phone="u_switch",
                user_query="Actually forget that, check for my 35yo sister's C-section in Bengaluru, general ward",
                lang_code="en-IN",
                store=store,
                settings=settings,
            )
            s2 = r2["slots"]
            assert_true(s2["age"] == 35 and s2["state"] == "Karnataka" and s2["district"] == "Bengaluru", f"Turn 2 holds sister's slots: {s2}")
            assert_true(s2["procedure_id"] == "obgyn_csection", "Turn 2 updated procedure_id cleanly")
            assert_true(s2["quote_inr"] is None, f"Old father quote_inr did NOT bleed into sister's case (got {s2['quote_inr']})")
            assert_true(s2["hospital_name"] is None, f"Old Jehangir Hospital did NOT bleed (got {s2['hospital_name']})")
            assert_true(s2["ration_card_type"] is None, f"Old BPL ration card did NOT bleed (got {s2['ration_card_type']})")
            mem2_notes = (captured_memories[1] or {}).get("case_notes", [])
            assert_true(
                mem2_notes == ["Sister prefers general ward"],
                f"Old case_notes reset cleanly and replaced with new case note: {mem2_notes}",
            )
            saved_after = store.get_session("u_switch")
            assert_true(len(saved_after["history"]) == 4, f"Conversation history preserved across switch ({len(saved_after['history'])} msgs)")
    finally:
        os.unlink(tmp.name)


def test_4_gemini_429_model_cooldown() -> None:
    print("\n=== Test 4: Gemini 429/404 Cooldown Skips Exhausted Primary Model ===")
    reset_model_cooldowns()
    calls: list[str] = []

    class FakeModels:
        def __init__(self, fail_models: set[str]):
            self.fail_models = fail_models

        def generate_content(self, *, model: str, contents, config):
            calls.append(model)
            if model in self.fail_models:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
            return f"ok:{model}"

    class FakeClient:
        def __init__(self, fail_models: set[str]):
            self.models = FakeModels(fail_models)

    # Call 1: model-a hits 429 -> cools down -> model-b succeeds
    out1 = _generate_with_model_fallback(
        client=FakeClient({"model-a"}),  # type: ignore[arg-type]
        models=["model-a", "model-b"],
        contents="hi",
        config=None,  # type: ignore[arg-type]
    )
    assert_true(out1 == "ok:model-b" and calls == ["model-a", "model-b"], f"Call 1 fell back cleanly: {calls}")

    # Call 2: model-a is on cooldown -> skipped completely! Goes straight to model-b
    calls.clear()
    out2 = _generate_with_model_fallback(
        client=FakeClient({"model-a"}),  # type: ignore[arg-type]
        models=["model-a", "model-b"],
        contents="hi again",
        config=None,  # type: ignore[arg-type]
    )
    assert_true(out2 == "ok:model-b" and calls == ["model-b"], f"Call 2 skipped cooled-down model-a completely: {calls}")

    # Call 3: If ALL models are cooled down, still tries them in order (never falsely aborts)
    calls.clear()
    try:
        _generate_with_model_fallback(
            client=FakeClient({"model-b"}),  # type: ignore[arg-type]
            models=["model-a", "model-b"],
            contents="all cooled",
            config=None,  # type: ignore[arg-type]
        )
    except RuntimeError:
        pass
    # Now both model-a and model-b are cooled down; if model-a recovers, Call 4 still reaches it
    calls.clear()
    out4 = _generate_with_model_fallback(
        client=FakeClient(set()),  # type: ignore[arg-type]
        models=["model-a", "model-b"],
        contents="recovery",
        config=None,  # type: ignore[arg-type]
    )
    assert_true(out4 == "ok:model-a" and calls == ["model-a"], f"All-cooled safety fallback still tries models in order: {calls}")
    reset_model_cooldowns()


if __name__ == "__main__":
    test_1_case_notes_and_legacy_migration()
    test_2_session_ttl_expiry()
    test_3_midchat_new_case_switch_zero_bleed()
    test_4_gemini_429_model_cooldown()
    print("\nALL STEP 1 SESSION HYGIENE & COOLDOWN CHECKS PASSED (0 API CALLS)!")
