"""4-Turn Multi-Turn State Machine + Live Bulbul TTS Regression Test:
  Turn 1 (Voice, Hindi): "Mere papa ki angioplasty ke liye 2.5 lakh maang rahe hain"
      -> stage == "INTAKE", asks ONLY for State (slot:state:*), NO PM-JAY/MJPJAY yet, voice note <350 chars + real OggS
  Turn 2 (Interactive button: slot:state:Maharashtra)
      -> slots["state"] == "Maharashtra", preserves angioplasty+250000, asks Age (slot:age:*), NO State again, voice note OggS
  Turn 3 (Interactive button: slot:age:70+)
      -> stage == "AUDIT", remembers angioplasty+250000+Maharashtra+70+, structured bullets mentioning Ayushman Vay Vandana + MJPJAY,
         action buttons (action:*), stateless /card/v1 token, voice note OggS
  Turn 4 (Interactive button: action:doctor_questions)
      -> stage == "FOLLOW_UP", concise doctor questions ONLY, zero repeated slot questions, voice note OggS
"""
from __future__ import annotations

import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.pipeline import run_turn
from app.services.sarvam import sarvam_tts_sync
from app.storage.sessions import SessionStore

PREMATURE_SCHEME_RE = re.compile(
    r"(pm-?jay|mjpjay|ab-ark|pmjay-ma|ayushman|आयुष्मान|पीएम-?जय|5\s*lakh|5,00,000|5 लाख)",
    re.IGNORECASE,
)


def assert_real_tts(label: str, voice_script: str, lang_code: str, settings) -> None:
    assert voice_script and len(voice_script) < 350, (
        f"{label}: voice_script must be non-empty and <350 chars (got {len(voice_script)}): {voice_script}"
    )
    t0 = time.perf_counter()
    ogg = sarvam_tts_sync(voice_script, lang_code, settings)
    assert ogg and len(ogg) > 1000, f"{label}: Bulbul TTS failed or returned empty audio!"
    assert ogg[:4] == b"OggS", f"{label}: Expected OggS header, got {ogg[:4]!r}"
    assert len(ogg) <= 512 * 1024, f"{label}: Voice note exceeded 512 KB WhatsApp limit ({len(ogg)} bytes)"
    print(f"  [TTS OK] {len(voice_script)} chars -> {len(ogg):,} bytes OggS ({time.perf_counter()-t0:.2f}s)")


def main() -> None:
    settings = get_settings()
    phone = "multiturn_regression_user"

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        store = SessionStore(tmp_db.name)

        # ==================== TURN 1: Hindi Voice Input ====================
        t0 = time.perf_counter()
        t1 = run_turn(
            phone=phone,
            user_query="Mere papa ki angioplasty ke liye 2.5 lakh maang rahe hain",
            lang_code="hi-IN",
            store=store,
            settings=settings,
        )
        print("=" * 72)
        print(f"TURN 1 ({time.perf_counter()-t0:.2f}s) | stage={t1['stage']} | lang={t1['lang_code']} | pending={t1['pending_slot']}")
        print("  SLOTS :", t1["slots"])
        print("  VOICE :", t1["voice_script"])
        print("  TEXT  :", t1["whatsapp_text"])
        print("  MCQ   :", [b["id"] for b in (t1["interactive_mcq"] or {}).get("buttons", [])])

        assert t1["stage"] == "INTAKE", f"Expected INTAKE, got {t1['stage']}"
        assert t1["pending_slot"] == "state", f"Expected pending_slot='state', got {t1['pending_slot']}"
        assert t1["audit"] is None and t1["eligibility"] is None
        assert t1["slots"]["procedure"] and "angioplast" in t1["slots"]["procedure"].lower(), t1["slots"]
        assert int(t1["slots"]["quote_inr"]) == 250000, t1["slots"]
        btn_ids_1 = [b["id"] for b in t1["interactive_mcq"]["buttons"]]
        assert all(bid.startswith("slot:state:") for bid in btn_ids_1), btn_ids_1
        t1_all = t1["voice_script"] + " " + t1["whatsapp_text"]
        assert not PREMATURE_SCHEME_RE.search(t1_all), f"Premature scheme mention on Turn 1 INTAKE! {t1_all}"
        assert_real_tts("Turn 1", t1["voice_script"], t1["lang_code"], settings)
        print("[PASS] Turn 1 (INTAKE -> asks ONLY State, no schemes, real OggS voice note)")

        # ==================== TURN 2: Tap slot:state:Maharashtra ====================
        t0 = time.perf_counter()
        t2 = run_turn(
            phone=phone,
            user_query="महाराष्ट्र",
            lang_code=None,
            button_id="slot:state:Maharashtra",
            store=store,
            settings=settings,
        )
        print("\n" + "=" * 72)
        print(f"TURN 2 ({time.perf_counter()-t0:.2f}s) | stage={t2['stage']} | lang={t2['lang_code']} | pending={t2['pending_slot']}")
        print("  SLOTS :", t2["slots"])
        print("  VOICE :", t2["voice_script"])
        print("  TEXT  :", t2["whatsapp_text"])
        print("  MCQ   :", [b["id"] for b in (t2["interactive_mcq"] or {}).get("buttons", [])])

        assert t2["stage"] == "INTAKE", f"Expected INTAKE, got {t2['stage']}"
        assert t2["lang_code"] == "hi-IN", f"Button tap should preserve hi-IN, got {t2['lang_code']}"
        assert t2["slots"]["state"] == "Maharashtra", t2["slots"]
        assert "angioplast" in str(t2["slots"]["procedure"]).lower(), "Lost prior procedure slot!"
        assert int(t2["slots"]["quote_inr"]) == 250000, "Lost prior quote_inr slot!"
        assert t2["pending_slot"] == "age", f"Expected pending_slot='age', got {t2['pending_slot']}"
        assert t2["audit"] is None and t2["eligibility"] is None
        btn_ids_2 = [b["id"] for b in t2["interactive_mcq"]["buttons"]]
        assert all(bid.startswith("slot:age:") for bid in btn_ids_2), btn_ids_2
        t2_all = t2["voice_script"] + " " + t2["whatsapp_text"]
        assert not PREMATURE_SCHEME_RE.search(t2_all), f"Premature scheme mention on Turn 2 INTAKE! {t2_all}"
        assert_real_tts("Turn 2", t2["voice_script"], t2["lang_code"], settings)
        print("[PASS] Turn 2 (slot:state:Maharashtra -> saved non-destructively, asks Age, real OggS voice note)")

        # ==================== TURN 3: Tap slot:age:70+ ====================
        t0 = time.perf_counter()
        t3 = run_turn(
            phone=phone,
            user_query="70+ वर्ष",
            lang_code=None,
            button_id="slot:age:70+",
            store=store,
            settings=settings,
        )
        print("\n" + "=" * 72)
        print(f"TURN 3 ({time.perf_counter()-t0:.2f}s) | stage={t3['stage']} | lang={t3['lang_code']} | pending={t3['pending_slot']}")
        print("  SLOTS :", t3["slots"])
        print("  VOICE :", t3["voice_script"])
        print("  TEXT  :\n" + t3["whatsapp_text"])
        print("  MCQ   :", [b["id"] for b in (t3["interactive_mcq"] or {}).get("buttons", [])])

        assert t3["stage"] == "AUDIT", f"Expected AUDIT, got {t3['stage']}"
        assert t3["lang_code"] == "hi-IN"
        assert t3["slots"]["state"] == "Maharashtra"
        assert t3["slots"]["age"] == "70+"
        assert int(t3["slots"]["quote_inr"]) == 250000
        assert "angioplast" in str(t3["slots"]["procedure"]).lower()
        assert t3["audit"]["cost_verdict"] == "SIGNIFICANTLY_HIGH"
        assert t3["card_token"] and t3["card_token"].startswith("v1.")
        scheme_ids_3 = [s["id"] for s in t3["eligibility"]["eligible_schemes"]]
        assert "ayushman_vay_vandana" in scheme_ids_3, scheme_ids_3
        assert "mjpjay_maharashtra" in scheme_ids_3, scheme_ids_3
        t3_all = t3["voice_script"] + " " + t3["whatsapp_text"]
        assert re.search(r"(vay\s*vandana|वय\s*वंदना)", t3_all, re.IGNORECASE), f"Missing Ayushman Vay Vandana in Turn 3: {t3_all}"
        assert re.search(r"(mjpjay|महात्मा\s*ज्योतिराव|फुले)", t3_all, re.IGNORECASE), f"Missing MJPJAY in Turn 3: {t3_all}"
        btn_ids_3 = [b["id"] for b in t3["interactive_mcq"]["buttons"]]
        assert all(bid.startswith("action:") for bid in btn_ids_3), f"Expected action:* buttons after AUDIT, got {btn_ids_3}"
        assert_real_tts("Turn 3", t3["voice_script"], t3["lang_code"], settings)
        print("[PASS] Turn 3 (AUDIT -> remembers all 4 slots, Ayushman Vay Vandana + MJPJAY bullets, action:* buttons, real OggS voice note)")

        # ==================== TURN 4: Tap action:doctor_questions ====================
        t0 = time.perf_counter()
        t4 = run_turn(
            phone=phone,
            user_query="डॉक्टर से प्रश्न",
            lang_code=None,
            button_id="action:doctor_questions",
            store=store,
            settings=settings,
        )
        print("\n" + "=" * 72)
        print(f"TURN 4 ({time.perf_counter()-t0:.2f}s) | stage={t4['stage']} | lang={t4['lang_code']} | pending={t4['pending_slot']}")
        print("  VOICE :", t4["voice_script"])
        print("  TEXT  :\n" + t4["whatsapp_text"])
        print("  MCQ   :", [b["id"] for b in (t4["interactive_mcq"] or {}).get("buttons", [])])

        assert t4["stage"] == "FOLLOW_UP", f"Expected FOLLOW_UP, got {t4['stage']}"
        assert t4["pending_slot"] is None
        assert t4["lang_code"] == "hi-IN"
        assert "?" in t4["whatsapp_text"], f"Expected doctor questions in Turn 4: {t4['whatsapp_text']}"
        assert not re.search(r"(किस राज्य|कौन से राज्य|मरीज की उम्र|उम्र क्या है)", t4["whatsapp_text"]), (
            f"Turn 4 unexpectedly re-asked state/age! {t4['whatsapp_text']}"
        )
        assert_real_tts("Turn 4", t4["voice_script"], t4["lang_code"], settings)
        print("[PASS] Turn 4 (FOLLOW_UP -> concise doctor questions ONLY, zero repeated slot questions, real OggS voice note)")

        print("\nALL 4 MULTI-TURN STATE MACHINE + LIVE BULBUL TTS REGRESSION CHECKS PASSED!")


if __name__ == "__main__":
    main()
