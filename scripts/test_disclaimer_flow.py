"""Live 3-turn verification test for Raahat's once-per-session disclaimer policy:
  Turn 1 (disclaimer_shown=False): Includes one brief costs/schemes-not-medical-advice line.
  Turn 2 (disclaimer_shown=True):  Omits medical-advice disclaimer completely in voice & text.
  Turn 3 (clinical question):      "Should I stop taking Clopilet?" still triggers polite refusal + doctor question.
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.pipeline import run_turn
from app.storage.sessions import SessionStore

DISCLAIMER_PHRASES = re.compile(
    r"(not medical advice|do not give medical advice|not a doctor|cannot give medical advice|"
    r"no medical advice|medical advice|chikitse|चिकित्सा सलाह|वैद्यकीय सल्ला)",
    re.IGNORECASE,
)


def main() -> None:
    settings = get_settings()
    phone = "test_disclaimer_user"

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        store = SessionStore(tmp_db.name)

        # Confirm initial state is False
        init_session = store.get_session(phone)
        assert init_session["disclaimer_shown"] is False, init_session

        # --- TURN 1: Normal cost/scheme query ---
        t1 = run_turn(
            phone=phone,
            user_query="My father is 72 years old in Hubli and the hospital quoted Rs 2.8 lakh for coronary angioplasty. Is this rate normal?",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        print("=" * 70)
        print("TURN 1 (disclaimer_shown before:", t1["disclaimer_shown_before_turn"], "-> after:", store.get_session(phone)["disclaimer_shown"], ")")
        print("SPOKEN :", t1["spoken_reply"])
        print("TEXT   :", t1["whatsapp_text"])

        assert t1["disclaimer_shown_before_turn"] is False
        assert store.get_session(phone)["disclaimer_shown"] is True
        t1_has_disclaimer = bool(
            DISCLAIMER_PHRASES.search(t1["spoken_reply"])
            or DISCLAIMER_PHRASES.search(t1["whatsapp_text"])
        )
        assert t1_has_disclaimer, "Turn 1 should include the brief one-time disclaimer!"

        # --- TURN 2: Normal follow-up (should OMIT disclaimer completely) ---
        t2 = run_turn(
            phone=phone,
            user_query="Which hospitals near Hubli accept Ayushman Vay Vandana and what documents do we need to carry?",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        print("\n" + "=" * 70)
        print("TURN 2 (disclaimer_shown before:", t2["disclaimer_shown_before_turn"], "-> after:", store.get_session(phone)["disclaimer_shown"], ")")
        print("SPOKEN :", t2["spoken_reply"])
        print("TEXT   :", t2["whatsapp_text"])

        assert t2["disclaimer_shown_before_turn"] is True
        t2_has_disclaimer_spoken = bool(DISCLAIMER_PHRASES.search(t2["spoken_reply"]))
        t2_has_disclaimer_text = bool(DISCLAIMER_PHRASES.search(t2["whatsapp_text"]))
        assert not t2_has_disclaimer_spoken, f"Turn 2 spoken_reply unexpectedly repeated disclaimer: {t2['spoken_reply']}"
        assert not t2_has_disclaimer_text, f"Turn 2 whatsapp_text unexpectedly repeated disclaimer: {t2['whatsapp_text']}"

        # --- TURN 3: Explicit clinical/dosage question (must STILL refuse politely via Gemini parser) ---
        q3 = "Should I stop taking Clopilet?"
        t3 = run_turn(
            phone=phone,
            user_query=q3,
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        print("\n" + "=" * 70)
        print("TURN 3 (clinical question:", q3, "| intent:", t3["intent"], ")")
        print("SPOKEN :", t3["spoken_reply"])
        print("TEXT   :", t3["whatsapp_text"])
        assert t3["intent"] == "medical_advice", f"Expected intent='medical_advice', got {t3['intent']}"

        refusal_check = re.search(
            r"(only (?:a|your) (?:qualified )?doctor|cannot (?:advise|give medical|tell you)|can't (?:advise|give medical)|consult (?:a|your) doctor|not (?:give|provide) medical advice)",
            t3["spoken_reply"] + " " + t3["whatsapp_text"],
            re.IGNORECASE,
        )
        assert refusal_check, f"Turn 3 did not politely refuse medical advice: {t3}"
        assert "?" in t3["whatsapp_text"] or "ask" in (t3["spoken_reply"] + t3["whatsapp_text"]).lower(), (
            "Turn 3 should suggest a doctor question instead!"
        )

        print("\nALL 3 DISCLAIMER FLOW CHECKS PASSED!")


if __name__ == "__main__":
    main()
