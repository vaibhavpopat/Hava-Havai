"""Unit + Live E2E test verifying per-turn language switching (Marathi -> Kannada -> Gujarati)
within a single session:
  - Turn 1 (Marathi text):   lang_code='mr-IN', Devanagari reply, speaker='ishita_mr_conversational'
  - Turn 2 (Kannada text):   lang_code='kn-IN', Kannada script reply immediately (zero Marathi/Devanagari bleed), speaker='chaitra_kn_conversation'
  - Turn 3 (Gujarati text):  lang_code='gu-IN', Gujarati script reply immediately (zero Kannada/Devanagari bleed), speaker='pooja_gu_conversational'
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.pipeline import run_turn
from app.services.llm_gemini import parse_request
from app.services.sarvam import get_speaker_for_lang
from app.storage.sessions import SessionStore


def count_script(text: str, start: str, end: str) -> int:
    return sum(1 for ch in text if start <= ch <= end)


def run_unit_checks() -> None:
    print("=== Parser Language Detection & Bulbul Speaker Mapping Checks ===")
    settings = get_settings()
    empty_sess = {"stage": "INTAKE", "pending_slot": None, "asked_slots": [], "has_doc": False, "previous_lang": "hi-IN", "known_slots": {}, "history": []}

    cases = [
        ("माझ्या आजीला Angioplasty साठी ₹2.5 लाख खर्च सांगितला आहे", "mr-IN"),
        ("ನಮ್ಮ ತಂದೆಗೆ 72 ವರ್ಷ, ಹುಬ್ಬಳ್ಳಿಯಿಂದ", "kn-IN"),
        ("મારા પિતા 72 વર્ષના છે, અમદાવાદમાં", "gu-IN"),
        ("मेरे पिताजी 72 साल के हैं और हार्ट स्टेंट का खर्च जानना है", "hi-IN"),
        ("Is Rs 2.8 lakh normal for angioplasty?", "en-IN"),
    ]
    for text, expected_lang in cases:
        parsed = parse_request(user_text=text, session_summary=empty_sess, settings=settings)
        assert parsed.language_code == expected_lang, f"For {text!r}: expected {expected_lang}, got {parsed.language_code}"

    assert get_speaker_for_lang("mr-IN") == "ishita_mr_conversational"
    assert get_speaker_for_lang("kn-IN") == "chaitra_kn_conversation"
    assert get_speaker_for_lang("gu-IN") == "pooja_gu_conversational"
    assert get_speaker_for_lang("hi-IN") == "ritu_hi_medical"
    assert get_speaker_for_lang("en-IN") == "ritu_en_medical"
    print("[PASS] Gemini parse_request language detection (5 languages) and Bulbul speaker mapping")


def run_live_session_switch_test() -> None:
    print("\n=== Live E2E Session Test: Marathi -> Kannada -> Gujarati ===")
    settings = get_settings()
    phone = "lang_switch_user"

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        store = SessionStore(tmp_db.name)

        # Turn 1: Marathi
        t1 = run_turn(
            phone=phone,
            user_query="माझे वडील 75 वर्षांचे आहेत, आम्ही पुण्यात राहतो. डॉक्टरने Angioplasty साठी ₹2.5 लाख खर्च सांगितला आहे. हा दर बरोबर आहे का?",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"\n--- TURN 1 (Marathi) -> lang={t1['lang_code']} | speaker={t1['tts_speaker']} ---")
        print("SPOKEN:", t1["spoken_reply"])
        print("TEXT  :", t1["whatsapp_text"][:320], "...")
        assert t1["lang_code"] == "mr-IN", t1["lang_code"]
        assert store.get_session(phone)["lang"] == "mr-IN"
        assert t1["tts_speaker"] == "ishita_mr_conversational"
        assert count_script(t1["spoken_reply"], "\u0900", "\u097F") > 25, "Turn 1 spoken must be in Devanagari!"
        assert count_script(t1["whatsapp_text"], "\u0900", "\u097F") > 25, "Turn 1 text must be in Devanagari!"

        # Turn 2: Immediate switch to Kannada in the SAME session
        t2 = run_turn(
            phone=phone,
            user_query="ಈಗ ಕನ್ನಡದಲ್ಲಿ ಹೇಳಿ — ಹುಬ್ಬಳ್ಳಿಯಲ್ಲಿ Ayushman Vay Vandana ಕಾರ್ಡ್ ಯಾವ ಆಸ್ಪತ್ರೆಗಳಲ್ಲಿ ನಡೆಯುತ್ತದೆ?",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"\n--- TURN 2 (Kannada) -> lang={t2['lang_code']} | speaker={t2['tts_speaker']} ---")
        print("SPOKEN:", t2["spoken_reply"])
        print("TEXT  :", t2["whatsapp_text"][:320], "...")
        assert t2["lang_code"] == "kn-IN", t2["lang_code"]
        assert store.get_session(phone)["lang"] == "kn-IN"
        assert t2["tts_speaker"] == "chaitra_kn_conversation"
        assert count_script(t2["spoken_reply"], "\u0C80", "\u0CFF") > 25, "Turn 2 spoken must immediately switch to Kannada!"
        assert count_script(t2["whatsapp_text"], "\u0C80", "\u0CFF") > 25, "Turn 2 text must immediately switch to Kannada!"
        assert count_script(t2["spoken_reply"], "\u0900", "\u097F") == 0, "Zero Devanagari bleed allowed in Kannada spoken reply!"

        # Turn 3: Immediate switch to Gujarati in the SAME session
        t3 = run_turn(
            phone=phone,
            user_query="હવે ગુજરાતીમાં કહો — આ કાર્ડ બનાવવા માટે કયા કાગળો (documents) જોઈએ અને અમદાવાદમાં કઈ હોસ્પિટલ છે?",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"\n--- TURN 3 (Gujarati) -> lang={t3['lang_code']} | speaker={t3['tts_speaker']} ---")
        print("SPOKEN:", t3["spoken_reply"])
        print("TEXT  :", t3["whatsapp_text"][:320], "...")
        assert t3["lang_code"] == "gu-IN", t3["lang_code"]
        assert store.get_session(phone)["lang"] == "gu-IN"
        assert t3["tts_speaker"] == "pooja_gu_conversational"
        assert count_script(t3["spoken_reply"], "\u0A80", "\u0AFF") > 25, "Turn 3 spoken must immediately switch to Gujarati!"
        assert count_script(t3["whatsapp_text"], "\u0A80", "\u0AFF") > 25, "Turn 3 text must immediately switch to Gujarati!"
        assert count_script(t3["spoken_reply"], "\u0C80", "\u0CFF") == 0, "Zero Kannada bleed allowed in Gujarati spoken reply!"
        assert count_script(t3["spoken_reply"], "\u0900", "\u097F") == 0, "Zero Devanagari bleed allowed in Gujarati spoken reply!"

        print("\nALL LANGUAGE-SWITCHING CHECKS (Marathi -> Kannada -> Gujarati) PASSED!")


if __name__ == "__main__":
    run_unit_checks()
    run_live_session_switch_test()
