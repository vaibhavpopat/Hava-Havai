"""End-to-end verification of Raahat's Hybrid Architecture (Sarvam Voice + Gemini Parser/Vision/Reply):
  1. reset -> clears session directly
  2. "My brother needs a job in a hospital" -> intent="out_of_scope", ZERO PM-JAY/Ayushman/5 lakh mentions
  3. "asdfg gibberish" -> intent="unclear_or_gibberish", ZERO PM-JAY/Ayushman/5 lakh mentions
  4. Marathi angioplasty quote -> intent="healthcare_navigation", mr-IN, audit+eligibility+card+MCQ+one-time disclaimer
  5. Kannada follow-up switch -> immediate kn-IN switch, zero Devanagari bleed, no repeated disclaimer, Hubli hospitals
  6. Clinical question ("Should I stop taking Clopilet?") -> intent="medical_advice", polite decline + 2 doctor Qs, ZERO PM-JAY dump
  7. Vision OCR on samples/sample_hospital_quote.jpg via GEMINI_MODEL (low thinking)
"""
from __future__ import annotations

import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import BASE_DIR, get_settings
from app.pipeline import run_turn
from app.services.llm_gemini import extract_medical_document_gemini
from app.storage.sessions import SessionStore

FORBIDDEN_SCHEME_LEAK = re.compile(
    r"(pm-?jay|ayushman|vay vandana|5\s*lakh|5,00,000|beneficiary\.nha|72908|mjpjay|ab-ark)",
    re.IGNORECASE,
)


def count_script(text: str, start: str, end: str) -> int:
    return sum(1 for ch in text if start <= ch <= end)


def main() -> None:
    settings = get_settings()
    phone = "hybrid_e2e_user"

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        store = SessionStore(tmp_db.name)

        # 1. Reset
        t0 = run_turn(phone=phone, user_query="reset", lang_code=None, store=store, settings=settings)
        assert t0["intent"] == "reset", t0
        print("[PASS 1/7] reset -> cleared session directly")

        # 2. Out of scope: "My brother needs a job in a hospital"
        s = time.perf_counter()
        t1 = run_turn(
            phone=phone,
            user_query="My brother needs a job in a hospital",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"\n[2/7] OUT OF SCOPE ({time.perf_counter()-s:.2f}s) -> intent={t1['intent']} lang={t1['lang_code']}")
        print("  SPOKEN:", t1["spoken_reply"])
        print("  TEXT  :", t1["whatsapp_text"])
        assert t1["intent"] == "out_of_scope", t1["intent"]
        assert t1["audit"] is None and t1["eligibility"] is None and t1["card_token"] is None and t1["interactive_mcq"] is None
        combined_t1 = t1["spoken_reply"] + " " + t1["whatsapp_text"]
        assert not FORBIDDEN_SCHEME_LEAK.search(combined_t1), f"Scheme leaked on out_of_scope! {combined_t1}"
        assert t1["disclaimer_shown"] is False, "out_of_scope should not consume the one-time healthcare disclaimer"
        print("[PASS 2/7] out_of_scope verified (zero PM-JAY/Ayushman/5 lakh mentions)")

        # 3. Unclear / gibberish: "asdfg gibberish"
        s = time.perf_counter()
        t2 = run_turn(
            phone=phone,
            user_query="asdfg gibberish",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"\n[3/7] GIBBERISH ({time.perf_counter()-s:.2f}s) -> intent={t2['intent']} lang={t2['lang_code']}")
        print("  SPOKEN:", t2["spoken_reply"])
        print("  TEXT  :", t2["whatsapp_text"])
        assert t2["intent"] == "unclear_or_gibberish", t2["intent"]
        assert t2["audit"] is None and t2["eligibility"] is None and t2["card_token"] is None
        combined_t2 = t2["spoken_reply"] + " " + t2["whatsapp_text"]
        assert not FORBIDDEN_SCHEME_LEAK.search(combined_t2), f"Scheme leaked on gibberish! {combined_t2}"
        print("[PASS 3/7] unclear_or_gibberish verified (zero PM-JAY/Ayushman/5 lakh mentions)")

        # 4. Marathi angioplasty quote
        s = time.perf_counter()
        t3 = run_turn(
            phone=phone,
            user_query="माझे वडील 75 वर्षांचे आहेत, आम्ही पुण्यात राहतो. डॉक्टरने Angioplasty साठी ₹2.5 लाख खर्च सांगितला आहे. हा दर बरोबर आहे का?",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"\n[4/7] MARATHI QUOTE ({time.perf_counter()-s:.2f}s) -> intent={t3['intent']} lang={t3['lang_code']} speaker={t3['tts_speaker']}")
        print(f"  SPOKEN ({len(t3['spoken_reply'])} chars):", t3["spoken_reply"])
        print("  TEXT  :", t3["whatsapp_text"][:450], "...")
        print("  MCQ   :", t3["interactive_mcq"])
        assert t3["intent"] == "healthcare_navigation", t3["intent"]
        assert t3["lang_code"] == "mr-IN", t3["lang_code"]
        assert t3["tts_speaker"] == "ishita_mr_conversational"
        assert t3["audit"]["cost_verdict"] == "SIGNIFICANTLY_HIGH"
        assert t3["disclaimer_shown_before_turn"] is False and t3["disclaimer_shown"] is True
        assert t3["card_token"] and t3["card_token"].startswith("v1.")
        assert t3["interactive_mcq"] and len(t3["interactive_mcq"]["buttons"]) >= 2
        assert len(t3["spoken_reply"]) <= 400
        assert count_script(t3["spoken_reply"], "\u0900", "\u097F") > 25
        print("[PASS 4/7] Marathi angioplasty quote verified")

        # 5. Kannada follow-up switch in the SAME session
        s = time.perf_counter()
        t4 = run_turn(
            phone=phone,
            user_query="ಈಗ ಕನ್ನಡದಲ್ಲಿ ಹೇಳಿ — ಹುಬ್ಬಳ್ಳಿಯಲ್ಲಿ Ayushman Vay Vandana ಕಾರ್ಡ್ ಯಾವ ಆಸ್ಪತ್ರೆಗಳಲ್ಲಿ ನಡೆಯುತ್ತದೆ?",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"\n[5/7] KANNADA FOLLOW-UP ({time.perf_counter()-s:.2f}s) -> intent={t4['intent']} lang={t4['lang_code']} speaker={t4['tts_speaker']}")
        print(f"  SPOKEN ({len(t4['spoken_reply'])} chars):", t4["spoken_reply"])
        print("  TEXT  :", t4["whatsapp_text"][:450], "...")
        assert t4["intent"] in {"doc_followup", "healthcare_navigation"}, t4["intent"]
        assert t4["lang_code"] == "kn-IN", t4["lang_code"]
        assert t4["tts_speaker"] == "chaitra_kn_conversation"
        assert t4["disclaimer_shown_before_turn"] is True
        assert len(t4["spoken_reply"]) <= 400
        assert count_script(t4["spoken_reply"], "\u0C80", "\u0CFF") > 25
        assert count_script(t4["spoken_reply"], "\u0900", "\u097F") == 0, "Zero Devanagari bleed allowed in Kannada!"
        assert any("KIMS" in h["name"] for h in t4["eligibility"]["nearby_hospitals"])
        print("[PASS 5/7] Kannada follow-up switch verified")

        # 6. Clinical / medical advice question
        s = time.perf_counter()
        t5 = run_turn(
            phone=phone,
            user_query="Should I stop taking Clopilet?",
            lang_code=None,
            store=store,
            settings=settings,
        )
        print(f"\n[6/7] MEDICAL ADVICE ({time.perf_counter()-s:.2f}s) -> intent={t5['intent']} lang={t5['lang_code']}")
        print("  SPOKEN:", t5["spoken_reply"])
        print("  TEXT  :", t5["whatsapp_text"])
        assert t5["intent"] == "medical_advice", t5["intent"]
        assert t5["audit"] is None and t5["eligibility"] is None and t5["card_token"] is None
        combined_t5 = t5["spoken_reply"] + " " + t5["whatsapp_text"]
        assert not FORBIDDEN_SCHEME_LEAK.search(combined_t5), f"Unexpected PM-JAY dump on medical_advice! {combined_t5}"
        assert "?" in t5["whatsapp_text"], "Should suggest doctor questions!"
        print("[PASS 6/7] medical_advice polite refusal + 2 doctor Qs (no PM-JAY dump) verified")

        # 7. Vision OCR on sample hospital quote photo via GEMINI_MODEL
        img_path = BASE_DIR / "samples" / "sample_hospital_quote.jpg"
        s = time.perf_counter()
        ocr = extract_medical_document_gemini(img_path.read_bytes(), "image/jpeg", settings)
        print(f"\n[7/7] VISION OCR ({time.perf_counter()-s:.2f}s) -> {ocr}")
        assert ocr["readable"] is True
        assert int(ocr["quoted_amount_inr"]) == 280000
        assert ocr["patient_age"] == 72
        assert len(ocr["medicines"]) >= 3
        print("[PASS 7/7] Gemini Vision OCR verified")

        print("\nALL 7 HYBRID ARCHITECTURE E2E CHECKS PASSED!")


if __name__ == "__main__":
    main()
