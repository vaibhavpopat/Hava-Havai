"""Strict Adversarial Conversational Relevance & Honesty Verification Suite:
  - Offline checks: verify_hospital_in_kb() & render_playbook(hospital_verified=False/True)
  - Test 1 (Exact screenshot reproduction):
      Maharashtra + 70+ + ₹2.5L Angioplasty (no hospital named)
      -> tap action:refusal_playbook (must NOT claim 'We checked that this hospital is empanelled')
      -> challenge: "but how did you know which hospital I am at? You didn't ask my hospital name so how did you check that this hospital is eligible?"
      -> MUST return response_mode == 'direct_conversation', admit not knowing hospital name,
         ask for hospital name, NOT contain 'Rate Check', NOT resend '/card/', real Bulbul OggS!
  - Test 2 (Narrow policy question mid-session):
      "What if my father also has private corporate insurance from my job?"
      -> MUST return response_mode == 'direct_conversation', directly answer Vay Vandana
         stackability with private insurance, NOT re-dump 'Rate Check' or '/card/', real Bulbul OggS!
  - Test 3 (Naming an unlisted hospital updates cleanly):
      "He is admitted at Jehangir Hospital in Pune"
      -> MUST extract hospital_name='Jehangir Hospital', verify against data/hospitals.json
         (hospital_verified == False), honestly report it is not in Raahat's local directory
         without fabricating empanelment, and provide live verification steps!
"""
from __future__ import annotations

import asyncio
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.engine.eligibility import verify_hospital_in_kb
from app.engine.playbooks import render_playbook
from app.pipeline import run_turn
from app.services.sarvam import sarvam_tts
from app.storage.sessions import SessionStore

BRACKET_RE = re.compile(r"\[[^\]]+\]")
FALSE_EMPANELMENT_RE = re.compile(
    r"(we checked that this hospital is empanelled|we confirmed that this hospital is empanelled|"
    r"we verified that this hospital is empanelled|jehangir hospital is empanelled)",
    re.IGNORECASE,
)


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"ASSERTION FAILED: {msg}")
    print(f"  [PASS] {msg}")


def test_0_offline_hospital_verification_and_playbooks() -> None:
    print("\n=== Test 0: Offline Hospital Verification & Playbook Honesty ===")
    hv_none = verify_hospital_in_kb(None, state="Maharashtra", district="Pune")
    assert_true(hv_none["hospital_name"] is None and hv_none["hospital_verified"] is False, "None hospital -> unverified")

    hv_generic = verify_hospital_in_kb("a private hospital in Pune", state="Maharashtra", district="Pune")
    assert_true(hv_generic["hospital_name"] is None and hv_generic["hospital_verified"] is False, "Generic 'private hospital in Pune' -> NOT falsely matched to KEM Pune")

    hv_jehangir = verify_hospital_in_kb("Jehangir Hospital", state="Maharashtra", district="Pune")
    assert_true(
        hv_jehangir["hospital_name"] == "Jehangir Hospital" and hv_jehangir["hospital_verified"] is False,
        "Unlisted 'Jehangir Hospital' -> extracted cleanly with hospital_verified=False",
    )

    hv_kem = verify_hospital_in_kb("KEM Hospital", state="Maharashtra", district="Pune")
    assert_true(
        hv_kem["hospital_name"] == "KEM Hospital Pune" and hv_kem["hospital_verified"] is True,
        "Listed 'KEM Hospital' (Pune) -> matched 'KEM Hospital Pune' with hospital_verified=True",
    )

    pb_unv = render_playbook(
        "cashless_refusal",
        hospital_name=None,
        hospital_verified=False,
        state_name="Maharashtra",
        procedure_name="Coronary Angioplasty",
        scheme_name="Ayushman Vay Vandana",
    )
    assert pb_unv is not None
    assert_true(
        "we checked that this hospital is empanelled" not in pb_unv["what_to_say_at_desk"].lower(),
        "Unverified cashless_refusal playbook NEVER claims 'We checked that this hospital is empanelled'",
    )
    assert_true(
        pb_unv["what_to_say_at_desk"].lower().startswith("if this hospital is empanelled"),
        "Unverified desk script phrased honestly ('If this hospital is empanelled...')",
    )
    assert_true(
        bool(pb_unv.get("verification_caveat")) and "hospitals.pmjay.gov.in" in pb_unv["verification_caveat"],
        "Unverified playbook includes explicit verification_caveat with hospitals.pmjay.gov.in",
    )

    pb_ver = render_playbook(
        "cashless_refusal",
        hospital_name="KEM Hospital Pune",
        hospital_verified=True,
        city_or_district="Pune",
        state_name="Maharashtra",
        procedure_name="Coronary Angioplasty",
        scheme_name="Ayushman Vay Vandana",
    )
    assert pb_ver is not None
    assert_true(
        pb_ver["hospital_verified"] is True and "KEM Hospital Pune" in pb_ver["what_to_say_at_desk"] and pb_ver["verification_caveat"] is None,
        "Verified playbook accurately cites matched hospital name without caveat",
    )


async def test_1_2_3_live_adversarial_conversation() -> None:
    print("\n=== Live Adversarial Conversational Relevance Tests (Tests 1, 2, 3) ===")
    settings = get_settings()
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    store = SessionStore(tmp.name)
    phone = "test_adversarial_relevance_1"

    try:
        # Setup Turn 1: Maharashtra + 70+ + ₹2.5L Angioplasty (NO hospital named)
        t1 = run_turn(
            phone=phone,
            user_query="My 72-year-old father in Maharashtra was quoted Rs 2.5 lakh for coronary angioplasty.",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        print(f"\n[SETUP TURN 1] mode={t1['response_mode']} stage={t1['stage']} slots_hosp={t1['slots'].get('hospital_name')}")
        assert_true(t1["response_mode"] == "run_or_update_audit" and t1["stage"] == "AUDIT", "Setup Turn 1 ran AUDIT")
        assert_true(t1["slots"].get("hospital_name") is None and not t1["slots"].get("hospital_verified"), "No hospital named -> hospital_verified is False")

        # Test 1A: Tap action:refusal_playbook -> must NOT falsely claim empanelment
        t2 = run_turn(
            phone=phone,
            user_query="Hospital Refused?",
            lang_code="en-IN",
            store=store,
            settings=settings,
            button_id="action:refusal_playbook",
        )
        print(f"\n[TEST 1A: action:refusal_playbook]\nTEXT:\n{t2['whatsapp_text']}\nVOICE ({len(t2['voice_script'])} chars): {t2['voice_script']}")
        assert_true(t2["stage"] == "FOLLOW_UP", "Refusal playbook ran in FOLLOW_UP")
        assert_true(not FALSE_EMPANELMENT_RE.search(t2["whatsapp_text"]), "Refusal playbook text does NOT falsely claim 'We checked that this hospital is empanelled'")
        assert_true(not FALSE_EMPANELMENT_RE.search(t2["voice_script"]), "Refusal playbook voice does NOT falsely claim empanelment")
        assert_true(not BRACKET_RE.search(t2["whatsapp_text"]), "Refusal playbook has zero raw [brackets]")
        assert_true(
            bool(re.search(r"(haven't|have not|not verified|not yet|don't know|do not know|share.*hospital|hospital name|hospitals\.pmjay\.gov\.in)", t2["whatsapp_text"], re.I)),
            "Refusal playbook honestly notes hospital empanelment is unverified yet / asks to verify",
        )
        ogg2 = await sarvam_tts(t2["voice_script"], t2["lang_code"], settings)
        assert_true(bool(ogg2) and ogg2[:4] == b"OggS", f"Test 1A Bulbul OggS audio OK ({len(ogg2 or b'')} bytes)")

        # Test 1B: Exact screenshot challenge!
        t3 = run_turn(
            phone=phone,
            user_query="but how did you know which hospital I am at? You didn't ask my hospital name so how did you check that this hospital is eligible?",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        print(f"\n[TEST 1B: Challenge]\nmode={t3['response_mode']} mcq={t3['interactive_mcq']}\nTEXT:\n{t3['whatsapp_text']}\nVOICE ({len(t3['voice_script'])} chars): {t3['voice_script']}")
        assert_true(t3["response_mode"] == "direct_conversation", f"Challenge routed to response_mode='direct_conversation' (got {t3['response_mode']})")
        assert_true(
            bool(re.search(r"(don't know|do not know|haven't|have not|didn't|did not|not know|not verified)", t3["whatsapp_text"], re.I)),
            "Challenge reply directly admits NOT knowing/verifying their hospital",
        )
        assert_true(
            bool(re.search(r"(hospital name|name of the hospital|which hospital|share.*hospital)", t3["whatsapp_text"], re.I)),
            "Challenge reply asks the user for their hospital name",
        )
        assert_true("Rate Check" not in t3["whatsapp_text"], "Challenge reply does NOT re-dump 'Rate Check'")
        assert_true("/card/" not in t3["whatsapp_text"] and t3["card_url"] is None, "Challenge reply does NOT resend /card/")
        assert_true(len(t3["voice_script"]) <= 350, f"Test 1B voice_script <= 350 chars ({len(t3['voice_script'])})")
        ogg3 = await sarvam_tts(t3["voice_script"], t3["lang_code"], settings)
        assert_true(bool(ogg3) and ogg3[:4] == b"OggS", f"Test 1B Bulbul OggS audio OK ({len(ogg3 or b'')} bytes)")

        # Test 2: Narrow policy question mid-session (private corporate insurance stackability)
        t4 = run_turn(
            phone=phone,
            user_query="What if my father also has private corporate insurance from my job?",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        print(f"\n[TEST 2: Private Corporate Insurance]\nmode={t4['response_mode']}\nTEXT:\n{t4['whatsapp_text']}\nVOICE ({len(t4['voice_script'])} chars): {t4['voice_script']}")
        assert_true(t4["response_mode"] == "direct_conversation", f"Policy question routed to response_mode='direct_conversation' (got {t4['response_mode']})")
        assert_true(
            bool(re.search(r"(private|corporate)", t4["whatsapp_text"], re.I))
            and bool(re.search(r"(stack|alongside|both|still|eligible|yes|in addition)", t4["whatsapp_text"], re.I)),
            "Policy reply directly answers Vay Vandana stackability with private corporate insurance",
        )
        assert_true("Rate Check" not in t4["whatsapp_text"], "Policy reply does NOT re-dump 'Rate Check'")
        assert_true("/card/" not in t4["whatsapp_text"] and t4["card_url"] is None, "Policy reply does NOT resend /card/")
        assert_true(len(t4["voice_script"]) <= 350, f"Test 2 voice_script <= 350 chars ({len(t4['voice_script'])})")
        ogg4 = await sarvam_tts(t4["voice_script"], t4["lang_code"], settings)
        assert_true(bool(ogg4) and ogg4[:4] == b"OggS", f"Test 2 Bulbul OggS audio OK ({len(ogg4 or b'')} bytes)")

        # Test 3: Naming an unlisted hospital updates cleanly without fabricating empanelment
        t5 = run_turn(
            phone=phone,
            user_query="He is admitted at Jehangir Hospital in Pune",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        print(f"\n[TEST 3: Jehangir Hospital Pune]\nmode={t5['response_mode']} hosp={t5['slots'].get('hospital_name')} verified={t5['slots'].get('hospital_verified')}\nTEXT:\n{t5['whatsapp_text']}\nVOICE ({len(t5['voice_script'])} chars): {t5['voice_script']}")
        assert_true(
            t5["parsed"] is not None and "jehangir" in str(t5["parsed"].get("hospital_name") or "").lower(),
            f"Parser extracted hospital_name='Jehangir Hospital' (got {t5['parsed'].get('hospital_name') if t5['parsed'] else None})",
        )
        assert_true(
            "jehangir" in str(t5["slots"].get("hospital_name") or "").lower()
            and t5["slots"].get("hospital_verified") is False,
            "Session saved hospital_name='Jehangir Hospital' with hospital_verified=False",
        )
        assert_true(
            t5["hospital_verification"]["hospital_verified"] is False,
            "Deterministic KB verification confirmed Jehangir Hospital is unlisted (hospital_verified=False)",
        )
        assert_true(
            "jehangir" in t5["whatsapp_text"].lower()
            and not FALSE_EMPANELMENT_RE.search(t5["whatsapp_text"])
            and bool(re.search(r"(not listed|not in|cannot confirm|can't confirm|not verified|hospitals\.pmjay\.gov\.in|14555|155388)", t5["whatsapp_text"], re.I)),
            "Reply honestly reports Jehangir Hospital is unlisted/unverified without fabricating empanelment",
        )
        assert_true(len(t5["voice_script"]) <= 350, f"Test 3 voice_script <= 350 chars ({len(t5['voice_script'])})")
        ogg5 = await sarvam_tts(t5["voice_script"], t5["lang_code"], settings)
        assert_true(bool(ogg5) and ogg5[:4] == b"OggS", f"Test 3 Bulbul OggS audio OK ({len(ogg5 or b'')} bytes)")

    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


if __name__ == "__main__":
    test_0_offline_hospital_verification_and_playbooks()
    asyncio.run(test_1_2_3_live_adversarial_conversation())
    print("\nALL ADVERSARIAL CONVERSATIONAL RELEVANCE & HONESTY TESTS PASSED!")
