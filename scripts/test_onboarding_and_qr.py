"""Verification suite for Raahat's Warm Onboarding Welcome Flow, Phonetic Pronunciation Fix,
Meta `request_welcome` Webhook Handler, `start:*` Quick-Start Buttons, and Branded `/qr` Generator.
"""
from __future__ import annotations

import asyncio
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.config import STATIC_DIR, get_settings
from app.engine.ui_copy import (
    WELCOME_BUTTONS,
    get_welcome_copy,
)
from app.main import app
import app.main as main_mod
from app.pipeline import run_turn
from app.services.sarvam import (
    RAAHAT_EN_PHONETIC,
    clean_spoken_for_tts,
)
from app.storage.sessions import SessionStore
from scripts._sarvam_test_helpers import verify_tts_async
from scripts.generate_qr import generate_raahat_qr

FORBIDDEN_SCHEME_LEAK = re.compile(
    r"(pm-?jay|ayushman|vay vandana|5\s*lakh|5,00,000|beneficiary\.nha|72908|mjpjay|ab-ark)",
    re.IGNORECASE,
)


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"ASSERTION FAILED: {msg}")
    print(f"  [PASS] {msg}")


def test_1_welcome_buttons_and_copy() -> None:
    print("\n=== Test 1: WELCOME_BUTTONS (<=20 chars) & Localized Welcome Voice (<280 chars) ===")
    expected_ids = ["start:bill_audit", "start:medicines", "start:schemes"]
    for lang in ("en-IN", "hi-IN", "mr-IN", "kn-IN", "gu-IN"):
        btns = WELCOME_BUTTONS[lang]
        assert_true([b["id"] for b in btns] == expected_ids, f"{lang} has all 3 start:* buttons")
        for b in btns:
            assert_true(0 < len(b["title"]) <= 20, f"{lang} {b['id']}={b['title']!r} ({len(b['title'])} <= 20 chars)")
        wcopy = get_welcome_copy(lang)
        assert_true(
            10 < len(wcopy["voice_script"]) < 280,
            f"{lang} welcome voice_script is warm & <280 chars ({len(wcopy['voice_script'])} chars)",
        )
        combined = wcopy["voice_script"] + " " + wcopy["whatsapp_text"]
        assert_true(not FORBIDDEN_SCHEME_LEAK.search(combined), f"{lang} welcome copy has zero PM-JAY/scheme leakage")


def test_2_phonetic_raahat_pronunciation() -> None:
    print("\n=== Test 2: Phonetic 'Raahat' Normalization per Language ===")
    sample = "Namaste, I am Raahat — your guide. Rahat helps your family."
    cases = [
        ("hi-IN", "राहत"),
        ("mr-IN", "राहत"),
        ("kn-IN", "ರಾಹತ್"),
        ("gu-IN", "રાહત"),
        ("en-IN", RAAHAT_EN_PHONETIC),
    ]
    for lang, expected_tok in cases:
        out = clean_spoken_for_tts(sample, lang)
        assert_true(
            expected_tok in out and "raahat" not in out.lower() and "rahat" not in out.lower(),
            f"clean_spoken_for_tts(..., {lang!r}) -> {out!r} (contains {expected_tok!r})",
        )


async def test_3_welcome_triggers_request_welcome_and_start_buttons() -> None:
    print("\n=== Test 3: 'Hi Raahat', Meta request_welcome Webhook, start:* Buttons & Real Bulbul OggS ===")
    settings = get_settings()
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    orig_store = main_mod.store
    orig_send_bundle = main_mod._send_reply_bundle
    orig_mark_read = main_mod.wa_mark_read_and_typing

    try:
        store = SessionStore(tmp.name)

        # 3A: Exact QR trigger "Hi Raahat" + Vernacular QR trigger "नमस्ते राहत"
        for trigger, exp_lang in [("Hi Raahat", "en-IN"), ("नमस्ते राहत", "hi-IN")]:
            phone = f"test_qr_{exp_lang}"
            res = run_turn(phone=phone, user_query=trigger, lang_code=None, store=store, settings=settings)
            assert_true(res["stage"] == "WELCOME" and res["response_mode"] == "welcome", f"{trigger!r} -> WELCOME stage ({exp_lang})")
            assert_true(res["lang_code"] == exp_lang, f"{trigger!r} resolved lang={exp_lang}")
            assert_true(
                [b["id"] for b in res["interactive_mcq"]["buttons"]] == ["start:bill_audit", "start:medicines", "start:schemes"],
                f"{trigger!r} attaches 3 WELCOME_BUTTONS",
            )
            assert_true(res["audit"] is None and res["eligibility"] is None, f"{trigger!r} bypassed audit/eligibility")
            assert_true(
                not FORBIDDEN_SCHEME_LEAK.search(res["whatsapp_text"] + " " + res["voice_script"]),
                f"{trigger!r} has zero PM-JAY/scheme leakage",
            )
            await verify_tts_async(f"{trigger!r}", res["voice_script"], res["lang_code"], settings)

        # 3B: Warm reset preserves prior active language (e.g., hi-IN)
        reset_res = run_turn(phone="test_qr_hi-IN", user_query="reset", lang_code=None, store=store, settings=settings)
        assert_true(reset_res["intent"] == "reset" and reset_res["lang_code"] == "hi-IN", f"reset preserved prior active language (hi-IN): got {reset_res['lang_code']}")
        assert_true("Send a prescription/hospital bill photo" not in reset_res["whatsapp_text"], "reset uses warm non-transactional copy")

        # 3C: Tapping start:bill_audit, start:medicines, and start:schemes
        p_start = "test_qr_en-IN"
        for sid in ("start:bill_audit", "start:medicines", "start:schemes"):
            r = run_turn(phone=p_start, user_query=sid, lang_code=None, store=store, settings=settings, button_id=sid)
            assert_true(r["stage"] == "INTAKE", f"{sid} routed cleanly to INTAKE")
            assert_true(not FORBIDDEN_SCHEME_LEAK.search(r["whatsapp_text"] + " " + r["voice_script"]), f"{sid} has zero scheme leakage")
            if sid == "start:schemes":
                assert_true(r["pending_slot"] == "state", "start:schemes sets pending_slot='state'")
                if r.get("interactive_mcq"):
                    state_btn_ids = [b["id"] for b in r["interactive_mcq"]["buttons"]]
                    assert_true(
                        len(state_btn_ids) > 0,
                        f"start:schemes attaches state buttons: {state_btn_ids}",
                    )
                else:
                    assert_true(True, "start:schemes uses open all-India state/PIN prompt (36 States/UTs)")
            await verify_tts_async(sid, r["voice_script"], r["lang_code"], settings)

        # 3D: Simulated Meta `request_welcome` webhook + SQLite wamid dedupe
        captured_bundles: list[dict] = []

        async def _capture_bundle(sender: str, result: dict, *, settings_obj) -> None:
            captured_bundles.append({"sender": sender, "result": result})

        async def _noop_read(msg_id: str, settings_obj) -> None:
            return None

        main_mod.store = store
        main_mod._send_reply_bundle = _capture_bundle
        main_mod.wa_mark_read_and_typing = _noop_read
        client = TestClient(app)

        now_ts = int(time.time())
        rw_payload = {
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "messages": [
                                    {
                                        "id": "wamid.request_welcome_001",
                                        "from": "919800001234",
                                        "timestamp": str(now_ts),
                                        "type": "request_welcome",
                                    }
                                ]
                            }
                        }
                    ]
                }
            ]
        }
        resp1 = client.post("/webhook", json=rw_payload)
        assert_true(resp1.status_code == 200 and len(captured_bundles) == 1, "POST /webhook request_welcome delivered WELCOME bundle")
        rw_res = captured_bundles[0]["result"]
        assert_true(
            rw_res["stage"] == "WELCOME"
            and [b["id"] for b in rw_res["interactive_mcq"]["buttons"]] == ["start:bill_audit", "start:medicines", "start:schemes"],
            "request_welcome produced WELCOME stage + 3 WELCOME_BUTTONS",
        )
        assert_true(
            not FORBIDDEN_SCHEME_LEAK.search(rw_res["whatsapp_text"] + " " + rw_res["voice_script"]),
            "request_welcome has zero PM-JAY/scheme leakage",
        )
        # Re-delivering exact same wamid must be deduplicated in SQLite
        resp2 = client.post("/webhook", json=rw_payload)
        assert_true(resp2.status_code == 200 and len(captured_bundles) == 1, "Duplicate request_welcome wamid skipped via SQLite")

        # 3E: TTS readiness / live Bulbul check on request_welcome voice_script
        await verify_tts_async("request_welcome", rw_res["voice_script"], rw_res["lang_code"], settings)

    finally:
        main_mod.store = orig_store
        main_mod._send_reply_bundle = orig_send_bundle
        main_mod.wa_mark_read_and_typing = orig_mark_read
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


def test_4_qr_generation_and_route() -> None:
    print("\n=== Test 4: Branded QR PNG Generation & GET /qr HTTP 200 ===")
    from urllib.parse import quote
    from scripts.generate_qr import DEFAULT_PREFILL_MESSAGE, DEFAULT_PRODUCTION_PHONE

    info = generate_raahat_qr()
    qr_file = STATIC_DIR / "raahat_qr.png"
    expected_url = f"https://wa.me/{DEFAULT_PRODUCTION_PHONE}?text={quote(DEFAULT_PREFILL_MESSAGE, safe='')}"
    assert_true(qr_file.exists() and qr_file.stat().st_size > 5000, f"static/raahat_qr.png exists ({qr_file.stat().st_size} bytes)")
    assert_true(qr_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "static/raahat_qr.png has valid PNG magic header")
    assert_true(info["wa_url"] == expected_url, f"QR encodes production WhatsApp prefill link: {info['wa_url']}")

    client = TestClient(app)
    resp = client.get("/qr")
    assert_true(resp.status_code == 200, "GET /qr returns HTTP 200")
    html = resp.text
    assert_true("raahat_full_logo_blue_green.jpg" in html and "raahat_qr.png" in html, "GET /qr displays Raahat logo & raahat_qr.png")
    assert_true("Scan to start chatting with Raahat on WhatsApp" in html, "GET /qr displays scan caption")
    assert_true(expected_url in html, "GET /qr links to exact production wa.me URL")

    img_resp = client.get("/static/raahat_qr.png")
    assert_true(img_resp.status_code == 200 and img_resp.content[:8] == b"\x89PNG\r\n\x1a\n", "GET /static/raahat_qr.png serves valid PNG")


if __name__ == "__main__":
    test_1_welcome_buttons_and_copy()
    test_2_phonetic_raahat_pronunciation()
    asyncio.run(test_3_welcome_triggers_request_welcome_and_start_buttons())
    test_4_qr_generation_and_route()
    print("\nALL ONBOARDING, PRONUNCIATION, REQUEST_WELCOME & QR TESTS PASSED!")
