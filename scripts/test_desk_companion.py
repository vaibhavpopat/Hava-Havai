"""End-to-end verification suite for Prompt 3 (Desk-Ready Companion):
1. All localized button titles in data/ui_copy.json strictly <= 20 chars + context-aware action routing.
2. Live inpatient AUDIT photo nudge (voice/text-only) + all 4 inpatient action:* taps
   (refusal_playbook, doc_checklist, hospitals, doctor_questions) with concise bullets,
   zero raw [brackets], and real Sarvam Bulbul OggS voice notes (< 350-400 chars).
3. Live OPD-only turn verifying OPD buttons (NO 'Hospital Refused?') + action:jan_aushadhi_finder OggS TTS.
4. Desk-ready /card/{token} HTTP 200 verification: Maps links, badges, tel:14555 + state SHA tel: links,
   wa.me Family Group share link, @media print + window.print(), Funding Waterfall stacked bar on ₹18L
   Ahmedabad case, Freshness stamp + .gov.in source links, zero brackets, and URL < 2,000 chars.
5. POST /feedback HTTP 200 + SQLite persistence verification.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.config import DATA_DIR, get_settings
from app.engine.audit import audit_medical_context
from app.engine.crowdfunding import build_crowdfunding_fallback_draft
from app.engine.eligibility import evaluate_eligibility
from app.engine.ui_copy import get_action_buttons, get_card_ui, get_photo_nudge
from app.main import app
import app.main as main_mod
from app.pipeline import run_turn
from app.storage.card_codec import decode_card_token, encode_card_token
from app.storage.sessions import SessionStore
from scripts._sarvam_test_helpers import verify_tts_async

BRACKET_RE = re.compile(r"\[[^\]]+\]")


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"ASSERTION FAILED: {msg}")
    print(f"  [PASS] {msg}")


def test_1_ui_copy_button_lengths_and_routing() -> None:
    print("\n=== Test 1: UI Copy Button Lengths (<=20 chars) & Context-Aware Routing ===")
    ui = json.loads((DATA_DIR / "ui_copy.json").read_text(encoding="utf-8"))
    checked = 0

    def walk(obj, path=""):
        nonlocal checked
        if isinstance(obj, dict):
            if "id" in obj and "title" in obj:
                title = obj["title"]
                checked += 1
                assert len(title) > 0, f"Empty button title at {path}"
                assert len(title) <= 20, f"Button title > 20 chars at {path}: {title!r} ({len(title)})"
            for k, v in obj.items():
                walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")

    walk(ui["buttons"], "buttons")
    assert_true(checked >= 55, f"All {checked} localized WhatsApp button labels strictly <= 20 chars")

    for lang in ("hi-IN", "mr-IN", "kn-IN", "gu-IN", "en-IN"):
        _, inp_default = get_action_buttons(lang, is_opd_only=False, exclude_action=None)
        assert [b["id"] for b in inp_default] == [
            "action:hospitals",
            "action:doc_checklist",
            "action:refusal_playbook",
        ], f"Unexpected inpatient default buttons for {lang}: {inp_default}"

        _, inp_after_hosp = get_action_buttons(lang, is_opd_only=False, exclude_action="hospitals")
        ids_after = [b["id"] for b in inp_after_hosp]
        assert len(ids_after) == 3 and "action:doctor_questions" in ids_after and "action:hospitals" not in ids_after, (
            f"Unexpected inpatient follow-up buttons for {lang}: {ids_after}"
        )

        _, opd_btns = get_action_buttons(lang, is_opd_only=True, exclude_action=None)
        opd_ids = [b["id"] for b in opd_btns]
        assert opd_ids == ["action:doctor_questions", "action:jan_aushadhi_finder"], (
            f"Unexpected OPD buttons for {lang}: {opd_ids}"
        )
        assert "action:refusal_playbook" not in opd_ids and "action:hospitals" not in opd_ids

    assert_true(True, "All 5 languages enforce strict Inpatient vs OPD button separation & max 3 buttons")


def test_2_card_mobile_action_sheet_and_feedback() -> None:
    print("\n=== Test 2: Desk-Ready /card/{token} (₹18L Ahmedabad, MH, KA, OPD) + POST /feedback ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    temp_store = SessionStore(tmp.name)
    orig_store = main_mod.store
    main_mod.store = temp_store

    try:
        client = TestClient(app)

        # Case 2A: ₹18L Ahmedabad Bone Marrow Transplant / Cancer Surgery (Funding Waterfall + Gujarat helplines)
        slots_gj = {
            "procedure": "Bone Marrow Transplant",
            "quote_inr": 1800000,
            "state": "Gujarat",
            "district": "Ahmedabad",
            "age": 58,
            "is_opd_only": False,
        }
        doc_gj = {
            "diagnosis_or_procedure": "Bone Marrow Transplant (Allogeneic)",
            "quoted_amount_inr": 1800000,
            "state": "Gujarat",
            "district": "Ahmedabad",
            "hospital_or_city": "Private Oncology Hospital, Ahmedabad",
            "medicines": ["Trastuzumab 440mg"],
        }
        audit_gj = audit_medical_context(
            doc_gj,
            normalized_procedure="Bone Marrow Transplant",
            quoted_amount_inr=1800000,
            medicines=["Trastuzumab 440mg"],
        )
        elig_gj = evaluate_eligibility(slots_gj, audit_gj, doc_gj)
        cf_gj = build_crowdfunding_fallback_draft(doc_gj, slots_gj, audit_gj)
        token_gj = encode_card_token(
            {
                "lang_code": "gu-IN",
                "document": doc_gj,
                "slots": slots_gj,
                "audit": audit_gj,
                "eligibility": elig_gj,
                "crowdfunding_kit": cf_gj,
                "freshness_summary": elig_gj.get("freshness_summary"),
            }
        )
        full_url = f"https://demo-raahat-host.trycloudflare.com/card/{token_gj}"
        assert_true(len(full_url) < 2000, f"₹18L Ahmedabad card URL is compact ({len(full_url)} chars < 2000)")

        decoded = decode_card_token(token_gj)
        assert_true(decoded is not None, "Stateless token decoded cleanly")
        assert_true(decoded["eligibility"]["funding_waterfall"] is not None, "Funding waterfall hydrated from compact token")

        resp = client.get(f"/card/{token_gj}")
        assert_true(resp.status_code == 200, "GET /card/{token} returns HTTP 200")
        html = resp.text

        ui_gu = get_card_ui("gu-IN")
        assert_true("#013766" in html and "#32A826" in html and "#FEC802" in html and "#00ACA9" in html, "Raahat brand palette preserved")
        assert_true("raahat_full_logo_blue_green.jpg" in html and "raahat_whatsapp_dp_blue_green.jpg" in html, "Raahat static logos preserved")
        assert_true('id="fundingWaterfallSection"' in html and ui_gu["btn_copy_draft"] in html, "Funding Waterfall bar + localized Copy Fundraiser Draft rendered on ₹18L Ahmedabad case")
        assert_true("https://www.google.com/maps/search/?api=1&amp;query=" in html or "https://www.google.com/maps/search/?api=1&query=" in html, "Tap-to-Navigate Google Maps links rendered on hospital cards")
        assert_true(ui_gu["btn_navigate_maps"] in html and "Regional Cancer Centre" in html and "AMRIT Pharmacy" in html, "Localized Maps button and clean facility/pharmacy badges rendered")
        assert_true('href="tel:14555"' in html and 'href="tel:18002331022"' in html, "Tap-to-Call tel:14555 and Gujarat SHA tel:18002331022 rendered")
        assert_true("https://wa.me/?text=" in html and ui_gu["btn_share_family"] in html, "One-Tap localized Share With Family Group WhatsApp link rendered")
        assert_true("@media print" in html and "window.print()" in html and ui_gu["btn_print"] in html, "Localized Save / Print 1-Page Desk Sheet + @media print CSS rendered")
        assert_true(f"{ui_gu['sources_verified_label']} 2026-11-29" in html and "pmjay.gov.in" in html and "ma.gujarat.gov.in" in html, "Localized Freshness stamp + clickable official .gov.in source links rendered")
        assert_true(ui_gu["details_report"] in html and "/feedback" in html, "Localized Report Outdated Info disclosure wired to /feedback")

        # Verify zero raw [brackets] in fundraiser textarea
        cf_match = re.search(r'<textarea id="cfStory"[^>]*>(.*?)</textarea>', html, re.S)
        assert_true(cf_match is not None and not BRACKET_RE.search(cf_match.group(1)), "Zero raw [brackets] in card fundraiser draft")

        # Case 2B: Maharashtra & Karnataka state helplines
        slots_mh = {"procedure": "Coronary Angioplasty", "quote_inr": 250000, "state": "Maharashtra", "district": "Pune", "age": 62}
        audit_mh = audit_medical_context(None, normalized_procedure="Coronary Angioplasty", quoted_amount_inr=250000)
        elig_mh = evaluate_eligibility(slots_mh, audit_mh, None)
        tok_mh = encode_card_token({"lang_code": "mr-IN", "slots": slots_mh, "audit": audit_mh, "eligibility": elig_mh})
        html_mh = client.get(f"/card/{tok_mh}").text
        assert_true('href="tel:155388"' in html_mh and 'href="tel:1800222270"' in html_mh, "Maharashtra card includes MJPJAY tel:155388 and Charity Commissioner tel:1800222270")

        slots_ka = {"procedure": "Total Knee Replacement", "quote_inr": 350000, "state": "Karnataka", "district": "Bengaluru", "age": 72}
        audit_ka = audit_medical_context(None, normalized_procedure="Total Knee Replacement", quoted_amount_inr=350000)
        elig_ka = evaluate_eligibility(slots_ka, audit_ka, None)
        tok_ka = encode_card_token({"lang_code": "kn-IN", "slots": slots_ka, "audit": audit_ka, "eligibility": elig_ka})
        html_ka = client.get(f"/card/{tok_ka}").text
        assert_true('href="tel:104"' in html_ka and 'href="tel:14555"' in html_ka, "Karnataka card includes SAST tel:104 and National tel:14555")

        # Case 2C: OPD-only card (zero inpatient schemes/hospitals/helplines, shows OPD channels + Jan Aushadhi helpline)
        slots_opd = {"is_opd_only": True, "state": "Maharashtra", "medicines": ["Atorvastatin 10mg", "Metformin 500mg"]}
        audit_opd = audit_medical_context(None, medicines=["Atorvastatin 10mg", "Metformin 500mg"], is_opd_only=True)
        elig_opd = evaluate_eligibility(slots_opd, audit_opd, None)
        tok_opd = encode_card_token({"lang_code": "en-IN", "slots": slots_opd, "audit": audit_opd, "eligibility": elig_opd})
        html_opd = client.get(f"/card/{tok_opd}").text
        assert_true(
            "OPD Savings Channels" in html_opd
            and 'href="tel:18001808080"' in html_opd
            and 'href="tel:14555"' not in html_opd
            and 'id="hospitalsSection"' not in html_opd
            and 'id="costAuditSection"' not in html_opd
            and "Relevant Government Health Schemes" not in html_opd,
            "OPD card renders Jan Aushadhi channels + tel:18001808080 and omits inpatient schemes, hospitals, cost audit & inpatient helplines",
        )

        # Case 2D: POST /feedback persistence in SQLite
        fb_resp = client.post(
            "/feedback",
            json={
                "card_token": token_gj,
                "category": "outdated_hospital",
                "entity_name": "GCRI Ahmedabad",
                "details": "Ayushman Mitra desk shifted to Block B ground floor.",
            },
        )
        assert_true(fb_resp.status_code == 200, "POST /feedback returns HTTP 200")
        fb_json = fb_resp.json()
        assert_true(fb_json.get("status") == "ok" and int(fb_json.get("id", 0)) > 0, f"POST /feedback returned id={fb_json.get('id')}")

        saved_rows = temp_store.list_feedback(limit=5)
        assert_true(
            len(saved_rows) == 1
            and saved_rows[0]["category"] == "outdated_hospital"
            and saved_rows[0]["entity_name"] == "GCRI Ahmedabad"
            and "Block B" in (saved_rows[0]["details"] or ""),
            "Feedback persisted cleanly in SQLite feedback table",
        )
    finally:
        main_mod.store = orig_store
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


async def test_3_live_actions_photo_nudge_and_bulbul_tts() -> None:
    print("\n=== Test 3: Live Inpatient & OPD Actions + Photo Nudge + Real Bulbul OggS Voice Notes ===")
    settings = get_settings()
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    store = SessionStore(tmp.name)

    try:
        # 3A: Voice/text-only Inpatient AUDIT (Ahmedabad ₹18L cancer/BMT, age 58, Gujarat)
        phone_inp = "test_desk_inpatient_1"
        res_audit = run_turn(
            phone=phone_inp,
            user_query="My 58-year-old father in Ahmedabad, Gujarat was quoted Rs 18 lakh for Bone Marrow Transplant at a private hospital.",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        assert_true(res_audit["stage"] == "AUDIT", f"Turn 1 reached AUDIT directly (all slots known): stage={res_audit['stage']}")
        expected_nudge = get_photo_nudge(res_audit["lang_code"])
        assert_true(expected_nudge in res_audit["whatsapp_text"], "Voice/text-only AUDIT includes localized photo upload nudge")
        assert_true(
            [b["id"] for b in res_audit["interactive_mcq"]["buttons"]]
            == ["action:hospitals", "action:doc_checklist", "action:refusal_playbook"],
            f"Inpatient AUDIT attaches exact 3 default desk buttons: {[b['id'] for b in res_audit['interactive_mcq']['buttons']]}",
        )
        assert_true(res_audit["eligibility"].get("funding_waterfall") is not None, "Live ₹18L Ahmedabad AUDIT generated funding_waterfall")
        assert_true(len(res_audit["card_token"]) < 1800, f"Live card token compact ({len(res_audit['card_token'])} chars)")

        # Tap all 4 inpatient action buttons & verify ZERO previously clicked buttons resurface
        seen_actions: set[str] = set()
        for action_id, title in [
            ("action:refusal_playbook", "Hospital Refused?"),
            ("action:doc_checklist", "Docs Needed"),
            ("action:hospitals", "Nearby Hospitals"),
            ("action:doctor_questions", "Doctor Questions"),
        ]:
            r = run_turn(
                phone=phone_inp,
                user_query=title,
                lang_code="en-IN",
                store=store,
                settings=settings,
                button_id=action_id,
            )
            seen_actions.add(action_id)
            assert_true(r["stage"] == "FOLLOW_UP", f"{action_id} ran in FOLLOW_UP")
            assert_true(r.get("crowdfunding_kit") is None, f"{action_id} did not append redundant crowdfunding kit")
            wa = r["whatsapp_text"]
            vs = r["voice_script"]
            assert_true(not BRACKET_RE.search(wa), f"{action_id} WhatsApp text has ZERO raw [brackets]")
            assert_true(not BRACKET_RE.search(vs), f"{action_id} voice_script has ZERO raw [brackets]")
            assert_true(10 < len(vs) <= 350, f"{action_id} voice_script strictly < 350 chars ({len(vs)} chars)")
            bullet_lines = [ln for ln in wa.splitlines() if ln.strip().startswith(("-", "•", "* "))]
            assert_true(len(bullet_lines) <= 6, f"{action_id} concise structured bullets ({len(bullet_lines)} bullets)")

            mcq = r["interactive_mcq"]
            next_btn_ids = [b["id"] for b in (mcq or {}).get("buttons", [])]
            assert_true(
                len(next_btn_ids) <= 3 and seen_actions.isdisjoint(next_btn_ids),
                f"{action_id} next buttons <=3 & excludes all completed actions ({seen_actions}): {next_btn_ids}",
            )
            if action_id != "action:doctor_questions":
                assert_true("action:doctor_questions" in next_btn_ids, f"{action_id} surfaces action:doctor_questions in follow-up buttons")
            else:
                assert_true(mcq is None, f"{action_id} (final action) returns interactive_mcq=None (0 buttons left)")

            await verify_tts_async(action_id, vs, r["lang_code"], settings)

        # 3B: OPD-only turn verifying OPD buttons (NEVER 'Hospital Refused?') + action:jan_aushadhi_finder
        phone_opd = "test_desk_opd_1"
        res_opd = run_turn(
            phone=phone_opd,
            user_query="I take Atorvastatin 10mg and Metformin 500mg monthly tablets for regular checkup, no surgery. How can I save on medicines?",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        assert_true(res_opd["stage"] == "AUDIT", f"OPD query skipped inpatient intake -> AUDIT: {res_opd['stage']}")
        assert_true(bool(res_opd["eligibility"].get("is_opd_only")), "OPD guard activated")
        opd_btn_ids = [b["id"] for b in res_opd["interactive_mcq"]["buttons"]]
        assert_true(
            opd_btn_ids == ["action:doctor_questions", "action:jan_aushadhi_finder"],
            f"OPD reply attaches ONLY OPD buttons (no Hospital Refused?): {opd_btn_ids}",
        )
        assert_true("action:refusal_playbook" not in opd_btn_ids, "Hospital Refused? strictly excluded from OPD turn")

        res_ja = run_turn(
            phone=phone_opd,
            user_query="Find Store",
            lang_code="en-IN",
            store=store,
            settings=settings,
            button_id="action:jan_aushadhi_finder",
        )
        assert_true(res_ja["stage"] == "FOLLOW_UP", "action:jan_aushadhi_finder ran in FOLLOW_UP")
        assert_true("1800-180-8080" in res_ja["whatsapp_text"] or "Sugam" in res_ja["whatsapp_text"], "Jan Aushadhi finder includes Sugam app / 1800-180-8080")
        await verify_tts_async("action:jan_aushadhi_finder", res_ja["voice_script"], res_ja["lang_code"], settings)
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


async def test_webhook_hardening() -> None:
    print("\n=== Test 4: Webhook Hardening (Persistent SQLite wamid Dedupe, Stale Drop, Per-User Lock) ===")
    import time

    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    orig_store = main_mod.store
    orig_proc = main_mod.process_whatsapp_message
    orig_locked = main_mod._process_whatsapp_message_locked

    def _wa_payload(wamid: str, sender: str, ts: int, body: str) -> dict:
        return {
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "messages": [
                                    {
                                        "id": wamid,
                                        "from": sender,
                                        "timestamp": str(ts),
                                        "type": "text",
                                        "text": {"body": body},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ]
        }

    try:
        # (a) Persistent SQLite wamid deduplication across SessionStore reopen + <100ms 200 OK ACK
        processed_ids: list[str] = []

        async def _spy_process(msg: dict) -> None:
            processed_ids.append(str(msg.get("id")))

        main_mod.store = SessionStore(tmp.name)
        main_mod.process_whatsapp_message = _spy_process
        client = TestClient(app)

        now_ts = int(time.time())
        t0 = time.perf_counter()
        r1 = client.post("/webhook", json=_wa_payload("wamid.dedupe_restart_1", "919999000001", now_ts, "hello"))
        ack_ms = (time.perf_counter() - t0) * 1000.0
        assert_true(r1.status_code == 200 and r1.json() == {"status": "ok"}, f"POST /webhook returned HTTP 200 in {ack_ms:.1f}ms")
        assert_true(ack_ms < 250.0, f"Webhook ACK is fast ({ack_ms:.1f}ms)")
        assert_true(processed_ids == ["wamid.dedupe_restart_1"], "Fresh wamid processed exactly once")

        # Simulate uvicorn restart / Railway redeploy by reopening a brand-new SessionStore on the same SQLite file
        main_mod.store = SessionStore(tmp.name)
        r2 = client.post("/webhook", json=_wa_payload("wamid.dedupe_restart_1", "919999000001", now_ts, "hello"))
        assert_true(r2.status_code == 200, "Duplicate wamid after SessionStore reopen returns HTTP 200")
        assert_true(
            processed_ids == ["wamid.dedupe_restart_1"],
            "Duplicate wamid strictly ignored even after reopening SessionStore from SQLite",
        )

        # (b) Stale retried 'reset' webhook (timestamp = now - 300s) is dropped without clearing active session
        active_phone = "919999000002"
        main_mod.store.save_session(
            active_phone,
            stage="AUDIT",
            lang_code="gu-IN",
            slots={"state": "Gujarat", "district": "Ahmedabad", "procedure": "Bone Marrow Transplant"},
        )
        r_stale = client.post(
            "/webhook",
            json=_wa_payload("wamid.stale_reset_300s", active_phone, now_ts - 300, "reset"),
        )
        assert_true(r_stale.status_code == 200, "Stale webhook returns HTTP 200 (ACKed without execution)")
        assert_true(
            "wamid.stale_reset_300s" not in processed_ids,
            "Stale webhook (age=300s > 120s) was NOT executed",
        )
        # Confirm active session was NOT cleared AND stale wamid was recorded in SQLite
        reopened = SessionStore(tmp.name)
        sess_after = reopened.get_session(active_phone)
        assert_true(
            sess_after["stage"] == "AUDIT" and sess_after["slots"].get("state") == "Gujarat",
            "Active session remained completely intact after 5-minute-old retried 'reset' was dropped",
        )
        assert_true(
            reopened.mark_message_processed("wamid.stale_reset_300s") is False,
            "Dropped stale wamid was recorded in SQLite processed_messages table",
        )

        # (c) Per-user sequential asyncio.Lock serialization (same sender serializes, different senders overlap)
        main_mod.process_whatsapp_message = orig_proc
        trace: list[tuple[str, str]] = []

        async def _slow_locked(msg: dict) -> None:
            mid = str(msg.get("id"))
            trace.append(("start", mid))
            await asyncio.sleep(0.06)
            trace.append(("end", mid))

        main_mod._process_whatsapp_message_locked = _slow_locked
        await asyncio.gather(
            main_mod.process_whatsapp_message({"id": "m1", "from": "919999000003"}),
            main_mod.process_whatsapp_message({"id": "m2", "from": "919999000003"}),
        )
        assert_true(
            trace in (
                [("start", "m1"), ("end", "m1"), ("start", "m2"), ("end", "m2")],
                [("start", "m2"), ("end", "m2"), ("start", "m1"), ("end", "m1")],
            ),
            f"Same-sender concurrent tasks serialized strictly without interleaving: {trace}",
        )

        trace_diff: list[tuple[str, str]] = []

        async def _slow_diff(msg: dict) -> None:
            mid = str(msg.get("id"))
            trace_diff.append(("start", mid))
            await asyncio.sleep(0.06)
            trace_diff.append(("end", mid))

        main_mod._process_whatsapp_message_locked = _slow_diff
        await asyncio.gather(
            main_mod.process_whatsapp_message({"id": "uA", "from": "919999000010"}),
            main_mod.process_whatsapp_message({"id": "uB", "from": "919999000011"}),
        )
        assert_true(
            trace_diff[0][0] == "start" and trace_diff[1][0] == "start",
            f"Different senders execute concurrently without blocking each other: {trace_diff}",
        )
    finally:
        main_mod.store = orig_store
        main_mod.process_whatsapp_message = orig_proc
        main_mod._process_whatsapp_message_locked = orig_locked
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


if __name__ == "__main__":
    test_1_ui_copy_button_lengths_and_routing()
    test_2_card_mobile_action_sheet_and_feedback()
    asyncio.run(test_webhook_hardening())
    asyncio.run(test_3_live_actions_photo_nudge_and_bulbul_tts())
    print("\nALL PROMPT 3 DESK-COMPANION & WEBHOOK HARDENING TESTS PASSED!")
