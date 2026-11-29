"""Automated regression suite for:
1. True 'Nearby Hospitals' via WhatsApp location_request_message, inbound GPS (lat, lng),
   Haversine distance sorting, >50 km honest taluka fallback, and 6-digit PIN code resolution.
2. Full-Session Context Tracking & Zero Repeated Follow-Up Buttons (completed_actions,
   covered_topics, 20-message history retention, and reset cleanup).

Runs with USE_LIVE_SARVAM=false by default so zero Sarvam credits are consumed.
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.main as main_mod  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.engine.eligibility import (  # noqa: E402
    HOSPITALS_DB,
    evaluate_eligibility,
    find_empanelled_hospitals,
    haversine_km,
    infer_location_from_coords,
    resolve_indian_pincode,
)
from app.engine.ui_copy import get_action_buttons, get_location_request_copy  # noqa: E402
from app.pipeline import run_turn  # noqa: E402
from app.storage.sessions import SessionStore  # noqa: E402
from scripts._sarvam_test_helpers import verify_tts_async  # noqa: E402


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")
    print(f"  [PASS] {msg}")


def test_1_deterministic_haversine_pin_and_ui_copy() -> None:
    print("\n=== Test 1: Deterministic Coordinates, Haversine Sorting, >50 km Honesty, PIN & UI Copy ===")

    hospitals = HOSPITALS_DB.get("hospitals") or []
    assert_true(len(hospitals) == 50, f"All 50 facilities loaded from hospitals.json (got {len(hospitals)})")
    for h in hospitals:
        assert_true(
            isinstance(h.get("lat"), (int, float)) and isinstance(h.get("lng"), (int, float)),
            f"Valid numeric lat/lng for {h['id']}",
        ) if False else None
    all_valid_coords = all(
        isinstance(h.get("lat"), (int, float))
        and isinstance(h.get("lng"), (int, float))
        and 6.0 <= float(h["lat"]) <= 38.0
        and 68.0 <= float(h["lng"]) <= 98.0
        for h in hospitals
    )
    assert_true(all_valid_coords, "All 50 hospitals have valid India WGS84 lat/lng floats")

    # Pune GPS (18.5204, 73.8567) -> Pune hospitals sorted strictly ascending by Haversine km
    pune_lat, pune_lng = 18.5204, 73.8567
    pune_hosp = find_empanelled_hospitals(
        state="Maharashtra",
        district=None,
        specialty=None,
        limit=4,
        lat=pune_lat,
        lng=pune_lng,
    )
    assert_true(len(pune_hosp) >= 3, f"Pune GPS matched {len(pune_hosp)} nearby hospitals")
    assert_true(
        all(h["district"] == "Pune" for h in pune_hosp),
        f"Pune GPS returned exclusively Pune hospitals: {[h['name'] for h in pune_hosp]}",
    )
    dists = [h["distance_km"] for h in pune_hosp]
    assert_true(
        dists == sorted(dists) and all(d < 20.0 for d in dists),
        f"Pune hospitals strictly sorted by Haversine km: {[(h['name'], h['distance_display']) for h in pune_hosp]}",
    )
    assert_true(
        all(h.get("beyond_50km") is False and str(h.get("distance_display", "")).endswith("km") for h in pune_hosp),
        "All Pune hospitals carry distance_display (~X.X km) and beyond_50km=False",
    )

    # Kolhapur GPS (16.7050, 74.2433) -> closest catalog hub is >50 km away (honest beyond_50km flag)
    kolhapur_lat, kolhapur_lng = 16.7050, 74.2433
    loc_kolhapur = infer_location_from_coords(kolhapur_lat, kolhapur_lng)
    assert_true(
        loc_kolhapur["beyond_50km"] is True and loc_kolhapur["nearest_km"] > 50.0,
        f"Kolhapur GPS honestly flagged beyond_50km=True (nearest={loc_kolhapur['nearest_km']} km)",
    )
    elig_kolhapur = evaluate_eligibility(
        {"state": "Maharashtra", "age": 60, "lat": kolhapur_lat, "lng": kolhapur_lng},
        {"matched_procedure": None, "quoted_amount_inr": 150000, "is_opd_only": False},
        None,
    )
    assert_true(
        elig_kolhapur.get("nearest_hospital_beyond_50km") is True
        and (elig_kolhapur.get("nearest_hospital_km") or 0) > 50.0,
        f"evaluate_eligibility propagates nearest_hospital_beyond_50km=True ({elig_kolhapur.get('nearest_hospital_km')} km)",
    )

    # PIN code 580021 -> Karnataka, Hubli-Dharwad
    pin_state, pin_dist = resolve_indian_pincode("580021")
    assert_true(
        pin_state == "Karnataka" and pin_dist == "Hubli-Dharwad",
        f"PIN 580021 deterministically resolved -> ({pin_state}, {pin_dist})",
    )
    hubli_hosp = find_empanelled_hospitals(state=pin_state, district=pin_dist, limit=3)
    assert_true(
        len(hubli_hosp) >= 2 and all(h["district"] == "Hubli-Dharwad" for h in hubli_hosp),
        f"Hubli-Dharwad PIN resolved to Hubli hospitals: {[h['name'] for h in hubli_hosp]}",
    )

    # 5-language location_request copy check
    for lang in ("en-IN", "hi-IN", "mr-IN", "kn-IN", "gu-IN"):
        copy = get_location_request_copy(lang)
        assert_true(
            bool(copy["whatsapp_text"]) and 20 < len(copy["voice_script"]) <= 270,
            f"location_request copy ready for {lang} (voice={len(copy['voice_script'])} chars)",
        )

    # Action button exhaustive filtering check
    _, b0 = get_action_buttons("en-IN", completed_actions=[])
    assert_true(
        [b["id"] for b in b0] == ["action:hospitals", "action:doc_checklist", "action:refusal_playbook"],
        f"Default inpatient buttons intact: {[b['id'] for b in b0]}",
    )
    _, b1 = get_action_buttons("en-IN", completed_actions=["action:hospitals"])
    assert_true(
        [b["id"] for b in b1] == ["action:doctor_questions", "action:doc_checklist", "action:refusal_playbook"],
        f"After hospitals: {[b['id'] for b in b1]}",
    )
    _, b2 = get_action_buttons("en-IN", completed_actions=["action:hospitals", "action:doc_checklist"])
    assert_true(
        [b["id"] for b in b2] == ["action:doctor_questions", "action:refusal_playbook"],
        f"After hospitals+docs: {[b['id'] for b in b2]}",
    )
    _, b3 = get_action_buttons(
        "en-IN",
        completed_actions=["action:hospitals", "action:doc_checklist", "action:refusal_playbook"],
    )
    assert_true([b["id"] for b in b3] == ["action:doctor_questions"], f"After 3 taps: {[b['id'] for b in b3]}")
    _, b4 = get_action_buttons(
        "en-IN",
        completed_actions=[
            "action:hospitals",
            "action:doc_checklist",
            "action:refusal_playbook",
            "action:doctor_questions",
        ],
    )
    assert_true(b4 == [], f"After all 4 inpatient taps -> 0 buttons: {b4}")

    # Sanity check haversine_km directly
    d_pune_mum = haversine_km(18.5204, 73.8567, 19.0760, 72.8777)
    assert_true(110.0 <= d_pune_mum <= 130.0, f"Haversine Pune->Mumbai accurate ({d_pune_mum:.1f} km)")


async def test_2_ask_once_location_gps_and_pin_flows() -> None:
    print("\n=== Test 2: Ask-Once Location Request + Pune GPS + Hubli PIN 580021 + >50 km Kolhapur ===")
    settings = get_settings()
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    store = SessionStore(tmp.name)

    orig_store = main_mod.store
    orig_loc_req = main_mod.wa_send_location_request
    orig_tts = main_mod.sarvam_tts
    orig_voice = main_mod.wa_send_voice_note
    orig_text = main_mod.wa_send_text
    orig_btns = main_mod.wa_send_interactive_buttons
    orig_typing = main_mod.wa_mark_read_and_typing

    try:
        # 2A: Maharashtra user (NO district, NO PIN, NO GPS) taps action:hospitals -> location_request_message!
        phone_mh = "test_loc_mh_pune"
        r1 = run_turn(
            phone=phone_mh,
            user_query="My 66-year-old father in Maharashtra was quoted Rs 2.5 lakh for angioplasty.",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        assert_true(r1["stage"] == "AUDIT", f"MH Turn 1 reached AUDIT (state+age known): stage={r1['stage']}")
        assert_true(
            not r1["slots"].get("district") and not r1["slots"].get("pincode") and r1["slots"].get("lat") is None,
            f"MH Turn 1 has state='Maharashtra' with no district/PIN/GPS yet: slots={r1['slots']}",
        )

        r2 = run_turn(
            phone=phone_mh,
            user_query="Nearby Hospitals",
            lang_code="en-IN",
            store=store,
            settings=settings,
            button_id="action:hospitals",
        )
        assert_true(
            r2["response_mode"] == "location_request",
            f"action:hospitals without city/PIN/GPS triggered location_request: mode={r2['response_mode']}",
        )
        assert_true(
            r2["pending_action"] == "hospitals" and store.get_session(phone_mh)["pending_action"] == "hospitals",
            "pending_action='hospitals' persisted in SQLite",
        )
        assert_true(
            bool((r2.get("location_request") or {}).get("body")),
            "location_request payload carries localized body text",
        )
        assert_true(
            r2["interactive_mcq"] is None and "action:hospitals" not in r2["completed_actions"],
            "location_request does NOT prematurely mark action:hospitals completed or send extra MCQ",
        )
        await verify_tts_async("location_request_en", r2["voice_script"], r2["lang_code"], settings)

        # Verify _send_reply_bundle dispatches Meta's wa_send_location_request!
        mock_loc = AsyncMock()
        main_mod.wa_send_location_request = mock_loc
        main_mod.sarvam_tts = AsyncMock(return_value=b"OggS_mock")
        main_mod.wa_send_voice_note = AsyncMock()
        main_mod.wa_send_text = AsyncMock()
        main_mod.wa_send_interactive_buttons = AsyncMock()
        main_mod.wa_mark_read_and_typing = AsyncMock()

        await main_mod._send_reply_bundle(phone_mh, r2, settings_obj=settings)
        assert_true(
            mock_loc.await_count == 1 and mock_loc.await_args.args[1] == r2["location_request"]["body"],
            "_send_reply_bundle called wa_send_location_request with exact localized body",
        )
        assert_true(
            main_mod.wa_send_text.await_count == 0,
            "_send_reply_bundle did NOT send duplicate plain text alongside location_request_message",
        )

        # 2B: User sends Pune GPS (18.5204, 73.8567) via WhatsApp inbound `location` webhook message!
        main_mod.store = store
        mock_text = AsyncMock()
        mock_btns = AsyncMock()
        main_mod.wa_send_text = mock_text
        main_mod.wa_send_interactive_buttons = mock_btns

        await main_mod.process_whatsapp_message(
            {
                "id": "wamid.test_pune_gps_1",
                "from": phone_mh,
                "type": "location",
                "location": {
                    "latitude": 18.5204,
                    "longitude": 73.8567,
                    "name": "Shivajinagar",
                    "address": "Pune, Maharashtra",
                },
            }
        )
        sess_after_gps = store.get_session(phone_mh)
        assert_true(
            sess_after_gps["pending_action"] is None,
            "Inbound Pune GPS cleared pending_action to None",
        )
        assert_true(
            abs((sess_after_gps["slots"].get("lat") or 0) - 18.5204) < 1e-4
            and abs((sess_after_gps["slots"].get("lng") or 0) - 73.8567) < 1e-4
            and sess_after_gps["slots"].get("district") == "Pune",
            f"SQLite persisted Pune GPS + district: lat={sess_after_gps['slots'].get('lat')}, district={sess_after_gps['slots'].get('district')}",
        )
        nearby_after_gps = (sess_after_gps.get("eligibility_result") or {}).get("nearby_hospitals") or []
        assert_true(
            len(nearby_after_gps) >= 2 and all(h["district"] == "Pune" for h in nearby_after_gps),
            f"Inbound Pune GPS resolved Pune hospitals: {[(h['name'], h.get('distance_display')) for h in nearby_after_gps]}",
        )
        gps_dists = [h["distance_km"] for h in nearby_after_gps]
        assert_true(gps_dists == sorted(gps_dists), f"Nearby hospitals sorted ascending by km: {gps_dists}")
        assert_true(
            "action:hospitals" in sess_after_gps["completed_actions"],
            f"action:hospitals recorded in completed_actions: {sess_after_gps['completed_actions']}",
        )
        assert_true(mock_text.await_count == 1, "Webhook delivered Pune hospital reply via wa_send_text")
        sent_pune_text = mock_text.await_args.args[1]
        assert_true(
            "km" in sent_pune_text.lower() and any(k in sent_pune_text.lower() for k in ("kem", "sassoon", "deenanath", "pune")),
            f"Pune WhatsApp reply includes Pune hospitals + km distance: {sent_pune_text[:180]!r}",
        )

        # 2C: Karnataka user (NO district/PIN/GPS) taps action:hospitals -> replies with 6-digit PIN 580021
        phone_ka = "test_loc_ka_pin"
        ka1 = run_turn(
            phone=phone_ka,
            user_query="My 62-year-old mother in Karnataka needs knee replacement, quoted Rs 2.2 lakh.",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        assert_true(ka1["stage"] == "AUDIT", f"KA Turn 1 reached AUDIT: stage={ka1['stage']}")
        ka2 = run_turn(
            phone=phone_ka,
            user_query="Nearby Hospitals",
            lang_code="en-IN",
            store=store,
            settings=settings,
            button_id="action:hospitals",
        )
        assert_true(ka2["response_mode"] == "location_request" and ka2["pending_action"] == "hospitals", "KA action:hospitals asked for location once")

        ka3 = run_turn(
            phone=phone_ka,
            user_query="580021",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        assert_true(
            ka3["response_mode"] == "action_followup"
            and ka3["action"] == "hospitals"
            and ka3["pending_action"] is None,
            f"PIN 580021 immediately fulfilled pending action:hospitals (pending_action={ka3['pending_action']})",
        )
        assert_true(
            ka3["slots"].get("pincode") == "580021" and ka3["slots"].get("district") == "Hubli-Dharwad",
            f"PIN 580021 persisted pincode + Hubli-Dharwad: {ka3['slots']}",
        )
        ka_hosp = (ka3.get("eligibility") or {}).get("nearby_hospitals") or []
        assert_true(
            len(ka_hosp) >= 2 and all(h["district"] == "Hubli-Dharwad" for h in ka_hosp),
            f"PIN 580021 returned Hubli-Dharwad hospitals: {[h['name'] for h in ka_hosp]}",
        )
        assert_true(
            any(k in ka3["whatsapp_text"].lower() for k in ("kims", "sdm", "hubli", "dharwad")),
            f"Hubli reply mentions Hubli/Dharwad hospitals: {ka3['whatsapp_text'][:180]!r}",
        )
        assert_true(
            "action:hospitals" in ka3["completed_actions"]
            and "action:hospitals" not in [b["id"] for b in (ka3["interactive_mcq"] or {}).get("buttons", [])],
            "action:hospitals completed & removed from next buttons",
        )

        # 2D: Kolhapur GPS (>50 km from catalog hubs) -> honest >50 km taluka fallback to hospitals.pmjay.gov.in
        phone_kol = "test_loc_mh_kolhapur"
        run_turn(
            phone=phone_kol,
            user_query="My 59-year-old uncle in Maharashtra needs cataract surgery, quoted Rs 50,000.",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        r_kol_req = run_turn(
            phone=phone_kol,
            user_query="Nearby Hospitals",
            lang_code="en-IN",
            store=store,
            settings=settings,
            button_id="action:hospitals",
        )
        assert_true(r_kol_req["pending_action"] == "hospitals", "Kolhapur user prompted for location")
        r_kol_gps = run_turn(
            phone=phone_kol,
            user_query="Kolhapur, Maharashtra",
            lang_code="en-IN",
            store=store,
            settings=settings,
            lat=16.7050,
            lng=74.2433,
        )
        assert_true(
            r_kol_gps["slots"].get("state") == "Maharashtra",
            f"Kolhapur GPS preserved Maharashtra state without border overwrite: state={r_kol_gps['slots'].get('state')}",
        )
        assert_true(
            r_kol_gps["eligibility"].get("nearest_hospital_beyond_50km") is True,
            "Kolhapur GPS flagged nearest_hospital_beyond_50km=True",
        )
        assert_true(
            "hospitals.pmjay.gov.in" in r_kol_gps["whatsapp_text"].lower() or "14555" in r_kol_gps["whatsapp_text"],
            f"Kolhapur >50 km reply honestly points to hospitals.pmjay.gov.in / 14555: {r_kol_gps['whatsapp_text'][:200]!r}",
        )
    finally:
        main_mod.store = orig_store
        main_mod.wa_send_location_request = orig_loc_req
        main_mod.sarvam_tts = orig_tts
        main_mod.wa_send_voice_note = orig_voice
        main_mod.wa_send_text = orig_text
        main_mod.wa_send_interactive_buttons = orig_btns
        main_mod.wa_mark_read_and_typing = orig_typing
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


async def test_3_full_session_non_repeating_buttons_and_reset() -> None:
    print("\n=== Test 3: Sequential Non-Repeating Follow-Up Buttons + 20-Message History + Reset ===")
    settings = get_settings()
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    store = SessionStore(tmp.name)

    try:
        phone = "test_seq_buttons_1"
        r0 = run_turn(
            phone=phone,
            user_query="My 72-year-old grandfather in Pune, Maharashtra needs angioplasty, quoted Rs 3 lakh.",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        assert_true(r0["stage"] == "AUDIT", f"Turn 1 reached AUDIT directly (Pune, MH, age 72): stage={r0['stage']}")
        assert_true(
            [b["id"] for b in r0["interactive_mcq"]["buttons"]]
            == ["action:hospitals", "action:doc_checklist", "action:refusal_playbook"],
            "Turn 1 AUDIT attaches initial 3 buttons",
        )

        # Tap all 4 actions in sequence: hospitals -> doc_checklist -> refusal_playbook -> doctor_questions
        expected_remaining = [
            ("action:hospitals", "Nearby Hospitals", ["action:doctor_questions", "action:doc_checklist", "action:refusal_playbook"]),
            ("action:doc_checklist", "Docs Needed", ["action:doctor_questions", "action:refusal_playbook"]),
            ("action:refusal_playbook", "Hospital Refused?", ["action:doctor_questions"]),
            ("action:doctor_questions", "Doctor Questions", []),
        ]
        clicked: set[str] = set()
        for act_id, title, expected_btns in expected_remaining:
            res = run_turn(
                phone=phone,
                user_query=title,
                lang_code="en-IN",
                store=store,
                settings=settings,
                button_id=act_id,
            )
            clicked.add(act_id)
            actual_btns = [b["id"] for b in (res["interactive_mcq"] or {}).get("buttons", [])]
            assert_true(
                actual_btns == expected_btns,
                f"After {act_id}: remaining buttons={actual_btns} (expected {expected_btns})",
            )
            assert_true(
                clicked.isdisjoint(actual_btns),
                f"Zero previously tapped buttons resurfaced after {act_id}",
            )
            if not expected_btns:
                assert_true(
                    res["interactive_mcq"] is None,
                    "After final action (doctor_questions), interactive_mcq is strictly None (no follow-up prompt)",
                )

        # Verify SQLite persists 20-message history window and completed_actions / covered_topics
        sess_before_reset = store.get_session(phone)
        assert_true(
            len(sess_before_reset["completed_actions"]) == 4,
            f"All 4 completed_actions persisted in SQLite: {sess_before_reset['completed_actions']}",
        )
        assert_true(
            "cost_audit" in sess_before_reset["covered_topics"]
            and "nearby_hospitals" in sess_before_reset["covered_topics"],
            f"covered_topics persisted in SQLite: {sess_before_reset['covered_topics']}",
        )

        # Verify 20-message history retention directly on SessionStore
        long_hist = [{"role": "user" if i % 2 == 0 else "assistant", "text": f"msg {i}"} for i in range(25)]
        store.save_session(phone, history=long_hist)
        saved_hist = store.get_session(phone)["history"]
        assert_true(
            len(saved_hist) == 20 and saved_hist[0]["text"] == "msg 5" and saved_hist[-1]["text"] == "msg 24",
            f"SessionStore retains exact 20 most recent history messages (got {len(saved_hist)})",
        )

        # Verify reset clears completed_actions, covered_topics, pending_action, lat/lng/pincode
        r_reset = run_turn(
            phone=phone,
            user_query="reset",
            lang_code="en-IN",
            store=store,
            settings=settings,
        )
        assert_true(r_reset["response_mode"] == "reset", "reset command cleared session")
        fresh = store.get_session(phone)
        assert_true(
            fresh["completed_actions"] == []
            and fresh["covered_topics"] == []
            and fresh["pending_action"] is None
            and fresh["slots"].get("lat") is None
            and fresh["slots"].get("pincode") is None,
            "After reset: completed_actions, covered_topics, pending_action, lat/lng, pincode are all cleanly reset",
        )
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


async def main() -> None:
    test_1_deterministic_haversine_pin_and_ui_copy()
    await test_2_ask_once_location_gps_and_pin_flows()
    await test_3_full_session_non_repeating_buttons_and_reset()
    print("\nALL LOCATION & FULL-SESSION MEMORY TESTS PASSED 100%!")


if __name__ == "__main__":
    asyncio.run(main())
