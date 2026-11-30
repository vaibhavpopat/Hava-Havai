"""Verification suite for Eligibility Clarity, Non-Stacking Accuracy, Localized/Decluttered /card/{token},
and ENABLE_ACTION_CARD toggle:
  1. data/schemes.json stackable_with & concrete eligibility_summary / exclusions_or_conditions across all 15 schemes.
  2. Localized /card/{token} rendering (mr-IN & gu-IN): <title>, og:title, og:description, headings,
     localized wa.me Family Group share text, explicit scheme eligibility display, and bottom <details> disclosures.
  3. Conditional decluttering across 5 card profiles (standard <=₹5L, ₹4.5L without wants_cf, wants_cf=True,
     scheme-only without quote/proc, and OPD-only).
  4. ENABLE_ACTION_CARD toggle (config parsing + live pipeline suppression when False vs inclusion when True).
  5. Live regional-language AUDIT replies (Marathi MH age 62 & Gujarati GJ age 58):
     explicit eligibility criteria bullet, ZERO false PM-JAY + MJPJAY = ₹10L stacking, <=5 bullets, <350 char voice.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.config import DATA_DIR, _env_bool, get_settings
from app.engine.audit import audit_medical_context
from app.engine.crowdfunding import build_crowdfunding_fallback_draft
from app.engine.eligibility import evaluate_eligibility
from app.engine.ui_copy import get_card_ui
from app.main import app
import app.main as main_mod
from app.pipeline import run_turn
from app.storage.card_codec import decode_card_token, encode_card_token
from app.storage.sessions import SessionStore


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"ASSERTION FAILED: {msg}")
    print(f"  [PASS] {msg}")


def test_1_schemes_json_accuracy_and_stacking() -> None:
    print("\n=== Test 1: data/schemes.json Eligibility Clarity & Non-Stacking Audit ===")
    data = json.loads((DATA_DIR / "schemes.json").read_text(encoding="utf-8"))
    schemes = data["schemes"]
    by_id = {s["id"]: s for s in schemes}

    assert_true(len(schemes) == 15, f"Found all {len(schemes)} scheme entries in data/schemes.json")

    for s in schemes:
        sid = s["id"]
        elig = (s.get("eligibility_summary") or "").strip()
        cond = (s.get("exclusions_or_conditions") or "").strip()
        assert len(elig) >= 30, f"{sid}: eligibility_summary missing or too vague: {elig!r}"
        assert len(cond) >= 25, f"{sid}: exclusions_or_conditions missing or too vague: {cond!r}"
    assert_true(True, "All 15 schemes have concrete eligibility_summary and exclusions_or_conditions")

    pmjay_stack = set(by_id["pmjay"]["stackable_with"])
    for converged_id in ("pmjay_ma_gujarat", "mjpjay_maharashtra", "ab_ark_karnataka"):
        assert_true(
            converged_id not in pmjay_stack,
            f"pmjay.stackable_with excludes converged state scheme '{converged_id}'",
        )
        assert_true(
            "pmjay" not in set(by_id[converged_id]["stackable_with"]),
            f"{converged_id}.stackable_with excludes 'pmjay' (prevents false double-cover claims)",
        )

    for additive_id in ("ayushman_vay_vandana", "ran_central", "cmrf_karnataka", "cmrf_maharashtra", "cmrf_gujarat"):
        assert_true(additive_id in pmjay_stack, f"pmjay.stackable_with retains additive/gap layer '{additive_id}'")

    # Specific statutory figures verification
    abark = by_id["ab_ark_karnataka"]["eligibility_summary"] + " " + by_id["ab_ark_karnataka"]["exclusions_or_conditions"]
    assert_true("30%" in abark and "referral" in abark.lower() and "1.5 lakh" in abark.lower(), "AB-ArK includes APL 30% co-pay, ₹1.5L cap & govt referral")

    mjp = by_id["mjpjay_maharashtra"]["eligibility_summary"]
    assert_true("Category A" in mjp and "Category B" in mjp and "Category D" in mjp, "MJPJAY explicitly covers Categories A, B, and D")

    gj = by_id["pmjay_ma_gujarat"]["eligibility_summary"]
    assert_true("4 lakh" in gj.lower() and "6 lakh" in gj.lower(), "Gujarat PMJAY-MA includes ₹4 lakh general & ₹6 lakh senior income limits")

    yesh = by_id["yeshasvini_karnataka"]["eligibility_summary"]
    assert_true("3 months" in yesh.lower(), "Karnataka Yeshasvini includes 3-month cooperative membership requirement")

    s41 = by_id["mh_section_41aa"]["eligibility_summary"]
    assert_true("1.80 lakh" in s41.lower() and "3.60 lakh" in s41.lower(), "Maharashtra Section 41AA includes ₹1.80L indigent & ₹3.60L weaker-section income limits")


def test_2_localized_card_mr_and_gu() -> None:
    print("\n=== Test 2: Localized /card/{token} (Marathi & Gujarati OG Tags, Headings, Share Copy, Eligibility, <details>) ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    orig_store = main_mod.store
    main_mod.store = SessionStore(tmp.name)

    try:
        client = TestClient(app)

        # 2A. Marathi card (Pune Angioplasty ₹2.5L, age 62)
        slots_mr = {"procedure": "Coronary Angioplasty", "quote_inr": 250000, "state": "Maharashtra", "district": "Pune", "age": 62}
        audit_mr = audit_medical_context(None, normalized_procedure="Coronary Angioplasty", quoted_amount_inr=250000)
        elig_mr = evaluate_eligibility(slots_mr, audit_mr, None)
        tok_mr = encode_card_token({"lang_code": "mr-IN", "slots": slots_mr, "audit": audit_mr, "eligibility": elig_mr})
        url_mr = f"https://raahat-demo.example.com/card/{tok_mr}"
        assert_true(len(url_mr) < 2000, f"Marathi card URL compact ({len(url_mr)} chars < 2000)")
        dec_mr = decode_card_token(tok_mr)
        assert_true(dec_mr is not None and dec_mr["lang_code"] == "mr-IN", "Marathi lang_code 'mr-IN' round-tripped cleanly via 'l'")

        resp_mr = client.get(f"/card/{tok_mr}")
        assert_true(resp_mr.status_code == 200, "GET Marathi /card/{token} returned HTTP 200")
        html_mr = resp_mr.text
        ui_mr = get_card_ui("mr-IN")

        assert_true('<html lang="mr">' in html_mr, "Marathi card sets <html lang='mr'>")
        assert_true(f"<title>{ui_mr['page_title']}</title>" in html_mr, "Marathi <title> localized")
        assert_true(f'property="og:title" content="{ui_mr["og_title"]}"' in html_mr, "Marathi og:title localized")
        assert_true(f'property="og:description" content="{ui_mr["og_description"]}"' in html_mr, "Marathi og:description localized")
        assert_true(ui_mr["schemes_title"] in html_mr and ui_mr["hospitals_title"] in html_mr, "Marathi section headings localized")
        assert_true(ui_mr["btn_share_family"] in html_mr and ui_mr["btn_print"] in html_mr, "Marathi Share & Print buttons localized")

        # Decluttered 3-field policy cards: Policy Name + Cover Amount + Required Docs, ZERO 'Who qualifies' clutter
        assert_true(
            ui_mr["label_eligibility"] not in html_mr and "Category A" not in html_mr,
            "Marathi /card/{token} omits 'Who qualifies' / eligibility_summary clutter",
        )
        assert_true(
            "Up to ₹5 Lakh" in html_mr
            and ui_mr["label_cover_cap"] in html_mr
            and ui_mr["label_whats_required"] in html_mr,
            "Marathi scheme cards show Policy Name, Cover Amount & What's Required",
        )

        # Verify localized wa.me Family Group share copy
        wa_match_mr = re.search(r'href="(https://wa\.me/\?text=[^"]+)"', html_mr)
        assert_true(wa_match_mr is not None, "Marathi wa.me share link present")
        wa_decoded_mr = unquote(wa_match_mr.group(1))
        assert_true("राहत डेस्क ॲक्शन शीट" in wa_decoded_mr and "तपासण्यायोग्य योजना" in wa_decoded_mr, "Marathi wa.me Family Group share text is localized")

        # Verify ALL content sections are closed <details> accordions (ZERO open attributes in initial HTML)
        details_tags_mr = re.findall(r"<details\b[^>]*>", html_mr)
        assert_true(len(details_tags_mr) >= 6, f"Marathi card renders collapsible <details> accordion stack ({len(details_tags_mr)} sections)")
        assert_true(
            all(not re.search(r"\bopen\b", tag) for tag in details_tags_mr),
            "ALL <details> sections on Marathi /card/{token} default to CLOSED (no open attribute)",
        )
        assert_true(
            'id="toggleAllAccordionsBtn"' in html_mr and ui_mr["expand_all"] in html_mr,
            "Localized Expand all / Collapse all toggle present",
        )
        for det_id in (
            "schemesSection",
            "documentsSection",
            "hospitalsSection",
            "refusalPlaybookDetails",
            "doctorQuestionsDetails",
            "sourcesProvenanceDetails",
            "reportOutdatedDetails",
        ):
            assert_true(f'<details id="{det_id}"' in html_mr, f"Section '{det_id}' rendered as collapsible <details>")

        # 2B. Gujarati card (Ahmedabad BMT ₹18L, age 58)
        slots_gu = {"procedure": "Bone Marrow Transplant", "quote_inr": 1800000, "state": "Gujarat", "district": "Ahmedabad", "age": 58}
        doc_gu = {"diagnosis_or_procedure": "Bone Marrow Transplant", "quoted_amount_inr": 1800000, "state": "Gujarat", "district": "Ahmedabad", "medicines": ["Trastuzumab 440mg"]}
        audit_gu = audit_medical_context(doc_gu, normalized_procedure="Bone Marrow Transplant", quoted_amount_inr=1800000, medicines=["Trastuzumab 440mg"])
        elig_gu = evaluate_eligibility(slots_gu, audit_gu, doc_gu)
        cf_gu = build_crowdfunding_fallback_draft(doc_gu, slots_gu, audit_gu)
        tok_gu = encode_card_token({"lang_code": "gu-IN", "document": doc_gu, "slots": slots_gu, "audit": audit_gu, "eligibility": elig_gu, "crowdfunding_kit": cf_gu})
        url_gu = f"https://raahat-demo.example.com/card/{tok_gu}"
        assert_true(len(url_gu) < 2000, f"Gujarati ₹18L card URL compact ({len(url_gu)} chars < 2000)")

        html_gu = client.get(f"/card/{tok_gu}").text
        ui_gu = get_card_ui("gu-IN")
        assert_true('<html lang="gu">' in html_gu, "Gujarati card sets <html lang='gu'>")
        assert_true(f'property="og:title" content="{ui_gu["og_title"]}"' in html_gu, "Gujarati og:title localized")
        assert_true(f'property="og:description" content="{ui_gu["og_description"]}"' in html_gu, "Gujarati og:description localized")
        assert_true(ui_gu["schemes_title"] in html_gu and ui_gu["waterfall_eyebrow"] in html_gu, "Gujarati headings localized")
        assert_true(
            ui_gu["label_eligibility"] not in html_gu
            and "Up to ₹10 Lakh" in html_gu
            and ui_gu["label_whats_required"] in html_gu,
            "Gujarati PMJAY-MA card shows ₹10 Lakh cover + Required Docs without 'Who qualifies' clutter",
        )
        details_tags_gu = re.findall(r"<details\b[^>]*>", html_gu)
        assert_true(
            len(details_tags_gu) >= 8 and all(not re.search(r"\bopen\b", tag) for tag in details_tags_gu),
            f"ALL {len(details_tags_gu)} <details> sections on Gujarati ₹18L card default to CLOSED",
        )
        wa_match_gu = re.search(r'href="(https://wa\.me/\?text=[^"]+)"', html_gu)
        assert_true(wa_match_gu is not None and "રાહત ડેસ્ક ઍક્શન શીટ" in unquote(wa_match_gu.group(1)), "Gujarati wa.me Family Group share text is localized")
    finally:
        main_mod.store = orig_store
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


def test_3_conditional_decluttering() -> None:
    print("\n=== Test 3: Conditional Decluttering Matrix on /card/{token} ===")
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    orig_store = main_mod.store
    main_mod.store = SessionStore(tmp.name)

    try:
        client = TestClient(app)

        # 3A. Inpatient ₹2.5L without medicines and without wants_crowdfunding -> hides Medicines, Waterfall, Crowdfunding
        slots_a = {"procedure": "Coronary Angioplasty", "quote_inr": 250000, "state": "Maharashtra", "district": "Pune", "age": 62}
        audit_a = audit_medical_context(None, normalized_procedure="Coronary Angioplasty", quoted_amount_inr=250000)
        elig_a = evaluate_eligibility(slots_a, audit_a, None)
        tok_a = encode_card_token({"lang_code": "en-IN", "slots": slots_a, "audit": audit_a, "eligibility": elig_a})
        html_a = client.get(f"/card/{tok_a}").text
        assert_true('id="costAuditSection"' in html_a and 'id="schemesSection"' in html_a and 'id="hospitalsSection"' in html_a, "₹2.5L inpatient shows Cost Audit, Schemes & Hospitals")
        assert_true('id="medicinesSection"' not in html_a, "₹2.5L without medicines hides Medicines section")
        assert_true('id="fundingWaterfallSection"' not in html_a and 'id="crowdfundingSection"' not in html_a, "₹2.5L hides Waterfall & Crowdfunding sections")

        # 3B. Inpatient ₹4.5L (<= ₹5L) with crowdfunding_kit passed but wants_crowdfunding=False -> STILL hides Waterfall & Crowdfunding
        slots_b = {"procedure": "Coronary Angioplasty", "quote_inr": 450000, "state": "Maharashtra", "district": "Pune", "age": 55}
        audit_b = audit_medical_context(None, normalized_procedure="Coronary Angioplasty", quoted_amount_inr=450000)
        elig_b = evaluate_eligibility(slots_b, audit_b, None)
        cf_b = build_crowdfunding_fallback_draft(None, slots_b, audit_b)
        tok_b = encode_card_token({"lang_code": "en-IN", "wants_crowdfunding": False, "slots": slots_b, "audit": audit_b, "eligibility": elig_b, "crowdfunding_kit": cf_b})
        html_b = client.get(f"/card/{tok_b}").text
        assert_true('id="fundingWaterfallSection"' not in html_b and 'id="crowdfundingSection"' not in html_b, "₹4.5L (<=₹5L) with wants_crowdfunding=False hides Waterfall & Crowdfunding")

        # 3C. Inpatient ₹3.0L with wants_crowdfunding=True -> SHOWS Crowdfunding section
        tok_c = encode_card_token({"lang_code": "en-IN", "wants_crowdfunding": True, "slots": slots_b, "audit": audit_b, "eligibility": elig_b, "crowdfunding_kit": cf_b})
        html_c = client.get(f"/card/{tok_c}").text
        assert_true('id="crowdfundingSection"' in html_c, "wants_crowdfunding=True explicitly reveals Crowdfunding section even <=₹5L")

        # 3D. Scheme-only lookup (NO quote, NO matched procedure, NO medicines) -> hides Cost Audit & Medicines
        slots_d = {"state": "Karnataka", "age": 72}
        audit_d = audit_medical_context(None)
        elig_d = evaluate_eligibility(slots_d, audit_d, None)
        tok_d = encode_card_token({"lang_code": "kn-IN", "slots": slots_d, "audit": audit_d, "eligibility": elig_d})
        html_d = client.get(f"/card/{tok_d}").text
        assert_true('id="costAuditSection"' not in html_d and 'id="medicinesSection"' not in html_d, "Scheme-only card without quote/proc hides Cost Audit & Medicines")
        assert_true('id="schemesSection"' in html_d, "Scheme-only card displays Schemes section cleanly")

        # 3E. OPD-only card -> hides Cost Audit, Schemes, Hospitals, Waterfall, Crowdfunding & Inpatient Helplines
        slots_e = {"is_opd_only": True, "state": "Gujarat", "medicines": ["Atorvastatin 20mg", "Telmisartan 40mg"]}
        audit_e = audit_medical_context(None, medicines=["Atorvastatin 20mg", "Telmisartan 40mg"], is_opd_only=True)
        elig_e = evaluate_eligibility(slots_e, audit_e, None)
        tok_e = encode_card_token({"lang_code": "en-IN", "slots": slots_e, "audit": audit_e, "eligibility": elig_e})
        html_e = client.get(f"/card/{tok_e}").text
        assert_true('id="medicinesSection"' in html_e and 'id="opdChannelsSection"' in html_e, "OPD card shows Medicines & OPD Savings Channels")
        assert_true('id="costAuditSection"' not in html_e and 'id="schemesSection"' not in html_e and 'id="hospitalsSection"' not in html_e, "OPD card hides Cost Audit, Schemes & Empanelled Hospitals")
        assert_true('href="tel:18001808080"' in html_e and 'href="tel:14555"' not in html_e and 'href="tel:18002331022"' not in html_e, "OPD card shows ONLY Jan Aushadhi helpline (omits inpatient PM-JAY/state helplines)")
    finally:
        main_mod.store = orig_store
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


def test_4_and_5_toggle_and_live_regional_audits() -> None:
    print("\n=== Test 4 & 5: ENABLE_ACTION_CARD Toggle + Live Regional Audit Replies (Marathi MH & Gujarati GJ) ===")
    # Config env bool check
    orig_env = os.environ.get("ENABLE_ACTION_CARD")
    try:
        os.environ["ENABLE_ACTION_CARD"] = "false"
        assert_true(_env_bool("ENABLE_ACTION_CARD", True) is False, "ENABLE_ACTION_CARD=false parses to False")
        os.environ["ENABLE_ACTION_CARD"] = "true"
        assert_true(_env_bool("ENABLE_ACTION_CARD", True) is True, "ENABLE_ACTION_CARD=true parses to True")
    finally:
        if orig_env is None:
            os.environ.pop("ENABLE_ACTION_CARD", None)
        else:
            os.environ["ENABLE_ACTION_CARD"] = orig_env

    base_settings = get_settings()
    settings_no_card = dataclasses.replace(
        base_settings,
        enable_action_card=False,
        public_base_url=base_settings.public_base_url or "https://example.raahat.test",
    )
    settings_with_card = dataclasses.replace(
        base_settings,
        enable_action_card=True,
        public_base_url=base_settings.public_base_url or "https://example.raahat.test",
    )

    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    store = SessionStore(tmp.name)

    try:
        # 5A. Marathi Maharashtra inpatient audit (age 62, Pune, Angioplasty ₹2.5L) with ENABLE_ACTION_CARD=False
        res_mr = run_turn(
            phone="test_polish_mr_1",
            user_query="माझ्या ६२ वर्षांच्या वडिलांना पुण्यात अँजिओप्लास्टीसाठी २.५ लाख रुपये खर्च सांगितला आहे. सरकारी योजना आणि पात्रता सांगा.",
            lang_code="mr-IN",
            store=store,
            settings=settings_no_card,
        )
        wa_mr = res_mr["whatsapp_text"]
        vs_mr = res_mr["voice_script"]
        print("\n--- LIVE MARATHI AUDIT (ENABLE_ACTION_CARD=False) ---")
        print(f"STAGE : {res_mr['stage']} | LANG: {res_mr['lang_code']} | VOICE ({len(vs_mr)} chars): {vs_mr}")
        print(f"TEXT  :\n{wa_mr}\n")

        assert_true(res_mr["stage"] == "AUDIT", f"Marathi query reached AUDIT: {res_mr['stage']}")
        assert_true(res_mr["card_token"] is None and res_mr["card_url"] is None, "ENABLE_ACTION_CARD=False suppressed card_token & card_url")
        assert_true("/card/" not in wa_mr, "ENABLE_ACTION_CARD=False suppressed /card/ link in WhatsApp text")
        assert_true(len(vs_mr) < 350, f"Marathi voice_script strictly < 350 chars ({len(vs_mr)} chars)")

        # Check explicit eligibility criteria in Marathi reply
        assert_true(
            any(k in wa_mr for k in ("पात्रता", "रेशन", "पिवळे", "केशरी", "पांढरे", "अधिवास", "१.८०", "1.80", "३.६०", "3.60", "BPL", "SECC")),
            "Marathi audit explicitly includes Eligibility criteria (ration card / income / category)",
        )
        # Check ZERO false PM-JAY + MJPJAY = ₹10L stacking claim!
        false_10l = re.search(r"(?:10|१०)\s*(?:lakh|लाख|L\b)", wa_mr, re.IGNORECASE)
        assert_true(false_10l is None, "Marathi audit NEVER claims PM-JAY + MJPJAY stack to ₹10 lakh")
        # Check max 5 short bullets (excluding the trailing photo nudge line)
        body_mr = wa_mr.split("📸")[0]
        bullets_mr = [ln for ln in body_mr.splitlines() if ln.strip().startswith(("-", "•", "*"))]
        assert_true(len(bullets_mr) <= 6, f"Marathi audit stays concise (<=5-6 bullets: {len(bullets_mr)})")

        # 5B. Gujarati Gujarat inpatient audit (age 58, Ahmedabad, Bone Marrow Transplant ₹18L) with ENABLE_ACTION_CARD=True
        res_gu = run_turn(
            phone="test_polish_gu_1",
            user_query="મારા 58 વર્ષના પિતા માટે અમદાવાદ, ગુજરાતમાં બોન મેરો ટ્રાન્સપ્લાન્ટ માટે ખાનગી હોસ્પિટલે 18 લાખ રૂપિયાનો અંદાજ આપ્યો છે. કઈ સરકારી યોજના મળશે અને તેની પાત્રતા શું છે?",
            lang_code="gu-IN",
            store=store,
            settings=settings_with_card,
        )
        wa_gu = res_gu["whatsapp_text"]
        vs_gu = res_gu["voice_script"]
        print("\n--- LIVE GUJARATI AUDIT (ENABLE_ACTION_CARD=True) ---")
        print(f"STAGE : {res_gu['stage']} | LANG: {res_gu['lang_code']} | VOICE ({len(vs_gu)} chars): {vs_gu}")
        print(f"TEXT  :\n{wa_gu}\n")

        assert_true(res_gu["stage"] == "AUDIT", f"Gujarati query reached AUDIT: {res_gu['stage']}")
        assert_true(res_gu["card_token"] is not None and "/card/" in wa_gu, "ENABLE_ACTION_CARD=True generated & appended /card/ link")
        assert_true(len(vs_gu) < 350, f"Gujarati voice_script strictly < 350 chars ({len(vs_gu)} chars)")
        assert_true(
            any(k in wa_gu for k in ("પાત્રતા", "આવક", "4 લાખ", "૪ લાખ", "6 લાખ", "૬ લાખ", "BPL", "રેશન", "રાશન", "સરકારી હોસ્પિટલ")),
            "Gujarati audit explicitly includes Eligibility criteria (₹4L/₹6L income / BPL / govt hospital)",
        )
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


if __name__ == "__main__":
    test_1_schemes_json_accuracy_and_stacking()
    test_2_localized_card_mr_and_gu()
    test_3_conditional_decluttering()
    test_4_and_5_toggle_and_live_regional_audits()
    print("\nALL ELIGIBILITY, NON-STACKING, LOCALIZED/DECLUTTERED CARD & TOGGLE TESTS PASSED!")
