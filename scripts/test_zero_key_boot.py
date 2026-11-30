"""Mandatory Evaluator Zero-.env / Zero-API-Key Boot Simulation.

Spawns an isolated subprocess with DOTENV_DISABLED=1 and EVERY external API key stripped
from the environment (and a fresh nested SQLite path) to mirror an evaluator cloning the
public GitHub repo and running `docker compose up` with zero `.env` file.

Verifies HTTP 200 on:
  - GET /
  - GET /health
  - GET /qr
  - GET /api/kb-summary
  - POST /api/offline-audit (all 4 demo presets) + generated GET /card/{token}
  - POST /api/web-turn returning HTTP 200 {key_missing: true} (never 500)
  - Static brand assets (/static/raahat_full_logo_blue_green.jpg, /static/raahat_qr.png)
  - Railway RAILWAY_PUBLIC_DOMAIN auto-resolution
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SENSITIVE_ENV_KEYS = [
    "GEMINI_API_KEY",
    "SARVAM_API_KEY",
    "WA_ACCESS_TOKEN",
    "WA_PHONE_NUMBER_ID",
    "WA_WABA_ID",
    "WA_DISPLAY_PHONE",
    "PUBLIC_BASE_URL",
    "RAILWAY_PUBLIC_DOMAIN",
    "RAILWAY_LIVE_URL",
]


def _run_inner_checks() -> None:
    sys.path.insert(0, str(ROOT))

    # Guard against any accidental outbound HTTP call during boot/GET /qr/offline endpoints
    import httpx

    orig_httpx_get = httpx.get

    def _forbid_external_get(url, *args, **kwargs):
        raise AssertionError(f"Unexpected external HTTP GET during zero-key mode: {url}")

    httpx.get = _forbid_external_get  # type: ignore[assignment]

    try:
        from fastapi.testclient import TestClient
        from app.config import get_settings
        import app.main as main_mod

        def assert_true(cond: bool, msg: str) -> None:
            if not cond:
                raise AssertionError(f"FAIL: {msg}")
            print(f"  [PASS] {msg}")

        print("\n=== Zero-Key Evaluator Boot Checks (DOTENV_DISABLED=1, 0 API keys) ===")

        s = get_settings()
        assert_true(s.gemini_api_key == "", "GEMINI_API_KEY is strictly empty")
        assert_true(s.sarvam_api_key == "", "SARVAM_API_KEY is strictly empty")
        assert_true(s.wa_access_token == "", "WA_ACCESS_TOKEN is strictly empty")
        assert_true(s.public_base_url == "", "PUBLIC_BASE_URL defaults to empty string locally")
        assert_true(Path(s.sqlite_db_path).exists(), f"SQLite DB & nested parent dir auto-created at {s.sqlite_db_path}")

        # Verify Railway domain auto-resolution without breaking local default
        os.environ["RAILWAY_PUBLIC_DOMAIN"] = "raahat-live.up.railway.app"
        try:
            s_rail = get_settings()
            assert_true(
                s_rail.public_base_url == "https://raahat-live.up.railway.app",
                f"RAILWAY_PUBLIC_DOMAIN auto-resolved -> {s_rail.public_base_url}",
            )
        finally:
            os.environ.pop("RAILWAY_PUBLIC_DOMAIN", None)

        client = TestClient(main_mod.app)

        # 1. GET /
        r_home = client.get("/")
        assert_true(r_home.status_code == 200, f"GET / returned HTTP {r_home.status_code}")
        home_html = r_home.text
        for needle in (
            "raahat_full_logo_blue_green.jpg",
            "Care shouldn't cost a family its savings.",
            "Discover government health schemes, affordable medicines, hospital support, and financial assistance — just by speaking.",
            "हिन्दी",
            "Raahat lives on WhatsApp",
            "Try on WhatsApp",
            "Talk to Raahat",
            "Instant Cost &amp; Hospital Check",
            "Sources &amp; Data Verification",
            "Offline Demo Mode — API keys not set",
            "Deterministic KB: Ready",
            "raahat_qr.png",
            "GEMINI_API_KEY",
            "SARVAM_API_KEY",
        ):
            assert_true(needle in home_html, f"GET / contains '{needle}'")
        assert_true(
            "studio" not in home_html.lower(),
            "GET / contains ZERO occurrences of the word 'Studio'",
        )
        assert_true(
            "https://wa.me/919730641996?text=" in home_html,
            "GET / contains production WhatsApp wa.me/919730641996 link",
        )
        assert_true(
            "Verified Knowledge Base Explorer" not in home_html
            and "Eligible Schemes &amp; Who Qualifies" not in home_html,
            "GET / omits Panel 3 and Eligible Schemes section from UI",
        )

        # 1b. Explicit GET /offline and GET /live routes + Option B auto-switch on GET /
        r_offline = client.get("/offline")
        assert_true(
            r_offline.status_code == 200 and "Deterministic KB: Ready" in r_offline.text,
            "GET /offline serves zero-key Offline Auditor (index.html)",
        )
        r_live = client.get("/live")
        assert_true(
            r_live.status_code == 200
            and "Continue on WhatsApp" in r_live.text
            and 'id="chatForm"' in r_live.text
            and "raahat_qr.png" in r_live.text
            and 'href="/offline"' in r_live.text
            and "https://wa.me/919730641996?text=" in r_live.text,
            "GET /live serves live.html with /offline link and production WhatsApp URL",
        )

        # Verify partial-key vs full-key Option B root auto-switch (exact same key check as /health)
        os.environ["GEMINI_API_KEY"] = "dummy-gemini-key"
        try:
            r_partial = client.get("/")
            assert_true(
                r_partial.status_code == 200 and "Deterministic KB: Ready" in r_partial.text,
                "GET / stays on index.html when only GEMINI_API_KEY is set (SARVAM_API_KEY unset)",
            )
            os.environ["SARVAM_API_KEY"] = "dummy-sarvam-key"
            r_configured = client.get("/")
            assert_true(
                r_configured.status_code == 200
                and 'id="chatForm"' in r_configured.text
                and "Continue on WhatsApp" in r_configured.text,
                "GET / auto-switches to live.html when both GEMINI_API_KEY and SARVAM_API_KEY are set",
            )
            r_off_with_keys = client.get("/offline")
            assert_true(
                r_off_with_keys.status_code == 200 and "Deterministic KB: Ready" in r_off_with_keys.text,
                "GET /offline still serves index.html even when both AI keys are configured",
            )
        finally:
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("SARVAM_API_KEY", None)

        # 2. Static assets
        r_logo = client.get("/static/raahat_full_logo_blue_green.jpg")
        r_qr_img = client.get("/static/raahat_qr.png")
        assert_true(r_logo.status_code == 200 and len(r_logo.content) > 1000, "Brand logo static asset served (200 OK)")
        assert_true(r_qr_img.status_code == 200 and len(r_qr_img.content) > 1000, "WhatsApp QR PNG static asset served (200 OK)")

        # 3. GET /health
        r_health = client.get("/health")
        assert_true(r_health.status_code == 200, f"GET /health returned HTTP {r_health.status_code}")
        h = r_health.json()
        assert_true(h["status"] == "ok" and h["sqlite_ok"] is True and h["deterministic_kb_ready"] is True, "/health reports ok + sqlite_ok + deterministic_kb_ready")
        assert_true(
            h["gemini_configured"] is False and h["sarvam_configured"] is False and h["whatsapp_configured"] is False,
            "/health accurately reports all external keys unset",
        )
        assert_true(
            h["kb_counts"] == {"schemes": 15, "procedures": 57, "medicines": 93, "hospitals": 50, "playbooks": 4, "sources": 19},
            f"/health exposes exact live KB counts: {h['kb_counts']}",
        )
        assert_true(bool(h.get("oldest_verified_date")), f"/health includes oldest_verified_date={h.get('oldest_verified_date')}")

        # 4. GET /qr (must NOT call Meta Graph API!)
        r_qr = client.get("/qr")
        assert_true(
            r_qr.status_code == 200
            and "/static/raahat_qr.png" in r_qr.text
            and "https://wa.me/919730641996?text=" in r_qr.text,
            "GET /qr returned 200 OK with production WhatsApp URL and zero Meta API calls",
        )

        # 5. GET /api/kb-summary
        r_kb = client.get("/api/kb-summary")
        assert_true(r_kb.status_code == 200, f"GET /api/kb-summary returned HTTP {r_kb.status_code}")
        kb = r_kb.json()
        cat_keys = [c["key"] for c in kb["categories"]]
        assert_true(
            cat_keys == ["schemes", "procedures", "medicines", "hospitals", "playbooks", "sources"],
            f"/api/kb-summary serves all 6 KB files: {cat_keys}",
        )
        assert_true(
            all(c.get("verified_date") and c.get("ttl_days") and len(c.get("items") or []) > 0 for c in kb["categories"]),
            "All 6 KB categories include verified_date, ttl_days, and browseable items",
        )

        # 6. POST /api/offline-audit across ALL 4 presets + GET /card/{token}
        presets = [
            (
                "Pune 74yo Angioplasty",
                {"state": "Maharashtra", "district": "Pune", "age": 74, "ration_card_type": "BPL", "procedure_id": "cardiac_ptca", "quoted_amount_inr": 250000, "lang_code": "mr-IN"},
            ),
            (
                "Ahmedabad 58yo 18L Cancer",
                {"state": "Gujarat", "district": "Ahmedabad", "age": 58, "ration_card_type": "BPL", "procedure_id": "onco_bone_marrow_transplant", "quoted_amount_inr": 1800000, "lang_code": "gu-IN"},
            ),
            (
                "Hubli 62yo APL Knee Replacement",
                {"state": "Karnataka", "district": "Hubli-Dharwad", "age": 62, "ration_card_type": "APL", "procedure_id": "ortho_tkr", "quoted_amount_inr": 240000, "lang_code": "kn-IN"},
            ),
            (
                "OPD Atorva 20mg + Telma 40mg",
                {"state": "Maharashtra", "district": "Pune", "age": 55, "medicines": ["Atorva 20mg", "Telma 40mg"], "is_opd_only": True, "lang_code": "hi-IN"},
            ),
        ]

        for label, payload in presets:
            r_aud = client.post("/api/offline-audit", json=payload)
            assert_true(r_aud.status_code == 200, f"POST /api/offline-audit ({label}) returned 200 OK")
            res = r_aud.json()
            assert_true(res["ok"] is True and bool(res.get("card_token")) and res["card_path"].startswith("/card/"), f"{label}: generated relative card link {res['card_path'][:32]}...")

            if "Ahmedabad" in label:
                assert_true(res["eligibility"].get("funding_waterfall") is not None, f"{label}: generated >₹5L funding waterfall")
            elif "OPD" in label:
                assert_true(
                    res["is_opd_only"] is True
                    and len(res["audit"].get("matched_medicines") or []) == 2
                    and len(res["eligibility"].get("eligible_schemes") or []) == 0,
                    f"{label}: matched 2 OPD medicines with 0 inpatient schemes",
                )
            else:
                assert_true(len(res["eligibility"].get("eligible_schemes") or []) >= 1, f"{label}: matched {len(res['eligibility']['eligible_schemes'])} schemes")
                assert_true(len(res.get("playbooks") or []) >= 1, f"{label}: rendered hospital refusal playbook")

            r_card = client.get(res["card_path"])
            assert_true(r_card.status_code == 200 and "Raahat" in r_card.text, f"{label}: GET {res['card_path'][:24]}... rendered 200 OK")

        # 7. POST /api/web-turn with text AND with audio -> MUST return HTTP 200 {key_missing: true}
        r_web_txt = client.post("/api/web-turn", data={"text": "My father needs angioplasty in Pune"})
        assert_true(r_web_txt.status_code == 200, f"POST /api/web-turn (text) returned HTTP {r_web_txt.status_code} (no 500)")
        wt = r_web_txt.json()
        assert_true(
            wt.get("key_missing") is True and "GEMINI_API_KEY" in wt.get("message", "") and "SARVAM_API_KEY" in wt.get("message", ""),
            f"POST /api/web-turn returned graceful key_missing notice: {wt}",
        )

        r_web_aud = client.post(
            "/api/web-turn",
            data={"text": ""},
            files={"audio": ("recording.webm", b"fake-webm-bytes", "audio/webm")},
        )
        assert_true(
            r_web_aud.status_code == 200 and r_web_aud.json().get("key_missing") is True,
            "POST /api/web-turn (audio upload) returned HTTP 200 {key_missing: true} (no 500)",
        )

        print("\nALL ZERO-KEY / ZERO-.ENV EVALUATOR BOOT CHECKS PASSED 100%!")
    finally:
        httpx.get = orig_httpx_get


def main() -> None:
    if os.getenv("_RAAHAT_ZERO_KEY_INNER") == "1":
        _run_inner_checks()
        return

    with tempfile.TemporaryDirectory(prefix="raahat_eval_zero_key_") as tmpdir:
        clean_env = dict(os.environ)
        for k in SENSITIVE_ENV_KEYS:
            clean_env.pop(k, None)
        clean_env["DOTENV_DISABLED"] = "1"
        clean_env["_RAAHAT_ZERO_KEY_INNER"] = "1"
        clean_env["SQLITE_DB_PATH"] = str(Path(tmpdir) / "nested_state" / "eval_zero_key.db")

        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            cwd=tmpdir,  # Run from a temp working directory with NO .env file!
            env=clean_env,
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
