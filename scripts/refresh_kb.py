#!/usr/bin/env python3
"""Automated Knowledge Base Refresh, Validation & Staleness Audit Pipeline for Raahat.

Designed to run weekly via GitHub Actions (`.github/workflows/refresh-kb.yml`) or manually:
  1. Fetches latest public datasets (PMBI Jan Aushadhi, MoHFW National Hospital Directory, GeoNames IN PINs).
  2. Atomically rebuilds `data/kb.sqlite` into a staging file (`data/kb.sqlite.tmp`) via `scripts/build_kb.py`.
  3. Validates minimum row counts & index integrity before swapping into `data/kb.sqlite`.
  4. Audits TTL freshness (`verified_date + ttl_days`) across all curated JSON files (`schemes.json`,
     `procedures.json`, `medicines.json`, `hospitals.json`) to flag stale policy records for human review.
  5. Runs the deterministic Claim Verifier regression suite (`scripts/test_step4_claim_verifier.py`) as a CI gate.

Usage:
  .venv/bin/python scripts/refresh_kb.py                     # full download + rebuild + validate
  .venv/bin/python scripts/refresh_kb.py --skip-download     # rebuild from local --raw-dir + validate
"""
from __future__ import annotations

import argparse
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.engine.freshness import check_freshness

DATA_DIR = ROOT / "data"
TARGET_DB = DATA_DIR / "kb.sqlite"

SOURCES = {
    "jan_aushadhi": "https://raw.githubusercontent.com/Achyutem/JanAushadhi/main/ProductList.json",
    "hospital_directory": "https://raw.githubusercontent.com/priyansh17/healthify-life-medical-chatbot/master/hospital_directory.csv",
    "geonames_in_zip": "https://download.geonames.org/export/zip/IN.zip",
}

MIN_THRESHOLDS = {
    "hospitals": 25000,
    "medicines": 2000,
    "pincodes": 18000,
    "procedures": 50,
}


def download_feeds(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Raahat-KB-Refresh/1.0"}
    with httpx.Client(timeout=45.0, follow_redirects=True, headers=headers) as client:
        # 1. PMBI Jan Aushadhi catalog
        r1 = client.get(SOURCES["jan_aushadhi"])
        r1.raise_for_status()
        (raw_dir / "jan_aushadhi_products.json").write_bytes(r1.content)
        print(f"[fetch] jan_aushadhi_products.json ({len(r1.content)//1024} KB)")

        # 2. MoHFW National Hospital Directory CSV
        r2 = client.get(SOURCES["hospital_directory"])
        r2.raise_for_status()
        (raw_dir / "hospital_directory.csv").write_bytes(r2.content)
        print(f"[fetch] hospital_directory.csv ({len(r2.content)//1024} KB)")

        # 3. GeoNames India Postal Codes (IN.zip -> IN.txt)
        r3 = client.get(SOURCES["geonames_in_zip"])
        r3.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r3.content)) as zf:
            (raw_dir / "geonames_IN.txt").write_bytes(zf.read("IN.txt"))
        print(f"[fetch] geonames_IN.txt extracted ({len(r3.content)//1024} KB zip)")


def validate_sqlite(db_path: Path) -> Dict[str, int]:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        counts = {
            "hospitals": int(conn.execute("SELECT COUNT(*) FROM hospitals").fetchone()[0]),
            "medicines": int(conn.execute("SELECT COUNT(*) FROM medicines").fetchone()[0]),
            "pincodes": int(conn.execute("SELECT COUNT(*) FROM pincode_lookup").fetchone()[0]),
            "procedures": int(conn.execute("SELECT COUNT(*) FROM procedures").fetchone()[0]),
            "hospitals_with_gps": int(
                conn.execute("SELECT COUNT(*) FROM hospitals WHERE lat IS NOT NULL AND lng IS NOT NULL").fetchone()[0]
            ),
        }
        # Quick FTS5 sanity check
        fts_ok = conn.execute(
            "SELECT COUNT(*) FROM medicines_fts WHERE medicines_fts MATCH '\"atorvastatin\"*'"
        ).fetchone()[0]
        if fts_ok < 1:
            raise RuntimeError("FTS5 sanity query for atorvastatin returned 0 rows")
    finally:
        conn.close()

    for key, minimum in MIN_THRESHOLDS.items():
        if counts[key] < minimum:
            raise RuntimeError(f"KB validation failed: {key}={counts[key]} < minimum {minimum}")
    return counts


def audit_curated_staleness() -> Dict[str, Dict]:
    report: Dict[str, Dict] = {}
    for fname, list_key in [
        ("schemes.json", "schemes"),
        ("procedures.json", "procedures"),
        ("medicines.json", "medicines"),
        ("hospitals.json", "hospitals"),
    ]:
        payload = json.loads((DATA_DIR / fname).read_text(encoding="utf-8"))
        records = payload.get(list_key, [])
        report[fname] = check_freshness(records)
    return report


def write_markdown_report(out_path: Path, counts: Dict[str, int], staleness: Dict[str, Dict]) -> None:
    lines: List[str] = [
        "# Raahat Weekly KB Refresh & Freshness Report",
        "",
        "## 1. SQLite Knowledge Base (`data/kb.sqlite`)",
        f"- **Hospitals:** {counts['hospitals']:,} ({counts['hospitals_with_gps']:,} with sanitized GPS)",
        f"- **Medicines:** {counts['medicines']:,}",
        f"- **PIN Codes:** {counts['pincodes']:,}",
        f"- **Procedures:** {counts['procedures']:,}",
        "",
        "## 2. Curated JSON TTL Freshness Audit",
    ]
    any_stale = False
    for fname, res in staleness.items():
        stale_ids = res.get("stale_record_ids") or []
        if stale_ids:
            any_stale = True
            lines.append(
                f"- ⚠️ **`{fname}`**: {len(stale_ids)} stale record(s) past TTL "
                f"(oldest verified: `{res.get('oldest_verified_date')}`): `{', '.join(stale_ids[:10])}`"
            )
        else:
            lines.append(
                f"- ✅ **`{fname}`**: All {res.get('checked_count', 0)} records fresh "
                f"(oldest verified: `{res.get('oldest_verified_date')}`)"
            )
    if any_stale:
        lines.extend(
            [
                "",
                "> **Action Required:** Review stale curated policy/rate records against official `.gov.in` sources before merging.",
            ]
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true", help="Use existing raw files in --raw-dir")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory for raw downloaded feeds (uses temp dir if omitted)",
    )
    parser.add_argument("--report-out", type=Path, default=None, help="Optional Markdown report path")
    args = parser.parse_args()

    tmp_ctx = tempfile.TemporaryDirectory(prefix="raahat_kb_") if args.raw_dir is None else None
    raw_dir = Path(tmp_ctx.name) if tmp_ctx else args.raw_dir
    staging_db = DATA_DIR / "kb.sqlite.tmp"

    try:
        if not args.skip_download:
            download_feeds(raw_dir)
        elif not raw_dir.exists():
            raise FileNotFoundError(f"--skip-download set but --raw-dir does not exist: {raw_dir}")

        # Atomic build into staging file
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_kb.py"), "--raw-dir", str(raw_dir), "--out", str(staging_db)],
            check=True,
        )
        counts = validate_sqlite(staging_db)
        staging_db.replace(TARGET_DB)
        print(f"[ok] Atomically swapped validated KB -> {TARGET_DB}: {counts}")

        # Run deterministic Claim Verifier CI gate
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "test_step4_claim_verifier.py")],
            check=True,
        )
        print("[ok] Claim Verifier CI gate passed.")

        staleness = audit_curated_staleness()
        for fname, res in staleness.items():
            status = f"STALE ({len(res['stale_record_ids'])})" if res["needs_live_check"] else "FRESH"
            print(f"[ttl] {fname:16s}: {status} (checked={res['checked_count']}, oldest={res['oldest_verified_date']})")

        if args.report_out:
            write_markdown_report(args.report_out, counts, staleness)
            print(f"[ok] Wrote report -> {args.report_out}")
    finally:
        if staging_db.exists():
            staging_db.unlink()
        if tmp_ctx:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
