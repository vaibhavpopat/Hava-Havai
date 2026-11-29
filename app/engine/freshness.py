"""Staleness & TTL Freshness Engine for Raahat's provenance-tagged knowledge base."""
from __future__ import annotations

import datetime as dt
import json
from typing import Any, Dict, List, Optional, Sequence

from app.config import DATA_DIR

SOURCES_DB: Dict[str, Any] = json.loads((DATA_DIR / "sources.json").read_text(encoding="utf-8"))

OFFICIAL_GOV_TRUST_LEVELS = {
    "official_central_gov",
    "official_state_gov",
    "official_regulator",
    "official_state_regulator",
    "official_psu",
}


def get_allowed_gov_source_domains() -> List[str]:
    """Returns official base_domain allowlist derived strictly from data/sources.json."""
    domains: List[str] = []
    seen: set[str] = set()
    for src in SOURCES_DB.get("sources", []):
        if src.get("trust_level") not in OFFICIAL_GOV_TRUST_LEVELS:
            continue
        dom = str(src.get("base_domain") or "").strip().lower()
        if dom and dom not in seen:
            seen.add(dom)
            domains.append(dom)
    return domains


def check_freshness(
    records: Sequence[Optional[Dict[str, Any]]],
    *,
    today: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """Evaluates provenance TTL freshness across KB records (verified_date + ttl_days vs today).

    Returns:
        {
            "checked_count": int,
            "oldest_verified_date": str | None,
            "stale_record_ids": list[str],
            "needs_live_check": bool,
        }
    """
    ref_today = today or dt.date.today()
    oldest: Optional[dt.date] = None
    stale_ids: List[str] = []
    seen_stale: set[str] = set()
    checked_count = 0

    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        vdate_raw = rec.get("verified_date")
        ttl_raw = rec.get("ttl_days")
        if not vdate_raw or ttl_raw is None:
            continue

        rec_id = str(rec.get("id") or rec.get("name") or rec.get("canonical_name") or "unknown")
        try:
            vdate = dt.date.fromisoformat(str(vdate_raw))
            ttl_days = int(ttl_raw)
        except (TypeError, ValueError):
            if rec_id not in seen_stale:
                seen_stale.add(rec_id)
                stale_ids.append(rec_id)
            continue

        checked_count += 1
        if oldest is None or vdate < oldest:
            oldest = vdate

        expiry_date = vdate + dt.timedelta(days=ttl_days)
        if ref_today > expiry_date:
            if rec_id not in seen_stale:
                seen_stale.add(rec_id)
                stale_ids.append(rec_id)

    return {
        "checked_count": checked_count,
        "oldest_verified_date": oldest.isoformat() if oldest else None,
        "stale_record_ids": stale_ids,
        "needs_live_check": len(stale_ids) > 0,
    }
