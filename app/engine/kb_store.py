"""Read-only, memory-mapped SQLite + FTS5 Knowledge Base query layer for Raahat.

Queries `data/kb.sqlite` (built by `scripts/build_kb.py`) in <2ms using:
  - B-Tree indexes on `(state_norm, district_norm, empanelment_verified)`, `(pincode)`, `(lat, lng)`
  - FTS5 inverted indexes on `hospitals_fts`, `medicines_fts`, `procedures_fts`
  - Exact 6-digit Indian PIN code index (`pincode_lookup`, 5,400+ PINs)

Safety invariant:
  - Curated verified hospitals have `empanelment_verified = 1`.
  - MoHFW National Hospital Directory rows have `empanelment_verified = 0` and NEVER claim
    PM-JAY/state empanelment — they carry an explicit verification note directing users to
    confirm live empanelment at `hospitals.pmjay.gov.in` or helpline `14555`.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import DATA_DIR

KB_SQLITE_PATH: Path = DATA_DIR / "kb.sqlite"

_thread_local = threading.local()

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def kb_available() -> bool:
    return KB_SQLITE_PATH.exists() and KB_SQLITE_PATH.stat().st_size > 0


def _get_conn() -> Optional[sqlite3.Connection]:
    if not kb_available():
        return None
    conn: Optional[sqlite3.Connection] = getattr(_thread_local, "conn", None)
    if conn is not None:
        return conn
    uri = f"file:{KB_SQLITE_PATH.as_posix()}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA mmap_size = 67108864")
        conn.execute("PRAGMA temp_store = MEMORY")
    except sqlite3.Error:
        pass
    _thread_local.conn = conn
    return conn


def _fts_query(text: str, *, operator: str = "AND", max_tokens: int = 6) -> str:
    tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(text or "") if len(t) >= 2]
    if not tokens:
        return ""
    dedup: List[str] = []
    for t in tokens:
        if t not in dedup:
            dedup.append(t)
        if len(dedup) >= max_tokens:
            break
    sep = f" {operator} "
    return sep.join(f'"{t}"*' for t in dedup)


def _row_to_hospital_dict(row: sqlite3.Row) -> Dict[str, Any]:
    raw = row["raw_json"]
    if raw:
        try:
            d = json.loads(raw)
            d["empanelment_verified"] = bool(row["empanelment_verified"])
            return d
        except Exception:
            pass
    specs = [s.strip() for s in str(row["specialties_text"] or "").split("|") if s.strip()]
    schemes = [s.strip() for s in str(row["accepted_schemes_text"] or "").split("|") if s.strip()]
    aliases = [s.strip() for s in str(row["city_aliases_text"] or "").split("|") if s.strip()]
    verified = bool(row["empanelment_verified"])
    return {
        "id": row["id"],
        "name": row["name"],
        "state": row["state"],
        "district": row["district"],
        "pincode": row["pincode"],
        "address": row["address"],
        "helpline": row["phone"],
        "facility_type": row["facility_type"],
        "lat": row["lat"],
        "lng": row["lng"],
        "specialties": specs,
        "accepted_schemes": schemes,
        "city_aliases": aliases,
        "has_jan_aushadhi": bool(row["has_jan_aushadhi"]),
        "has_amrit_pharmacy": bool(row["has_amrit_pharmacy"]),
        "empanelment_verified": verified,
        "source": row["source"],
        "empanelment_note": (
            ""
            if verified
            else "Listed in MoHFW National Hospital Directory — confirm active PM-JAY empanelment at hem.nha.gov.in/search or 14555."
        ),
    }


def _row_to_medicine_dict(row: sqlite3.Row) -> Dict[str, Any]:
    raw = row["raw_json"]
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    return {
        "id": row["id"],
        "pmbi_drug_code": row["drug_code"],
        "generic_salt": row["generic_salt"],
        "strength": row["strength"],
        "pack_size": row["unit_size"],
        "category": row["category"],
        "formulation": row["formulation"],
        "brand_aliases": [],
        "jan_aushadhi_mrp_inr": row["jan_aushadhi_mrp_inr"],
        "branded_mrp_approx_inr": row["branded_mrp_approx_inr"],
        "nppa_ceiling_inr": row["nppa_ceiling_inr"],
        "amrit_eligible": bool(row["amrit_eligible"]),
        "source_id": row["source"],
    }


def resolve_pincode_coords_kb(pincode: str) -> Tuple[Optional[str], Optional[str], Optional[float], Optional[float]]:
    """Exact 6-digit Indian PIN lookup across ~19,300 indexed PINs returning (state, district, lat, lng)."""
    conn = _get_conn()
    if not conn:
        return None, None, None, None
    digits = re.sub(r"\D+", "", str(pincode or ""))
    if len(digits) != 6:
        return None, None, None, None
    row = conn.execute(
        "SELECT state, district, lat, lng FROM pincode_lookup WHERE pincode = ?",
        (digits,),
    ).fetchone()
    if row:
        return (
            str(row["state"]),
            str(row["district"]),
            float(row["lat"]) if row["lat"] is not None else None,
            float(row["lng"]) if row["lng"] is not None else None,
        )
    return None, None, None, None


def resolve_pincode_kb(pincode: str) -> Tuple[Optional[str], Optional[str]]:
    """Exact 6-digit Indian PIN code lookup across ~19,300 indexed PINs (<0.2ms)."""
    st, dist, _, _ = resolve_pincode_coords_kb(pincode)
    return st, dist


def search_medicines_fts_kb(query: str, limit: int = 12) -> List[Dict[str, Any]]:
    """FTS5 search over all 2,572 medicines (curated prioritized first, then PMBI Jan Aushadhi)."""
    conn = _get_conn()
    if not conn:
        return []
    q_and = _fts_query(query, operator="AND", max_tokens=5)
    if not q_and:
        return []
    try:
        rows = conn.execute(
            """
            SELECT m.*
            FROM medicines_fts f
            JOIN medicines m ON m.rowid = f.rowid
            WHERE medicines_fts MATCH ?
            ORDER BY m.curated DESC, bm25(medicines_fts) ASC
            LIMIT ?
            """,
            (q_and, limit),
        ).fetchall()
    except sqlite3.Error:
        rows = []

    if not rows:
        q_or = _fts_query(query, operator="OR", max_tokens=4)
        if q_or and q_or != q_and:
            try:
                rows = conn.execute(
                    """
                    SELECT m.*
                    FROM medicines_fts f
                    JOIN medicines m ON m.rowid = f.rowid
                    WHERE medicines_fts MATCH ?
                    ORDER BY m.curated DESC, bm25(medicines_fts) ASC
                    LIMIT ?
                    """,
                    (q_or, limit),
                ).fetchall()
            except sqlite3.Error:
                rows = []

    return [_row_to_medicine_dict(r) for r in rows]


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _dedup_hospitals(hospitals: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """Removes near-duplicate MoHFW entries like 'Silchar Medical College' vs 'Silchar Medical College (SMCH)'."""
    out: List[Dict[str, Any]] = []
    seen_keys: List[str] = []
    for h in hospitals:
        base = re.sub(r"\([^)]*\)", "", str(h.get("name") or "")).lower()
        key = re.sub(r"[^a-z0-9]+", "", base)
        if not key:
            continue
        if any(key == prev or (len(key) >= 12 and (key in prev or prev in key)) for prev in seen_keys):
            continue
        seen_keys.append(key)
        out.append(h)
        if len(out) >= limit:
            break
    return out


def find_directory_hospitals_kb(
    *,
    state: Optional[str] = None,
    district: Optional[str] = None,
    pincode: Optional[str] = None,
    specialty: Optional[str] = None,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
    limit: int = 3,
    include_unverified: bool = True,
) -> List[Dict[str, Any]]:
    """Indexed lookup across all 30,321 Indian hospitals (curated verified always prioritized first).

    Uses B-Tree indexes on `(lat, lng)` bounding box, `(pincode)`, or `(state_norm, district_norm)`.
    """
    conn = _get_conn()
    if not conn:
        return []

    verified_clause = "" if include_unverified else "AND empanelment_verified = 1"

    # 1. Expanding GPS bounding-box index lookup (~60 km -> ~165 km -> ~330 km for remote NE/Himalayan areas)
    def _gps_search(q_lat: float, q_lng: float, *, include_distance_label: bool = True) -> List[Dict[str, Any]]:
        rows = []
        for delta in (0.55, 1.5, 3.0):
            rows = conn.execute(
                f"""
                SELECT * FROM hospitals
                WHERE lat BETWEEN ? AND ?
                  AND lng BETWEEN ? AND ?
                  {verified_clause}
                ORDER BY empanelment_verified DESC
                LIMIT 300
                """,
                (q_lat - delta, q_lat + delta, q_lng - delta, q_lng + delta),
            ).fetchall()
            if len(rows) >= limit:
                break
        if not rows:
            return []
        scored = []
        spec_l = (specialty or "").strip().lower()
        for r in rows:
            d_km = round(_haversine_km(q_lat, q_lng, float(r["lat"]), float(r["lng"])), 1)
            name_l = str(r["name"] or "").lower()
            is_disp = 1 if ("dispensary" in name_l or "sub centre" in name_l or "sub-centre" in name_l) else 0
            ver_pen = 0 if (r["empanelment_verified"] and d_km <= 50.0) else 1
            gov_pen = 0 if r["facility_type"] in {"Government", "Regional Cancer Centre"} else 1
            spec_pen = 0 if (not spec_l or spec_l in str(r["specialties_text"] or "").lower()) else 1
            h = _row_to_hospital_dict(r)
            if include_distance_label:
                # Only expose ~km when user shared real live GPS coordinates (never from approximate PIN centroids).
                h["distance_km"] = d_km
                h["distance_display"] = f"~{d_km:.1f} km"
                h["beyond_50km"] = d_km > 50.0
            scored.append(((ver_pen, is_disp, spec_pen, round(d_km / 5.0), gov_pen, d_km), h))
        scored.sort(key=lambda x: x[0])
        return _dedup_hospitals([h for _, h in scored], limit)

    if lat is not None and lng is not None:
        return _gps_search(float(lat), float(lng), include_distance_label=True)

    # 2. Exact 6-digit PIN code index lookup
    _HOSP_RANK_SQL = """
        empanelment_verified DESC,
        CASE
            WHEN lower(name) LIKE '%dispensary%' OR lower(name) LIKE '%sub centre%' OR lower(name) LIKE '%sub-centre%' THEN 3
            WHEN lower(name) LIKE '%aiims%' OR lower(name) LIKE '%medical college%' OR lower(name) LIKE '%district hospital%' OR lower(name) LIKE '%civil hospital%' THEN 0
            WHEN facility_type IN ('Government', 'Regional Cancer Centre') THEN 1
            ELSE 2
        END,
        name ASC
    """
    pin_clean = re.sub(r"\D+", "", str(pincode or ""))
    pin_lat: Optional[float] = None
    pin_lng: Optional[float] = None
    if len(pin_clean) == 6:
        rows = conn.execute(
            f"""
            SELECT * FROM hospitals
            WHERE pincode = ? {verified_clause}
            ORDER BY {_HOSP_RANK_SQL}
            LIMIT ?
            """,
            (pin_clean, limit * 3),
        ).fetchall()
        if rows:
            return _dedup_hospitals([_row_to_hospital_dict(r) for r in rows], limit)
        p_st, p_dist, pin_lat, pin_lng = resolve_pincode_coords_kb(pin_clean)
        if p_st and not state:
            state = p_st
        if p_dist and not district:
            district = p_dist

    # 3. Indexed (state_norm, district_norm) lookup — ALWAYS prefer same district before cross-border GPS
    st_n = re.sub(r"\s+", " ", (state or "").strip().lower())
    dist_n = re.sub(r"\s+", " ", (district or "").strip().lower())
    rows = []
    if st_n and dist_n:
        rows = conn.execute(
            f"""
            SELECT * FROM hospitals
            WHERE state_norm = ? AND (district_norm = ? OR district_norm LIKE ?)
              {verified_clause}
            ORDER BY {_HOSP_RANK_SQL}
            LIMIT ?
            """,
            (st_n, dist_n, f"%{dist_n}%", limit * 4),
        ).fetchall()

    # 4. If 0 hospitals in that district (e.g. newly split/remote district like Karimganj or Leh),
    #    fall back to nearest hospitals via PIN centroid GPS (without showing misleading ~km numbers).
    if not rows and pin_lat is not None and pin_lng is not None:
        near = _gps_search(pin_lat, pin_lng, include_distance_label=False)
        if near:
            return near

    if not rows and st_n:
        rows = conn.execute(
            f"""
            SELECT * FROM hospitals
            WHERE state_norm = ? {verified_clause}
            ORDER BY {_HOSP_RANK_SQL}
            LIMIT ?
            """,
            (st_n, limit * 4),
        ).fetchall()

    if not rows:
        return []

    spec_l = (specialty or "").strip().lower()
    if spec_l:
        rows = sorted(
            rows,
            key=lambda r: (
                0 if r["empanelment_verified"] else 1,
                0 if spec_l in str(r["specialties_text"] or "").lower() else 1,
                0 if r["facility_type"] in {"Government", "Regional Cancer Centre"} else 1,
            ),
        )
    return _dedup_hospitals([_row_to_hospital_dict(r) for r in rows], limit)


def lookup_hospital_in_directory_kb(
    hospital_name: str,
    state: Optional[str] = None,
    district: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """FTS5 lookup in the 30,321 hospital directory (used to confirm whether a named hospital
    exists in MoHFW's National Hospital Directory without ever fabricating PM-JAY empanelment)."""
    conn = _get_conn()
    if not conn:
        return None
    q = _fts_query(hospital_name, operator="AND", max_tokens=5)
    if not q:
        return None
    st_n = re.sub(r"\s+", " ", (state or "").strip().lower())
    try:
        if st_n:
            row = conn.execute(
                """
                SELECT h.*
                FROM hospitals_fts f
                JOIN hospitals h ON h.rowid = f.rowid
                WHERE hospitals_fts MATCH ? AND h.state_norm = ?
                ORDER BY h.empanelment_verified DESC, bm25(hospitals_fts) ASC
                LIMIT 1
                """,
                (q, st_n),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT h.*
                FROM hospitals_fts f
                JOIN hospitals h ON h.rowid = f.rowid
                WHERE hospitals_fts MATCH ?
                ORDER BY h.empanelment_verified DESC, bm25(hospitals_fts) ASC
                LIMIT 1
                """,
                (q,),
            ).fetchone()
    except sqlite3.Error:
        row = None
    return _row_to_hospital_dict(row) if row else None


_WELFARE_STOPWORDS = {
    "what", "which", "where", "when", "how", "can", "could", "would", "should", "will",
    "have", "has", "had", "for", "from", "with", "about", "that", "this", "there", "their",
    "they", "them", "your", "please", "tell", "give", "show", "find", "need", "want",
    "help", "get", "any", "all", "are", "the", "and", "but", "not", "you", "our", "who",
    "scheme", "schemes", "yojana", "government", "govt", "india", "indian", "state",
    "available", "eligible", "eligibility", "apply", "benefits", "benefit", "health",
    "healthcare", "medical", "patient", "family", "live", "living", "resident", "person",
    "people", "someone", "anyone", "some", "more", "best", "good", "free", "father",
    "brother", "sister", "husband", "wife", "son", "daughter", "diagnosed", "suffering",
    "looking", "relief", "money", "cost", "price", "treatment", "needs", "wants",
}


def search_welfare_schemes_kb(
    query: str,
    *,
    state: Optional[str] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """On-demand Tier-2 FTS5 search across 400+ official myScheme.gov.in Health & Wellness schemes.

    Filters to Central ('all') + user's state when `state` is known, keeping normal
    hospital-bill turns completely uncluttered while unlocking niche caste, gender,
    disability, maternity, nutrition, and occupational welfare schemes in <2ms.
    """
    conn = _get_conn()
    if not conn or not query:
        return []

    raw_tokens = [t.lower() for t in _FTS_TOKEN_RE.findall(query) if len(t) >= 2]
    state_tokens = set(re.findall(r"[a-z]+", (state or "").lower()))
    kept: List[str] = []
    for tok in raw_tokens:
        if tok in _WELFARE_STOPWORDS or tok in state_tokens:
            continue
        if tok not in kept:
            kept.append(tok)
        if len(kept) >= 6:
            break
    if not kept:
        return []

    # Try strict AND first for top precision, then OR fallback for multi-word natural queries
    fts_queries = [" AND ".join(f'"{t}"*' for t in kept[:4])]
    if len(kept) >= 2:
        fts_queries.append(" OR ".join(f'"{t}"*' for t in kept[:6]))

    st_n = re.sub(r"\s+", " ", (state or "").strip().lower())
    wants_defence = bool(
        re.search(
            r"\b(army|defence|defense|veteran|ex-?servicem[ae]n|military|navy|air\s*force|armed\s*forces|sainik|affdf)\b",
            query,
            re.IGNORECASE,
        )
    )
    rows: List[sqlite3.Row] = []
    seen_slugs: set[str] = set()
    fetch_cap = max(limit * 4, 12)

    for fts_q in fts_queries:
        if len(rows) >= fetch_cap:
            break
        try:
            if st_n:
                cur = conn.execute(
                    """
                    SELECT w.*, bm25(welfare_schemes_fts) AS rank
                    FROM welfare_schemes_fts f
                    JOIN welfare_schemes w ON w.id = f.rowid
                    WHERE welfare_schemes_fts MATCH ?
                      AND (w.states_norm = 'all' OR w.states_norm LIKE ?)
                    ORDER BY
                      (rank - CASE WHEN w.states_norm LIKE ? THEN 1.5 ELSE 0.0 END) ASC
                    LIMIT ?
                    """,
                    (fts_q, f"%{st_n}%", f"%{st_n}%", fetch_cap),
                )
            else:
                cur = conn.execute(
                    """
                    SELECT w.*, bm25(welfare_schemes_fts) AS rank
                    FROM welfare_schemes_fts f
                    JOIN welfare_schemes w ON w.id = f.rowid
                    WHERE welfare_schemes_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (fts_q, fetch_cap),
                )
            for row in cur.fetchall():
                slug = str(row["slug"])
                if slug in seen_slugs:
                    continue
                seen_slugs.add(slug)
                rows.append(row)
                if len(rows) >= fetch_cap:
                    break
        except sqlite3.Error:
            continue

    if not wants_defence and rows:
        def _civilian_priority(r: sqlite3.Row) -> Tuple[int, float]:
            blob = (
                f"{r['slug']} {r['name']} {r['short_title'] or ''} "
                f"{r['ministry'] or ''} {r['target_groups_text'] or ''}"
            ).lower()
            is_def = 1 if any(
                k in blob
                for k in ("ex-servicemen", "ex servicemen", "affdf", "armed forces", "kendriya sainik", "ministry of defence")
            ) else 0
            return (is_def, float(r["rank"] or 0.0))

        rows.sort(key=_civilian_priority)

    results: List[Dict[str, Any]] = []
    for row in rows[:limit]:
        results.append(
            {
                "slug": row["slug"],
                "name": row["name"],
                "short_title": row["short_title"] or "",
                "level": row["level"] or "",
                "states": row["states_text"] or "ALL",
                "ministry": row["ministry"] or "",
                "categories": row["categories_text"] or "",
                "tags": row["tags_text"] or "",
                "brief_description": row["brief_description"] or "",
                "benefits": row["benefits_text"] or "",
                "eligibility": row["eligibility_text"] or "",
                "exclusions": row["exclusions_text"] or "",
                "official_url": row["official_url"] or f"https://www.myscheme.gov.in/schemes/{row['slug']}",
                "source": f"myScheme.gov.in (snapshot {row['snapshot_date'] or '2026-12-04'})",
            }
        )
    return results


def find_special_network_hospitals_kb(
    network: str,
    *,
    state: Optional[str] = None,
    district: Optional[str] = None,
    town_hint: Optional[str] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Looks up official Special-Network hospitals (railways, esic, cghs_echs, swasthya_sathi)
    in data/kb.sqlite, prioritizing exact district/city matches before state-level matches."""
    conn = _get_conn()
    if not conn or not network:
        return []
    net = network.strip().lower()
    st_n = re.sub(r"\s+", " ", (state or "").strip().lower())
    dist_n = re.sub(r"\s+", " ", (district or "").strip().lower())
    hint_l = (town_hint or "").strip().lower()

    try:
        if st_n:
            rows = conn.execute(
                "SELECT * FROM special_network_hospitals WHERE network = ? AND state_norm = ?",
                (net, st_n),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM special_network_hospitals WHERE network = ?",
                (net,),
            ).fetchall()
    except sqlite3.Error:
        return []

    if not rows and dist_n:
        try:
            rows = conn.execute(
                "SELECT * FROM special_network_hospitals WHERE network = ? AND district_norm LIKE ?",
                (net, f"%{dist_n}%"),
            ).fetchall()
        except sqlite3.Error:
            return []

    def _score(r: sqlite3.Row) -> Tuple[int, int, str]:
        d_norm = str(r["district_norm"] or "")
        n_low = str(r["name"] or "").lower()
        dist_pen = 0 if (dist_n and (dist_n in d_norm or d_norm in dist_n or dist_n in n_low)) else 1
        hint_pen = 0 if (hint_l and any(tok in n_low or tok in d_norm for tok in re.findall(r"[a-z]{4,}", hint_l))) else 1
        return (dist_pen, hint_pen, n_low)

    ranked = sorted(rows, key=_score)[:limit]
    out: List[Dict[str, Any]] = []
    for r in ranked:
        label = str(r["network_label"] or net.upper())
        out.append(
            {
                "id": f"snh_{net}_{r['id']}",
                "name": r["name"],
                "state": r["state"],
                "district": r["district"],
                "pincode": "",
                "address": f"{r['district']}, {r['state']}",
                "helpline": r["helpline"] or "",
                "facility_type": r["facility_type"],
                "type": r["facility_type"],
                "lat": None,
                "lng": None,
                "accepted_schemes": [label],
                "schemes": [label],
                "empanelment_verified": True,
                "special_network": net,
                "empanelment_note": r["note"] or "",
                "source": f"Official {label} Hospital Directory (kb.sqlite)",
                "maps_url": r["maps_url"] or "",
            }
        )
    return out


def get_kb_stats() -> Dict[str, Any]:
    conn = _get_conn()
    if not conn:
        return {"available": False}
    meta = dict(conn.execute("SELECT key, value FROM kb_meta").fetchall())
    return {
        "available": True,
        "path": str(KB_SQLITE_PATH),
        "size_mb": round(KB_SQLITE_PATH.stat().st_size / (1024 * 1024), 2),
        **meta,
    }
