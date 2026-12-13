"""Ingest official myScheme.gov.in Health & Wellness schemes into data/kb.sqlite (Tier-2 FTS5 index).

Architecture:
  - Tier 1 (data/schemes.json): 57 hot deterministic hospitalization & medical-relief schemes across all 36 States/UTs.
  - Tier 2 (data/kb.sqlite `welfare_schemes` + `welfare_schemes_fts`): 400+ official myScheme.gov.in
    Health, Wellness, Maternity, Disability, Nutrition, Caste/Tribe & Worker-Welfare schemes indexed
    with SQLite FTS5 for zero-bloat, sub-2ms on-demand retrieval + progressive disclosure.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
KB_SQLITE_PATH = BASE_DIR / "data" / "kb.sqlite"


def _clean_md(text: Any, max_len: int = 900) -> str:
    if not text:
        return ""
    s = str(text)
    # Strip markdown links/images while keeping label text
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"[#*_`>|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rsplit(" ", 1)[0] + "…"
    return s


def _flatten_rich_nodes(nodes: Any, max_len: int = 900) -> str:
    parts: List[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            parts.append(obj)
        elif isinstance(obj, dict):
            if "text" in obj and isinstance(obj["text"], str):
                parts.append(obj["text"])
            for v in obj.values():
                if isinstance(v, (list, dict)):
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(nodes)
    return _clean_md(" ".join(parts), max_len=max_len)


def _extract_label(obj: Any) -> str:
    if isinstance(obj, dict):
        return str(obj.get("label") or obj.get("value") or "").strip()
    return str(obj or "").strip()


def _extract_list_labels(val: Any) -> List[str]:
    if not isinstance(val, list):
        lbl = _extract_label(val)
        return [lbl] if lbl else []
    out: List[str] = []
    for item in val:
        lbl = _extract_label(item)
        if lbl and lbl not in out:
            out.append(lbl)
    return out


def _normalize_state_name(st: str) -> str:
    s = re.sub(r"\s+", " ", (st or "").strip())
    low = s.lower()
    aliases = {
        "andaman & nicobar islands": "Andaman and Nicobar Islands",
        "jammu & kashmir": "Jammu and Kashmir",
        "dadra & nagar haveli and daman & diu": "Dadra and Nagar Haveli and Daman and Diu",
        "the dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
        "nct of delhi": "Delhi",
        "orissa": "Odisha",
        "pondicherry": "Puducherry",
        "all": "ALL",
    }
    return aliases.get(low, s)


def parse_myscheme_json(path: Path) -> Dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    slug = str(raw.get("_slug") or raw.get("slug") or path.stem).strip()
    snapshot = str(raw.get("_snapshot") or "2026-12-04").strip()
    lst = raw.get("_list") or {}
    en = raw.get("en") or {}
    basic = en.get("basicDetails") or {}
    content = en.get("schemeContent") or {}
    elig = en.get("eligibilityCriteria") or {}

    name = re.sub(r"\s+", " ", str(basic.get("schemeName") or slug).strip())
    short_title = re.sub(r"\s+", " ", str(basic.get("schemeShortTitle") or "").strip())
    level = _extract_label(basic.get("level") or lst.get("level") or "Central")
    if level.lower().startswith("state"):
        level = "State"
    elif level.lower().startswith("central"):
        level = "Central"

    raw_states = lst.get("beneficiaryState") or _extract_list_labels(basic.get("state"))
    states: List[str] = []
    for st in raw_states or []:
        ns = _normalize_state_name(str(st))
        if ns and ns not in states:
            states.append(ns)
    if not states or level == "Central":
        if "ALL" not in states and level == "Central":
            states = ["ALL"]
        elif not states:
            states = ["ALL"]

    ministry = _extract_label(basic.get("nodalMinistryName") or basic.get("nodalDepartmentName") or "")
    categories = _extract_list_labels(basic.get("schemeCategory") or lst.get("schemeCategory"))
    subcategories = _extract_list_labels(basic.get("schemeSubCategory"))
    tags = [str(t).strip() for t in (basic.get("tags") or lst.get("tags") or []) if str(t).strip()]
    target_groups = _extract_list_labels(basic.get("targetBeneficiaries") or lst.get("schemeFor"))

    brief = _clean_md(content.get("briefDescription") or "", max_len=450)
    benefits = _clean_md(content.get("benefits_md") or "", max_len=700) or _flatten_rich_nodes(
        content.get("benefits"), max_len=700
    )
    eligibility = _clean_md(elig.get("eligibilityDescription_md") or "", max_len=700) or _flatten_rich_nodes(
        elig.get("eligibilityDescription"), max_len=700
    )
    exclusions = _clean_md(content.get("exclusions_md") or "", max_len=400) or _flatten_rich_nodes(
        content.get("exclusions"), max_len=400
    )

    official_url = f"https://www.myscheme.gov.in/schemes/{slug}"
    states_norm = "|".join(s.lower() for s in states)

    return {
        "slug": slug,
        "name": name,
        "short_title": short_title,
        "level": level,
        "states": states,
        "states_norm": states_norm,
        "states_text": ", ".join(states),
        "ministry": ministry,
        "categories": categories,
        "categories_text": " | ".join(categories + subcategories),
        "tags": tags,
        "tags_text": " ".join(tags),
        "target_groups_text": " | ".join(target_groups),
        "brief_description": brief,
        "benefits_text": benefits,
        "eligibility_text": eligibility,
        "exclusions_text": exclusions,
        "official_url": official_url,
        "snapshot_date": snapshot,
    }


_EXCLUDED_NON_HUMAN_CATS = (
    "agriculture",
    "animal husbandry",
    "education & learning",
    "business & entrepreneurship",
    "housing & shelter",
    "sports & culture",
    "travel & tourism",
    "transport & infrastructure",
    "science, it & communications",
    "public safety,law & justice",
)

_EXCLUDED_TITLE_RE = re.compile(
    r"\b(soil\s+health|pregnant\s+animal|livestock|cattle|poultry|veterinary|fodder|crop|"
    r"medical\s+and\s+engineering|medical,?\s*engineering|mbbs|medical\s+graduate|"
    r"medical\s+post\s+graduate|coaching|scholarship|hostel|educational\s+instrument|"
    r"education\s+loan|adarsh\s+gram|maternity\s+loan|cooperative\s+banks?)\b",
    re.IGNORECASE,
)


def is_genuine_human_health_scheme(rec: Dict[str, Any]) -> bool:
    cats_low = rec["categories_text"].lower()
    name_low = rec["name"].lower()
    slug_low = str(rec.get("slug") or "").lower()
    if slug_low == "dccbfml" or _EXCLUDED_TITLE_RE.search(name_low):
        return False
    # 1. Always keep official myScheme "Health & Wellness" schemes
    if "health & wellness" in cats_low:
        return True
    # 2. For adjacent welfare categories (Social welfare, Women & Child, Labour/BOCW),
    #    exclude agriculture/education/business/housing noise
    if any(bad in cats_low for bad in _EXCLUDED_NON_HUMAN_CATS):
        return False
    return any(
        good in cats_low
        for good in ("social welfare", "women and child", "skills & employment", "disability", "maternity", "pregnancy")
    )


def ingest_into_sqlite(json_dir: Path, db_path: Path = KB_SQLITE_PATH) -> int:
    files = sorted(json_dir.glob("*.json"))
    all_records = [parse_myscheme_json(p) for p in files]
    records = [r for r in all_records if is_genuine_human_health_scheme(r)]
    dropped = len(all_records) - len(records)
    print(f"Filtered myScheme catalog: kept {len(records)} genuine human health/welfare schemes (dropped {dropped} non-health/agriculture/education rows)")

    conn = sqlite3.connect(db_path.as_posix())
    try:
        conn.execute("DROP TABLE IF EXISTS welfare_schemes_fts")
        conn.execute("DROP TABLE IF EXISTS welfare_schemes")
        conn.execute(
            """
            CREATE TABLE welfare_schemes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slug TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                short_title TEXT,
                level TEXT,
                states_norm TEXT,
                states_text TEXT,
                ministry TEXT,
                categories_text TEXT,
                tags_text TEXT,
                target_groups_text TEXT,
                brief_description TEXT,
                benefits_text TEXT,
                eligibility_text TEXT,
                exclusions_text TEXT,
                official_url TEXT,
                snapshot_date TEXT
            )
            """
        )
        conn.execute("CREATE INDEX idx_welfare_level ON welfare_schemes(level)")
        conn.execute("CREATE INDEX idx_welfare_states_norm ON welfare_schemes(states_norm)")

        conn.execute(
            """
            CREATE VIRTUAL TABLE welfare_schemes_fts USING fts5(
                name,
                short_title,
                states_text,
                ministry,
                categories_text,
                tags_text,
                target_groups_text,
                brief_description,
                benefits_text,
                eligibility_text,
                content='welfare_schemes',
                content_rowid='id',
                tokenize='porter unicode61'
            )
            """
        )

        for r in records:
            conn.execute(
                """
                INSERT INTO welfare_schemes (
                    slug, name, short_title, level, states_norm, states_text, ministry,
                    categories_text, tags_text, target_groups_text,
                    brief_description, benefits_text, eligibility_text, exclusions_text,
                    official_url, snapshot_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r["slug"],
                    r["name"],
                    r["short_title"],
                    r["level"],
                    r["states_norm"],
                    r["states_text"],
                    r["ministry"],
                    r["categories_text"],
                    r["tags_text"],
                    r["target_groups_text"],
                    r["brief_description"],
                    r["benefits_text"],
                    r["eligibility_text"],
                    r["exclusions_text"],
                    r["official_url"],
                    r["snapshot_date"],
                ),
            )

        conn.execute("INSERT INTO welfare_schemes_fts(welfare_schemes_fts) VALUES('rebuild')")
        conn.execute(
            "INSERT OR REPLACE INTO kb_meta(key, value) VALUES('welfare_schemes_count', ?)",
            (str(len(records)),),
        )
        conn.execute(
            "INSERT OR REPLACE INTO kb_meta(key, value) VALUES('welfare_schemes_source', 'myscheme.gov.in (snapshot 2026-12-04)')"
        )
        conn.commit()
    finally:
        conn.close()
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json-dir",
        type=Path,
        required=True,
        help="Directory containing myScheme JSON files",
    )
    parser.add_argument("--db", type=Path, default=KB_SQLITE_PATH)
    args = parser.parse_args()
    count = ingest_into_sqlite(args.json_dir, args.db)
    print(f"Indexed {count} official myScheme Health & Wellness schemes into {args.db}")


if __name__ == "__main__":
    main()
