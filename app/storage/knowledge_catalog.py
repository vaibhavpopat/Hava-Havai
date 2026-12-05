from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import date, datetime, time as day_time, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.config import DATA_DIR, get_settings

logger = logging.getLogger(__name__)
_STATE_CODES = {
    "Andhra Pradesh":"IN-AP", "Arunachal Pradesh":"IN-AR", "Assam":"IN-AS", "Bihar":"IN-BR",
    "Chhattisgarh":"IN-CT", "Goa":"IN-GA", "Gujarat":"IN-GJ", "Haryana":"IN-HR",
    "Himachal Pradesh":"IN-HP", "Jharkhand":"IN-JH", "Karnataka":"IN-KA", "Kerala":"IN-KL",
    "Madhya Pradesh":"IN-MP", "Maharashtra":"IN-MH", "Manipur":"IN-MN", "Meghalaya":"IN-ML",
    "Mizoram":"IN-MZ", "Nagaland":"IN-NL", "Odisha":"IN-OD", "Punjab":"IN-PB", "Rajasthan":"IN-RJ",
    "Sikkim":"IN-SK", "Tamil Nadu":"IN-TN", "Telangana":"IN-TG", "Tripura":"IN-TR",
    "Uttar Pradesh":"IN-UP", "Uttarakhand":"IN-UT", "West Bengal":"IN-WB",
    "Andaman and Nicobar Islands":"IN-AN", "Chandigarh":"IN-CH",
    "Dadra and Nagar Haveli and Daman and Diu":"IN-DH", "NCT of Delhi":"IN-DL",
    "Delhi":"IN-DL", "Jammu and Kashmir":"IN-JK", "Ladakh":"IN-LA",
    "Lakshadweep":"IN-LD", "Puducherry":"IN-PY",
}


class KnowledgeCatalog:
    """PostgreSQL access for Raahat's catalog and its indexed lookup path."""

    def __init__(self, database_url: str) -> None:
        if not database_url.strip():
            raise ValueError("DATABASE_URL is required for the knowledge catalog")
        self.database_url = database_url.strip()
        if self.database_url.startswith("postgres://"):
            self.database_url = "postgresql://" + self.database_url[len("postgres://"):]

    def connect(self):
        return psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=10)

    def initialize(self, data_dir: Path = DATA_DIR) -> int:
        schema = Path(__file__).resolve().parents[2] / "migrations" / "001_initial_schema.sql"
        schema_sql = "\n".join(
            line for line in schema.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("--")
        )
        with self.connect() as conn:
            for statement in [schema_sql]:
                if statement.strip():
                    conn.execute(statement)
        return self._seed_legacy_catalogs(data_dir)

    def _seed_legacy_catalogs(self, data_dir: Path) -> int:
        """One-time, conflict-safe migration of the current catalog into PostgreSQL."""
        specs = (
            ("schemes.json", "schemes", "scheme"),
            ("hospitals.json", "hospitals", "hospital"),
            ("medicines.json", "medicines", "medicine"),
            ("procedures.json", "procedures", "procedure"),
            ("playbooks.json", "playbooks", "playbook"),
            ("sources.json", "sources", "source"),
        )
        items: List[tuple[Any, ...]] = []
        source_items: List[tuple[Any, ...]] = []
        metadata_items: List[tuple[Any, ...]] = []
        for filename, collection, category in specs:
            file_path = data_dir / filename
            if not file_path.exists():
                continue
            document = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(document.get("metadata"), dict):
                metadata_items.append((category, Jsonb(document["metadata"])))
            for item in document.get(collection, []):
                if not isinstance(item, dict):
                    continue
                if category == "source":
                    source_items.append(self._source_values(item))
                    continue
                record_id = self._record_id(category, item)
                name = str(item.get("name") or item.get("canonical_name") or item.get("generic_salt") or item.get("id") or record_id)
                state = item.get("state")
                if category == "scheme" and item.get("scope") == "State":
                    states = item.get("states") or []
                    state = states[0] if len(states) == 1 and states[0] != "ALL" else None
                verified_at, expires_at = self._freshness(item)
                status = str(item.get("verification_status") or "verified")
                if status not in {"pending", "verified", "rejected", "needs_human_review", "expired"}:
                    status = "needs_human_review"
                items.append((record_id, category, name, _STATE_CODES.get(str(state), None), state,
                    item.get("district"), item.get("source_id"), verified_at, expires_at,
                    status, self._search_text(item), Jsonb(item), "legacy_json"))
        with self.connect() as conn:
            cur = conn.cursor()
            if metadata_items:
                cur.executemany("INSERT INTO kb_catalog_metadata (category,payload) VALUES (%s,%s) ON CONFLICT(category) DO NOTHING", metadata_items)
            if source_items:
                cur.executemany("""INSERT INTO kb_sources
                    (source_id,name,publisher,base_domain,source_url,jurisdiction_code,jurisdiction_scope,source_type,categories,trust_level)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(source_id) DO NOTHING""", source_items)
            if items:
                cur.executemany("""INSERT INTO kb_catalog_records
                    (record_id,category,name,jurisdiction_code,state,district,source_id,verified_at,expires_at,verification_status,search_text,payload,origin)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(record_id) DO NOTHING""", items)
            total = conn.execute("SELECT count(*) AS count FROM kb_catalog_records").fetchone()["count"]
        logger.info("PostgreSQL catalog seed complete (%s catalog records)", total)
        return int(total)

    @staticmethod
    def _source_values(item: Dict[str, Any]) -> tuple[Any, ...]:
        geography = str(item.get("geography") or "National")
        code = _STATE_CODES.get(geography)
        scope = "national" if geography.lower() == "national" else "state" if code else "commercial"
        trust = str(item.get("trust_level") or "commercial")
        source_type = "regulator" if "regulator" in trust else "public_sector" if "psu" in trust else "government" if trust.startswith("official_") else "commercial"
        return (str(item.get("source_id") or item.get("id") or "unknown"), str(item.get("name") or "Unnamed source"),
            str(item.get("publisher") or ""), str(item.get("base_domain") or ""), str(item.get("url") or ""),
            code, scope, source_type, list(item.get("categories") or []), trust)

    def load(self, category: str) -> Dict[str, Any]:
        with self.connect() as conn:
            meta = conn.execute("SELECT payload FROM kb_catalog_metadata WHERE category=%s", (category,)).fetchone()
            rows = conn.execute("SELECT payload FROM kb_catalog_records WHERE category=%s AND is_active=TRUE ORDER BY name", (category,)).fetchall()
        collection = {"scheme":"schemes", "hospital":"hospitals", "medicine":"medicines", "procedure":"procedures", "playbook":"playbooks", "source":"sources"}.get(category, category + "s")
        return {"metadata": dict(meta["payload"]) if meta else {}, collection: [dict(row["payload"]) for row in rows]}

    def search(self, category: str, *, state: Optional[str] = None, district: Optional[str] = None,
        query: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        clauses = ["category=%s", "is_active=TRUE"]
        params: List[Any] = [category]
        if state:
            clauses.append("(lower(state)=lower(%s) OR payload->'states' ? %s OR payload->'states' ? 'ALL')")
            params.extend([state, state])
        if district:
            clauses.append("lower(district)=lower(%s)")
            params.append(district)
        if query and query.strip():
            clauses.append("to_tsvector('simple',search_text) @@ websearch_to_tsquery('simple',%s)")
            params.append(query.strip()[:240])
        params.append(max(1, min(int(limit), 2000)))
        sql = "SELECT payload FROM kb_catalog_records WHERE " + " AND ".join(clauses) + " ORDER BY name LIMIT %s"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row["payload"]) for row in rows]

    @staticmethod
    def _record_id(category: str, item: Dict[str, Any]) -> str:
        key = str(item.get("id") or "-".join(str(item.get(k) or "") for k in ("name", "state", "district")))
        slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")[:120]
        return f"{category}:{slug or hashlib.sha256(key.encode()).hexdigest()[:16]}"

    @staticmethod
    def _freshness(item: Dict[str, Any]):
        try:
            verified = datetime.combine(date.fromisoformat(str(item["verified_date"])), day_time.min, tzinfo=timezone.utc)
            ttl = max(1, min(int(item.get("ttl_days", 30)), 3650))
            return verified, verified + timedelta(days=ttl)
        except (KeyError, TypeError, ValueError):
            return None, None

    @staticmethod
    def _search_text(value: Any) -> str:
        parts: List[str] = []
        def walk(item: Any) -> None:
            if isinstance(item, dict):
                for child in item.values():
                    walk(child)
            elif isinstance(item, list):
                for child in item:
                    walk(child)
            elif isinstance(item, (str, int, float)) and not isinstance(item, bool):
                parts.append(str(item))
        walk(value)
        return " ".join(parts)[:12000]


_catalog: Optional[KnowledgeCatalog] = None
_initialized = False


def get_catalog() -> KnowledgeCatalog:
    global _catalog, _initialized
    if _catalog is None:
        _catalog = KnowledgeCatalog(get_settings().database_url)
    if not _initialized:
        _catalog.initialize()
        _initialized = True
    return _catalog


def load_catalog(category: str) -> Dict[str, Any]:
    return get_catalog().load(category)
