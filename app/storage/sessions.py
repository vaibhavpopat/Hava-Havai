from __future__ import annotations

import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional


DEFAULT_SLOTS_TEMPLATE: Dict[str, Any] = {
    "procedure_id": None,
    "procedure": None,
    "quote_inr": None,
    "state": None,
    "district": None,
    "hospital_name": None,
    "hospital_verified": False,
    "age": None,
    "is_opd_only": False,
    "ration_card": None,
    "ration_card_type": None,
    "occupation_group": None,
    "has_ayushman_card": None,
    "medicines": [],
}


def _medicine_dedup_key(item: Any) -> str:
    if isinstance(item, dict):
        parts = [
            str(item.get("generic_salt") or "").strip().lower(),
            str(item.get("brand") or "").strip().lower(),
            str(item.get("dose") or "").strip().lower(),
        ]
        return "|".join(parts)
    return str(item).strip().lower()


def merge_slots_non_destructive(
    existing: Optional[Dict[str, Any]],
    updates: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merges slot updates without EVER overwriting existing non-null values with null/empty."""
    merged: Dict[str, Any] = dict(DEFAULT_SLOTS_TEMPLATE)
    merged["medicines"] = []
    seen_med_keys: set[str] = set()

    def _apply(src: Optional[Dict[str, Any]]) -> None:
        if not src:
            return
        # Support canonical keys + legacy aliases cleanly
        alias_map = {
            "patient_age": "age",
            "has_ration_card": "ration_card",
            "quoted_amount_inr": "quote_inr",
            "normalized_procedure": "procedure",
            "diagnosis_or_procedure": "procedure",
        }
        for raw_k, v in src.items():
            k = alias_map.get(raw_k, raw_k)
            if k == "medicines":
                if isinstance(v, list):
                    for m in v:
                        if isinstance(m, dict):
                            clean_dict = {
                                mk: (str(mv).strip() or None)
                                for mk, mv in m.items()
                                if mk in {"brand", "generic_salt", "dose"} and mv is not None
                            }
                            if not any(clean_dict.values()):
                                continue
                            key = _medicine_dedup_key(clean_dict)
                            if key and key not in seen_med_keys:
                                seen_med_keys.add(key)
                                merged["medicines"].append(clean_dict)
                        else:
                            m_clean = str(m).strip()
                            key = _medicine_dedup_key(m_clean)
                            if m_clean and key not in seen_med_keys:
                                seen_med_keys.add(key)
                                merged["medicines"].append(m_clean)
                continue
            if v is None or v == "":
                continue
            merged[k] = v

    _apply(existing)
    _apply(updates)
    return merged


class SessionStore:
    """SQLite-backed persistent state machine store with non-destructive slot merging."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    phone TEXT PRIMARY KEY,
                    stage TEXT NOT NULL DEFAULT 'INTAKE',
                    lang_code TEXT NOT NULL DEFAULT 'hi-IN',
                    doc_json TEXT,
                    slots_json TEXT NOT NULL DEFAULT '{}',
                    asked_slots_json TEXT NOT NULL DEFAULT '[]',
                    pending_slot TEXT,
                    audit_result_json TEXT,
                    eligibility_result_json TEXT,
                    history_json TEXT NOT NULL DEFAULT '[]',
                    last_card_token TEXT,
                    disclaimer_shown INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            migrations = [
                ("disclaimer_shown", "INTEGER NOT NULL DEFAULT 0"),
                ("stage", "TEXT NOT NULL DEFAULT 'INTAKE'"),
                ("asked_slots_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("pending_slot", "TEXT"),
                ("audit_result_json", "TEXT"),
                ("eligibility_result_json", "TEXT"),
            ]
            for col_name, col_def in migrations:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE sessions ADD COLUMN {col_name} {col_def}")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_messages (
                    message_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_cards (
                    token TEXT PRIMARY KEY,
                    phone TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    card_token TEXT,
                    category TEXT NOT NULL,
                    entity_name TEXT,
                    details TEXT,
                    created_at REAL NOT NULL
                )
                """
            )

    def mark_message_processed(self, message_id: str) -> bool:
        """Returns True if message_id is new and marked processed; False if duplicate."""
        if not message_id:
            return True
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO processed_messages (message_id, created_at) VALUES (?, ?)",
                (message_id, time.time()),
            )
            return cur.rowcount == 1

    def get_session(self, phone: str) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE phone = ?", (phone,)
            ).fetchone()
            if not row:
                now = time.time()
                default_slots = merge_slots_non_destructive(None, None)
                conn.execute(
                    """
                    INSERT INTO sessions (
                        phone, stage, lang_code, doc_json, slots_json,
                        asked_slots_json, pending_slot, audit_result_json,
                        eligibility_result_json, history_json, disclaimer_shown, updated_at
                    )
                    VALUES (?, 'INTAKE', 'hi-IN', NULL, ?, '[]', NULL, NULL, NULL, '[]', 0, ?)
                    """,
                    (phone, json.dumps(default_slots, ensure_ascii=False), now),
                )
                return {
                    "phone": phone,
                    "stage": "INTAKE",
                    "lang": "hi-IN",
                    "lang_code": "hi-IN",
                    "doc": None,
                    "slots": default_slots,
                    "asked_slots": [],
                    "pending_slot": None,
                    "audit_result": None,
                    "eligibility_result": None,
                    "history": [],
                    "last_card_token": None,
                    "disclaimer_shown": False,
                    "updated_at": now,
                }
            raw_slots = json.loads(row["slots_json"]) if row["slots_json"] else {}
            return {
                "phone": row["phone"],
                "stage": row["stage"] or "INTAKE",
                "lang": row["lang_code"],
                "lang_code": row["lang_code"],
                "doc": json.loads(row["doc_json"]) if row["doc_json"] else None,
                "slots": merge_slots_non_destructive(raw_slots, None),
                "asked_slots": json.loads(row["asked_slots_json"]) if row["asked_slots_json"] else [],
                "pending_slot": row["pending_slot"],
                "audit_result": json.loads(row["audit_result_json"]) if row["audit_result_json"] else None,
                "eligibility_result": (
                    json.loads(row["eligibility_result_json"])
                    if row["eligibility_result_json"]
                    else None
                ),
                "history": json.loads(row["history_json"]) if row["history_json"] else [],
                "last_card_token": row["last_card_token"],
                "disclaimer_shown": bool(row["disclaimer_shown"]),
                "updated_at": row["updated_at"],
            }

    def save_session(
        self,
        phone: str,
        *,
        stage: Optional[str] = None,
        lang_code: Optional[str] = None,
        doc: Optional[Dict[str, Any]] = None,
        update_doc: bool = False,
        slots: Optional[Dict[str, Any]] = None,
        asked_slots: Optional[List[str]] = None,
        pending_slot: Optional[str] = None,
        update_pending_slot: bool = False,
        audit_result: Optional[Dict[str, Any]] = None,
        update_audit_result: bool = False,
        eligibility_result: Optional[Dict[str, Any]] = None,
        update_eligibility_result: bool = False,
        history: Optional[List[Dict[str, str]]] = None,
        last_card_token: Optional[str] = None,
        disclaimer_shown: Optional[bool] = None,
    ) -> Dict[str, Any]:
        current = self.get_session(phone)
        new_stage = stage or current["stage"]
        new_lang = lang_code or current["lang_code"]
        new_doc = doc if update_doc else current["doc"]
        new_slots = merge_slots_non_destructive(current["slots"], slots)
        if asked_slots is not None:
            # Preserve unique ordered list
            new_asked = list(dict.fromkeys(asked_slots))
        else:
            new_asked = list(current["asked_slots"])
        new_pending = pending_slot if update_pending_slot else current["pending_slot"]
        new_audit = audit_result if update_audit_result else current["audit_result"]
        new_elig = eligibility_result if update_eligibility_result else current["eligibility_result"]
        new_history = history[-12:] if history is not None else current["history"]
        new_token = last_card_token or current["last_card_token"]
        new_disclaimer = (
            bool(disclaimer_shown)
            if disclaimer_shown is not None
            else bool(current["disclaimer_shown"])
        )
        now = time.time()

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET stage = ?, lang_code = ?, doc_json = ?, slots_json = ?,
                    asked_slots_json = ?, pending_slot = ?, audit_result_json = ?,
                    eligibility_result_json = ?, history_json = ?,
                    last_card_token = ?, disclaimer_shown = ?, updated_at = ?
                WHERE phone = ?
                """,
                (
                    new_stage,
                    new_lang,
                    json.dumps(new_doc, ensure_ascii=False) if new_doc else None,
                    json.dumps(new_slots, ensure_ascii=False),
                    json.dumps(new_asked, ensure_ascii=False),
                    new_pending,
                    json.dumps(new_audit, ensure_ascii=False) if new_audit else None,
                    json.dumps(new_elig, ensure_ascii=False) if new_elig else None,
                    json.dumps(new_history, ensure_ascii=False),
                    new_token,
                    1 if new_disclaimer else 0,
                    now,
                    phone,
                ),
            )
        return {
            "phone": phone,
            "stage": new_stage,
            "lang": new_lang,
            "lang_code": new_lang,
            "doc": new_doc,
            "slots": new_slots,
            "asked_slots": new_asked,
            "pending_slot": new_pending,
            "audit_result": new_audit,
            "eligibility_result": new_elig,
            "history": new_history,
            "last_card_token": new_token,
            "disclaimer_shown": new_disclaimer,
            "updated_at": now,
        }

    def reset_session(self, phone: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE phone = ?", (phone,))

    def save_audit_card(self, phone: str, payload: Dict[str, Any]) -> str:
        token = secrets.token_urlsafe(8)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_cards (token, phone, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (token, phone, json.dumps(payload, ensure_ascii=False), time.time()),
            )
        return token

    def get_audit_card(self, token: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, created_at FROM audit_cards WHERE token = ?",
                (token,),
            ).fetchone()
            if not row:
                return None
            data = json.loads(row["payload_json"])
            data["created_at"] = row["created_at"]
            return data

    def save_feedback(
        self,
        *,
        category: str,
        card_token: Optional[str] = None,
        entity_name: Optional[str] = None,
        details: Optional[str] = None,
    ) -> int:
        clean_category = (category or "outdated_info").strip()[:80] or "outdated_info"
        clean_token = (card_token or "").strip()[:2400] or None
        clean_entity = (entity_name or "").strip()[:200] or None
        clean_details = (details or "").strip()[:1000] or None
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (card_token, category, entity_name, details, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_token, clean_category, clean_entity, clean_details, now),
            )
            return int(cur.lastrowid or 0)

    def list_feedback(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, card_token, category, entity_name, details, created_at
                FROM feedback
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

