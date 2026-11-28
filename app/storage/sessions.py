from __future__ import annotations

import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional


class SessionStore:
    """SQLite-backed session, deduplication, and visual audit card store."""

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
                    lang_code TEXT NOT NULL DEFAULT 'hi-IN',
                    doc_json TEXT,
                    slots_json TEXT NOT NULL DEFAULT '{}',
                    history_json TEXT NOT NULL DEFAULT '[]',
                    last_card_token TEXT,
                    disclaimer_shown INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )
            # Safe schema migration for existing local SQLite databases
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "disclaimer_shown" not in cols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN disclaimer_shown INTEGER NOT NULL DEFAULT 0"
                )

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
                conn.execute(
                    """
                    INSERT INTO sessions (
                        phone, lang_code, doc_json, slots_json, history_json,
                        disclaimer_shown, updated_at
                    )
                    VALUES (?, 'hi-IN', NULL, '{}', '[]', 0, ?)
                    """,
                    (phone, now),
                )
                return {
                    "phone": phone,
                    "lang": "hi-IN",
                    "lang_code": "hi-IN",
                    "doc": None,
                    "slots": {},
                    "history": [],
                    "last_card_token": None,
                    "disclaimer_shown": False,
                    "updated_at": now,
                }
            return {
                "phone": row["phone"],
                "lang": row["lang_code"],
                "lang_code": row["lang_code"],
                "doc": json.loads(row["doc_json"]) if row["doc_json"] else None,
                "slots": json.loads(row["slots_json"]) if row["slots_json"] else {},
                "history": json.loads(row["history_json"]) if row["history_json"] else [],
                "last_card_token": row["last_card_token"],
                "disclaimer_shown": bool(row["disclaimer_shown"]),
                "updated_at": row["updated_at"],
            }

    def save_session(
        self,
        phone: str,
        *,
        lang_code: Optional[str] = None,
        doc: Optional[Dict[str, Any]] = None,
        update_doc: bool = False,
        slots: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
        last_card_token: Optional[str] = None,
        disclaimer_shown: Optional[bool] = None,
    ) -> Dict[str, Any]:
        current = self.get_session(phone)
        new_lang = lang_code or current["lang_code"]
        new_doc = doc if update_doc else current["doc"]
        new_slots = dict(current["slots"])
        if slots:
            for k, v in slots.items():
                if v is not None and v != "":
                    new_slots[k] = v
        new_history = history[-8:] if history is not None else current["history"]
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
                SET lang_code = ?, doc_json = ?, slots_json = ?, history_json = ?,
                    last_card_token = ?, disclaimer_shown = ?, updated_at = ?
                WHERE phone = ?
                """,
                (
                    new_lang,
                    json.dumps(new_doc, ensure_ascii=False) if new_doc else None,
                    json.dumps(new_slots, ensure_ascii=False),
                    json.dumps(new_history, ensure_ascii=False),
                    new_token,
                    1 if new_disclaimer else 0,
                    now,
                    phone,
                ),
            )
        return {
            "phone": phone,
            "lang": new_lang,
            "lang_code": new_lang,
            "doc": new_doc,
            "slots": new_slots,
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
