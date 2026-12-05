from __future__ import annotations

import hashlib
import json
import secrets
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


DEFAULT_SLOTS_TEMPLATE: Dict[str, Any] = {
    "procedure_id": None, "procedure": None, "quote_inr": None, "state": None,
    "district": None, "pincode": None, "lat": None, "lng": None,
    "pending_action": None, "hospital_name": None, "hospital_verified": False,
    "age": None, "is_opd_only": False, "ration_card": None,
    "ration_card_type": None, "occupation_group": None,
    "has_ayushman_card": None, "medicines": [],
}


def _medicine_dedup_key(item: Any) -> str:
    if isinstance(item, dict):
        return "|".join(str(item.get(k) or "").strip().lower() for k in ("generic_salt", "brand", "dose"))
    return str(item).strip().lower()


def merge_slots_non_destructive(existing: Optional[Dict[str, Any]], updates: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge slot updates without replacing known values with null/empty values."""
    merged = dict(DEFAULT_SLOTS_TEMPLATE)
    merged["medicines"] = []
    seen: set[str] = set()
    aliases = {"patient_age": "age", "has_ration_card": "ration_card", "quoted_amount_inr": "quote_inr", "normalized_procedure": "procedure", "diagnosis_or_procedure": "procedure"}

    def apply(src: Optional[Dict[str, Any]]) -> None:
        if not src:
            return
        for raw_key, value in src.items():
            key = aliases.get(raw_key, raw_key)
            if key == "medicines":
                for medicine in value if isinstance(value, list) else []:
                    if isinstance(medicine, dict):
                        clean = {k: str(v).strip() or None for k, v in medicine.items() if k in {"brand", "generic_salt", "dose"} and v is not None}
                        if not any(clean.values()):
                            continue
                        dedup = _medicine_dedup_key(clean)
                        if dedup and dedup not in seen:
                            seen.add(dedup)
                            merged["medicines"].append(clean)
                    else:
                        clean = str(medicine).strip()
                        dedup = _medicine_dedup_key(clean)
                        if clean and dedup not in seen:
                            seen.add(dedup)
                            merged["medicines"].append(clean)
                continue
            if value is not None and value != "":
                merged[key] = value

    apply(existing)
    apply(updates)
    return merged


class SessionStore:
    """PostgreSQL-backed session, review, evidence, and feedback store."""

    def __init__(self, database_url: str) -> None:
        if not database_url or not database_url.strip():
            raise ValueError("DATABASE_URL is required")
        self.database_url = database_url.strip()
        if self.database_url.startswith("postgres://"):
            self.database_url = "postgresql://" + self.database_url[len("postgres://"):]
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        conn = psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=10)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        from pathlib import Path
        schema_path = Path(__file__).resolve().parents[2] / "migrations" / "001_initial_schema.sql"
        schema_sql = schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            for statement in schema_sql.split(";"):
                if statement.strip():
                    conn.execute(statement)

    def health_check(self) -> bool:
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    @staticmethod
    def _json(value: Any, fallback: Any = None) -> Any:
        if value is None:
            return fallback
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return fallback
        return value

    @staticmethod
    def _epoch(value: Any) -> Optional[float]:
        if value is None:
            return None
        return value.timestamp() if hasattr(value, "timestamp") else float(value)

    def get_session(self, phone: str) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT phone, stage, lang_code, session_state, updated_at FROM app_sessions WHERE phone=%s", (phone,)).fetchone()
            if row is None:
                now = time.time()
                state = {"doc": None, "slots": merge_slots_non_destructive(None, None), "asked_slots": [], "pending_slot": None, "pending_action": None, "completed_actions": [], "covered_topics": [], "audit_result": None, "eligibility_result": None, "history": [], "last_card_token": None, "disclaimer_shown": False}
                conn.execute("INSERT INTO app_sessions (phone, stage, lang_code, session_state) VALUES (%s, 'INTAKE', 'hi-IN', %s) ON CONFLICT (phone) DO NOTHING", (phone, Jsonb(state)))
                state["updated_at"] = now
                return {"phone": phone, "stage": "INTAKE", "lang": "hi-IN", "lang_code": "hi-IN", **state}
        state = self._json(row["session_state"], {})
        slots = merge_slots_non_destructive(state.get("slots"), None)
        slots["pending_action"] = state.get("pending_action")
        return {
            "phone": row["phone"], "stage": row["stage"] or "INTAKE",
            "lang": row["lang_code"], "lang_code": row["lang_code"],
            "doc": self._json(state.get("doc")), "slots": slots,
            "asked_slots": self._json(state.get("asked_slots"), []),
            "pending_slot": state.get("pending_slot"), "pending_action": state.get("pending_action"),
            "completed_actions": list(dict.fromkeys(self._json(state.get("completed_actions"), []))),
            "covered_topics": list(dict.fromkeys(self._json(state.get("covered_topics"), []))),
            "audit_result": self._json(state.get("audit_result")),
            "eligibility_result": self._json(state.get("eligibility_result")),
            "history": self._json(state.get("history"), []),
            "last_card_token": state.get("last_card_token"),
            "disclaimer_shown": bool(state.get("disclaimer_shown", False)),
            "updated_at": self._epoch(row["updated_at"]),
        }

    def save_session(self, phone: str, *, stage: Optional[str] = None, lang_code: Optional[str] = None,
        doc: Optional[Dict[str, Any]] = None, update_doc: bool = False,
        slots: Optional[Dict[str, Any]] = None, asked_slots: Optional[List[str]] = None,
        pending_slot: Optional[str] = None, update_pending_slot: bool = False,
        pending_action: Optional[str] = None, update_pending_action: bool = False,
        completed_actions: Optional[List[str]] = None, covered_topics: Optional[List[str]] = None,
        audit_result: Optional[Dict[str, Any]] = None, update_audit_result: bool = False,
        eligibility_result: Optional[Dict[str, Any]] = None, update_eligibility_result: bool = False,
        history: Optional[List[Dict[str, str]]] = None, last_card_token: Optional[str] = None,
        disclaimer_shown: Optional[bool] = None) -> Dict[str, Any]:
        current = self.get_session(phone)
        new_stage = stage or current["stage"]
        new_lang = lang_code or current["lang_code"]
        new_doc = doc if update_doc else current["doc"]
        new_slots = merge_slots_non_destructive(current["slots"], slots)
        new_asked = list(dict.fromkeys(asked_slots)) if asked_slots is not None else list(current["asked_slots"])
        new_pending = pending_slot if update_pending_slot else current["pending_slot"]
        new_action = pending_action if update_pending_action else current["pending_action"]
        new_slots["pending_action"] = new_action
        new_completed = list(dict.fromkeys(completed_actions)) if completed_actions is not None else list(current["completed_actions"])
        new_topics = list(dict.fromkeys(covered_topics)) if covered_topics is not None else list(current["covered_topics"])
        new_audit = audit_result if update_audit_result else current["audit_result"]
        new_elig = eligibility_result if update_eligibility_result else current["eligibility_result"]
        new_history = history[-20:] if history is not None else current["history"]
        new_token = last_card_token or current["last_card_token"]
        new_disclaimer = bool(disclaimer_shown) if disclaimer_shown is not None else bool(current["disclaimer_shown"])
        now = time.time()
        state = {"doc": new_doc, "slots": new_slots, "asked_slots": new_asked, "pending_slot": new_pending,
            "pending_action": new_action, "completed_actions": new_completed, "covered_topics": new_topics,
            "audit_result": new_audit, "eligibility_result": new_elig, "history": new_history,
            "last_card_token": new_token, "disclaimer_shown": new_disclaimer}
        with self._connect() as conn:
            conn.execute("""INSERT INTO app_sessions (phone,stage,lang_code,session_state,updated_at)
                VALUES (%s,%s,%s,%s,now()) ON CONFLICT (phone) DO UPDATE SET
                stage=EXCLUDED.stage,lang_code=EXCLUDED.lang_code,session_state=EXCLUDED.session_state,updated_at=now()""",
                (phone, new_stage, new_lang, Jsonb(state)))
        return {"phone": phone, "stage": new_stage, "lang": new_lang, "lang_code": new_lang,
            **state, "updated_at": now}

    def reset_session(self, phone: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM app_sessions WHERE phone=%s", (phone,))

    def mark_message_processed(self, message_id: str, received_at: Optional[int] = None) -> bool:
        if not message_id:
            return True
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO processed_messages (message_id,received_at) VALUES (%s,%s) ON CONFLICT (message_id) DO NOTHING", (message_id, int(received_at or time.time())))
            return cur.rowcount == 1

    def save_audit_card(self, phone: str, payload: Dict[str, Any]) -> str:
        token = secrets.token_urlsafe(8)
        with self._connect() as conn:
            conn.execute("INSERT INTO audit_cards (token,phone,payload) VALUES (%s,%s,%s)", (token, phone, Jsonb(payload)))
        return token

    def get_audit_card(self, token: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT payload,created_at FROM audit_cards WHERE token=%s", (token,)).fetchone()
        if not row:
            return None
        data = dict(self._json(row["payload"], {}))
        data["created_at"] = self._epoch(row["created_at"])
        return data

    def save_feedback(self, *, category: str, card_token: Optional[str] = None, entity_name: Optional[str] = None, details: Optional[str] = None) -> int:
        values = ((category or "outdated_info").strip()[:80] or "outdated_info", (card_token or "").strip()[:2400] or None, (entity_name or "").strip()[:200] or None, (details or "").strip()[:1000] or None)
        with self._connect() as conn:
            row = conn.execute("INSERT INTO feedback (category,card_token,entity_name,details) VALUES (%s,%s,%s,%s) RETURNING id", values).fetchone()
        return int(row["id"])

    def list_feedback(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id,card_token,category,entity_name,details,created_at FROM feedback ORDER BY id DESC LIMIT %s", (max(1, min(int(limit), 500)),)).fetchall()
        return [{**dict(row), "created_at": self._epoch(row["created_at"])} for row in rows]

    def save_kb_review_candidate(self, payload: Dict[str, Any]) -> str:
        normalized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        candidate_id = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]
        entity_type = str(payload.get("kind") or payload.get("category") or "candidate")[:80]
        entity_id = str(payload.get("entity_id") or "")[:240] or None
        source_url = str(payload.get("source_url") or payload.get("official_url") or "")[:2000]
        with self._connect() as conn:
            conn.execute("""INSERT INTO kb_review_candidates
                (candidate_id,entity_type,entity_id,source_url,proposed_record,status)
                VALUES (%s,%s,%s,%s,%s,'pending') ON CONFLICT (candidate_id) DO NOTHING""",
                (candidate_id, entity_type, entity_id, source_url, Jsonb(payload)))
        return candidate_id

    @staticmethod
    def _kb_candidate_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
        payload = row["proposed_record"] if isinstance(row["proposed_record"], dict) else json.loads(row["proposed_record"])
        return {"id": row["candidate_id"], **payload, "status": row["status"],
            "reviewer_note": row["reviewer_note"], "created_at": SessionStore._epoch(row["created_at"]),
            "reviewed_at": SessionStore._epoch(row["reviewed_at"])}

    def list_kb_review_candidates(self, status: str = "pending") -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM kb_review_candidates WHERE status=%s ORDER BY created_at DESC", (status,)).fetchall()
        return [self._kb_candidate_from_row(row) for row in rows]

    def get_kb_review_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM kb_review_candidates WHERE candidate_id=%s", (candidate_id,)).fetchone()
        return self._kb_candidate_from_row(row) if row else None

    def claim_kb_review_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("UPDATE kb_review_candidates SET status='reviewing' WHERE candidate_id=%s AND status='pending' RETURNING candidate_id", (candidate_id,)).fetchone()
        return self.get_kb_review_candidate(candidate_id) if row else None

    def review_kb_candidate(self, candidate_id: str, *, status: str, reviewer_note: str = "") -> Optional[Dict[str, Any]]:
        if status not in {"approved", "rejected", "needs_human_review"}:
            raise ValueError("invalid KB review status")
        with self._connect() as conn:
            conn.execute("UPDATE kb_review_candidates SET status=%s,reviewer_note=%s,reviewed_at=now() WHERE candidate_id=%s AND status IN ('pending','reviewing','needs_human_review')", (status, reviewer_note[:1000], candidate_id))
        return self.get_kb_review_candidate(candidate_id)

    def publish_kb_evidence(self, candidate_id: str, *, reviewer_note: str, evidence: Dict[str, Any], ttl_days: int = 30) -> Optional[Dict[str, Any]]:
        ttl = max(1, min(int(ttl_days), 365))
        payload = dict(evidence)
        payload.update({"candidate_id": candidate_id, "reviewer_note": reviewer_note[:1000], "verified_at": time.time()})
        with self._connect() as conn:
            row = conn.execute("UPDATE kb_review_candidates SET status='approved',reviewer_note=%s,reviewed_at=now() WHERE candidate_id=%s AND status='reviewing' RETURNING candidate_id", (reviewer_note[:1000], candidate_id)).fetchone()
            if not row:
                return None
            conn.execute("""INSERT INTO kb_published_evidence (candidate_id,payload,published_at,expires_at)
                VALUES (%s,%s,now(),now() + (%s * interval '1 day')) ON CONFLICT (candidate_id) DO NOTHING""",
                (candidate_id, Jsonb(payload), ttl))
        return self.get_kb_review_candidate(candidate_id)

    def list_published_kb_evidence(self, *, state: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT candidate_id,payload,published_at,expires_at FROM kb_published_evidence WHERE expires_at>now() ORDER BY published_at DESC LIMIT %s", (max(1, min(int(limit), 100)),)).fetchall()
        records = []
        for row in rows:
            record = dict(row["payload"])
            record["candidate_id"] = row["candidate_id"]
            record["published_at"] = self._epoch(row["published_at"])
            record["expires_at"] = self._epoch(row["expires_at"])
            record_state = str(record.get("state") or "national")
            if state and record_state not in {state, "National", "national"}:
                continue
            records.append(record)
        return records
