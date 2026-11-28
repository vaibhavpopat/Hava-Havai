from __future__ import annotations

import base64
import json
import zlib
from typing import Any, Dict, List, Optional

from app.engine.audit import (
    MEDICINES_DB,
    PROCEDURES_DB,
    build_cost_summary,
    get_default_doctor_questions,
    get_jan_aushadhi_doctor_question,
)
from app.engine.crowdfunding import build_crowdfunding_fallback_draft
from app.engine.eligibility import (
    HOSPITALS_DB,
    SCHEMES_DB,
    get_default_fallback_scheme,
    get_handoff_links,
)

TOKEN_PREFIX = "v1."
MAX_DECOMPRESSED_BYTES = 32768

_PROCS_BY_ID = {p["id"]: p for p in PROCEDURES_DB["procedures"]}
_MEDS_BY_SALT = {m["generic_salt"]: m for m in MEDICINES_DB["medicines"]}
_SCHEMES_BY_ID = {s["id"]: s for s in SCHEMES_DB["schemes"]}
_HOSPITALS_BY_NAME = {h["name"]: h for h in HOSPITALS_DB["hospitals"]}


def _pack_minimal(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Packs only dynamic turn data + static catalog IDs so stateless URLs stay short (~200-550 chars)."""
    doc = payload.get("document") or {}
    audit = payload.get("audit") or {}
    elig = payload.get("eligibility") or {}
    proc = audit.get("matched_procedure") or None
    cf = payload.get("crowdfunding_kit") or None

    packed: Dict[str, Any] = {
        "l": payload.get("lang_code", "hi-IN"),
    }

    if proc and proc.get("id") in _PROCS_BY_ID:
        packed["p"] = proc["id"]
    elif doc.get("diagnosis_or_procedure"):
        packed["pt"] = str(doc["diagnosis_or_procedure"])[:120]

    if doc.get("hospital_or_city"):
        packed["hc"] = str(doc["hospital_or_city"])[:100]
    if doc.get("raw_summary_en") and not (proc and proc.get("id") in _PROCS_BY_ID):
        packed["rs"] = str(doc["raw_summary_en"])[:180]

    if audit.get("quoted_amount_inr") is not None:
        packed["q"] = int(audit["quoted_amount_inr"])
    if audit.get("cost_verdict"):
        packed["v"] = audit["cost_verdict"]

    med_salts = [
        m["generic_salt"]
        for m in (audit.get("matched_medicines") or [])[:6]
        if m.get("generic_salt") in _MEDS_BY_SALT
    ]
    if med_salts:
        packed["m"] = med_salts

    scheme_pairs = []
    for s in (elig.get("eligible_schemes") or [])[:5]:
        sid = s.get("id")
        if sid in _SCHEMES_BY_ID:
            scheme_pairs.append([sid, s.get("status", "CHECK_ELIGIBILITY")])
    if scheme_pairs:
        packed["s"] = scheme_pairs

    hosp_names = [
        h["name"]
        for h in (elig.get("nearby_hospitals") or [])[:4]
        if h.get("name") in _HOSPITALS_BY_NAME
    ]
    if hosp_names:
        packed["h"] = hosp_names

    if cf:
        packed["cf"] = {
            "t": (cf.get("campaign_title") or "")[:120],
            "s": (cf.get("english_story") or "")[:750],
        }

    return packed


def _hydrate_minimal(packed: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuilds the full template context from a compact stateless payload + local verified catalogs."""
    proc = _PROCS_BY_ID.get(packed.get("p")) if packed.get("p") else None
    quoted_amount = packed.get("q")
    verdict = packed.get("v") or "NO_QUOTE_PROVIDED"

    ratio = None
    if quoted_amount is not None and proc and proc.get("pmjay_max_inr"):
        ratio = round(quoted_amount / proc["pmjay_max_inr"], 2)

    cost_summary = build_cost_summary(
        quoted_amount=quoted_amount,
        matched_proc=proc,
        cost_verdict=verdict,
        ratio_to_pmjay_max=ratio,
    )

    matched_meds: List[Dict[str, Any]] = []
    for salt in packed.get("m") or []:
        med = _MEDS_BY_SALT.get(salt)
        if med:
            savings_pct = (
                round((1 - (med["jan_aushadhi_inr"] / med["typical_branded_inr"])) * 100)
                if med["typical_branded_inr"] > 0
                else 0
            )
            matched_meds.append({**med, "estimated_savings_pct": max(savings_pct, 0)})

    default_qs = get_default_doctor_questions()
    doctor_questions = list(proc.get("doctor_questions", default_qs)) if proc else list(default_qs)
    if matched_meds:
        ja_q = get_jan_aushadhi_doctor_question()
        if ja_q:
            doctor_questions.append(ja_q)

    eligible_schemes: List[Dict[str, Any]] = []
    for pair in packed.get("s") or []:
        if isinstance(pair, list) and len(pair) == 2 and pair[0] in _SCHEMES_BY_ID:
            s_obj = dict(_SCHEMES_BY_ID[pair[0]])
            s_obj["status"] = pair[1]
            eligible_schemes.append(s_obj)
    if not eligible_schemes:
        default_scheme = get_default_fallback_scheme()
        if default_scheme:
            s_obj = dict(default_scheme)
            s_obj["status"] = "CHECK_ELIGIBILITY"
            eligible_schemes.append(s_obj)

    nearby_hospitals = [
        _HOSPITALS_BY_NAME[name]
        for name in (packed.get("h") or [])
        if name in _HOSPITALS_BY_NAME
    ]

    cf_raw = packed.get("cf")
    crowdfunding_kit = None
    if isinstance(cf_raw, dict):
        fallback_cf = build_crowdfunding_fallback_draft(None, {}, {})
        crowdfunding_kit = {
            **fallback_cf,
            "campaign_title": cf_raw.get("t") or fallback_cf["campaign_title"],
            "english_story": cf_raw.get("s") or fallback_cf["english_story"],
        }

    doc_out = {
        "diagnosis_or_procedure": (proc["name"] if proc else packed.get("pt")),
        "hospital_or_city": packed.get("hc"),
        "raw_summary_en": packed.get("rs"),
    }

    return {
        "lang_code": packed.get("l", "hi-IN"),
        "document": doc_out,
        "audit": {
            "matched_procedure": proc,
            "quoted_amount_inr": quoted_amount,
            "cost_verdict": verdict,
            "cost_summary": cost_summary,
            "ratio_to_pmjay_max": ratio,
            "matched_medicines": matched_meds,
            "doctor_questions": doctor_questions[:4],
        },
        "eligibility": {
            "last_verified_date": SCHEMES_DB["metadata"]["last_verified_date"],
            "eligible_schemes": eligible_schemes,
            "nearby_hospitals": nearby_hospitals,
            "handoff_links": get_handoff_links(),
        },
        "crowdfunding_kit": crowdfunding_kit,
    }


def encode_card_token(payload: Dict[str, Any]) -> str:
    """Encodes an audit card into a compact, stateless compressed URL-safe base64 token."""
    minimal = _pack_minimal(payload)
    raw_json = json.dumps(minimal, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw_json, level=9)
    b64 = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
    return f"{TOKEN_PREFIX}{b64}"


def decode_card_token(token: str) -> Optional[Dict[str, Any]]:
    """Decodes a stateless v1.<base64> audit card token, returning None if invalid or legacy."""
    if not token or not token.startswith(TOKEN_PREFIX):
        return None
    b64_part = token[len(TOKEN_PREFIX) :]
    try:
        padding = "=" * (-len(b64_part) % 4)
        compressed = base64.urlsafe_b64decode(b64_part + padding)
        decomp = zlib.decompressobj()
        raw = decomp.decompress(compressed, MAX_DECOMPRESSED_BYTES + 1)
        if len(raw) > MAX_DECOMPRESSED_BYTES or decomp.unconsumed_tail:
            return None
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            return None
        if "audit" in data and "eligibility" in data:
            return data
        return _hydrate_minimal(data)
    except Exception:
        return None
