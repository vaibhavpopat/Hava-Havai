from __future__ import annotations

import re
from typing import Any, Dict, Optional

from app.engine.eligibility import (
    get_crowdfunding_platform_names,
    get_crowdfunding_platforms,
    get_crowdfunding_scheme,
)
from app.engine.ui_copy import get_crowdfunding_fallback_templates

RAW_BRACKET_PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]")


def should_generate_crowdfunding_kit(
    wants_crowdfunding: bool = False,
    audit_result: Optional[Dict[str, Any]] = None,
    eligibility_result: Optional[Dict[str, Any]] = None,
) -> bool:
    """Opt-in crowdfunding kit: ONLY generate the full Milaap/Ketto draft & NGO checklist
    when the user explicitly requests crowdfunding or says 'yes' after being offered it.
    Prevents long unsolicited crowdfunding walls when primary state/central cover is enough."""
    return bool(wants_crowdfunding)


def sanitize_crowdfunding_text(
    text: str,
    *,
    doc_data: Optional[Dict[str, Any]] = None,
    slots: Optional[Dict[str, Any]] = None,
    audit_result: Optional[Dict[str, Any]] = None,
) -> str:
    """Replaces any raw [bracket] placeholders with natural, factual phrasing so zero brackets reach families."""
    if not text or "[" not in text:
        return (text or "").strip()

    doc = doc_data or {}
    sl = slots or {}
    audit = audit_result or {}
    city = sl.get("district") or sl.get("state") or doc.get("hospital_or_city") or "India"
    hospital = doc.get("hospital_or_city") or f"a hospital in {city}"
    proc = (
        (audit.get("matched_procedure") or {}).get("name")
        or doc.get("diagnosis_or_procedure")
        or "urgent medical treatment"
    )
    amount = audit.get("quoted_amount_inr")
    amount_str = f"₹{int(amount):,}" if amount else "the hospital-estimated amount"

    def _replace(match: re.Match) -> str:
        token = match.group(0).strip("[]").lower()
        if any(k in token for k in ("patient", "name", "family member")):
            return "our family member"
        if "hospital" in token:
            return str(hospital)
        if any(k in token for k in ("city", "district", "location", "state")):
            return str(city)
        if any(k in token for k in ("procedure", "treatment", "diagnosis")):
            return str(proc)
        if any(k in token for k in ("amount", "cost", "goal", "target")):
            return amount_str
        if any(k in token for k in ("link", "url", "campaign", "milaap", "ketto")):
            return "the verified fundraiser page shared with this message"
        if "age" in token:
            age_val = sl.get("age")
            return f"{age_val} years old" if age_val else "our family member"
        return "verified medical details"

    cleaned = RAW_BRACKET_PLACEHOLDER_RE.sub(_replace, text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r" \n", "\n", cleaned)
    return cleaned.strip()


def sanitize_crowdfunding_kit(
    kit: Dict[str, Any],
    *,
    doc_data: Optional[Dict[str, Any]] = None,
    slots: Optional[Dict[str, Any]] = None,
    audit_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ensures campaign_title, english_story, and whatsapp_share_text contain ZERO raw [brackets]."""
    out = dict(kit)
    for field in ("campaign_title", "english_story", "whatsapp_share_text"):
        if field in out and isinstance(out[field], str):
            out[field] = sanitize_crowdfunding_text(
                out[field],
                doc_data=doc_data,
                slots=slots,
                audit_result=audit_result,
            )
    return out


def build_crowdfunding_fallback_draft(
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministic fallback crowdfunding kit backed by data/schemes.json & data/ui_copy.json (ZERO [brackets])."""
    doc = doc_data or {}
    templates = get_crowdfunding_fallback_templates()
    cf_scheme = get_crowdfunding_scheme()
    platforms_inline = " / ".join(get_crowdfunding_platform_names(limit=2))

    proc = (
        (audit_result.get("matched_procedure") or {}).get("name")
        or doc.get("diagnosis_or_procedure")
        or templates["default_procedure"]
    )
    amount = audit_result.get("quoted_amount_inr")
    amount_str = f"₹{int(amount):,}" if amount else templates["default_amount"]
    city = (
        slots.get("district")
        or slots.get("state")
        or doc.get("hospital_or_city")
        or templates["default_city"]
    )
    # Canonical "age" slot ONLY (never legacy "patient_age")
    age = slots.get("age")
    age_part = f" ({age} years old)" if age else ""

    fmt = {
        "proc": proc,
        "city": city,
        "age_part": age_part,
        "amount_str": amount_str,
        "platforms": platforms_inline,
    }
    kit = {
        "campaign_title": templates["campaign_title"].format(**fmt),
        "english_story": templates["english_story"].format(**fmt),
        "whatsapp_share_text": templates["whatsapp_share_text"].format(**fmt),
        "recommended_platforms": get_crowdfunding_platforms(),
        "ngo_trust_grants": list(cf_scheme.get("ngo_trust_grants", [])),
        "verification_checklist": list(cf_scheme.get("verification_checklist", [])),
    }
    return sanitize_crowdfunding_kit(kit, doc_data=doc, slots=slots, audit_result=audit_result)
