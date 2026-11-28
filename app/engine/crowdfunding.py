from __future__ import annotations

from typing import Any, Dict, Optional

from app.engine.eligibility import (
    get_crowdfunding_platform_names,
    get_crowdfunding_platforms,
    get_crowdfunding_scheme,
)
from app.engine.ui_copy import get_crowdfunding_fallback_templates


def should_generate_crowdfunding_kit(
    wants_crowdfunding: bool = False,
    audit_result: Optional[Dict[str, Any]] = None,
    eligibility_result: Optional[Dict[str, Any]] = None,
) -> bool:
    """Triggers crowdfunding kit via Gemini's structured wants_crowdfunding flag or deterministic >₹5L cap."""
    if wants_crowdfunding:
        return True
    if (audit_result or {}).get("exceeds_5l_cap"):
        return True
    return False


def build_crowdfunding_fallback_draft(
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministic fallback crowdfunding kit backed by data/schemes.json & data/ui_copy.json."""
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
    amount_str = f"₹{amount:,}" if amount else templates["default_amount"]
    city = (
        slots.get("district")
        or slots.get("state")
        or doc.get("hospital_or_city")
        or templates["default_city"]
    )
    # Fixed: read canonical "age" slot (not legacy "patient_age")
    age = slots.get("age")
    age_part = f" ({age} years old)" if age else ""

    fmt = {
        "proc": proc,
        "city": city,
        "age_part": age_part,
        "amount_str": amount_str,
        "platforms": platforms_inline,
    }
    return {
        "campaign_title": templates["campaign_title"].format(**fmt),
        "english_story": templates["english_story"].format(**fmt),
        "whatsapp_share_text": templates["whatsapp_share_text"].format(**fmt),
        "recommended_platforms": get_crowdfunding_platforms(),
        "verification_checklist": list(cf_scheme.get("verification_checklist", [])),
    }
