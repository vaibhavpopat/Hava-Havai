from __future__ import annotations

import re
from typing import Any, Dict, Optional

CROWDFUND_TRIGGER_PATTERNS = [
    r"\bcrowdfund",
    r"\bmilaap\b",
    r"\bketto\b",
    r"\bimpactguru\b",
    r"\bfundrais",
    r"\bdonation\b",
    r"\bpaise nahi\b",
    r"\bno money\b",
    r"\bcannot afford\b",
    r"\bcan't afford\b",
    r"\bmadad chahiye\b",
    r"\bngo\b",
    r"\bमदद\b",
    r"\bपैसे नहीं\b",
    r"\bದೇಣಿಗೆ\b",
    r"\bફંડ\b",
]


def should_generate_crowdfunding_kit(
    user_query: str,
    audit_result: Dict[str, Any],
    eligibility_result: Dict[str, Any],
) -> bool:
    lower = (user_query or "").lower()
    if any(re.search(p, lower) for p in CROWDFUND_TRIGGER_PATTERNS):
        return True
    if audit_result.get("exceeds_5l_cap"):
        return True
    return False


def build_crowdfunding_fallback_draft(
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministic fallback crowdfunding kit in case LLM generation fails."""
    doc = doc_data or {}
    proc = (
        (audit_result.get("matched_procedure") or {}).get("name")
        or doc.get("diagnosis_or_procedure")
        or "urgent medical treatment"
    )
    amount = audit_result.get("quoted_amount_inr")
    amount_str = f"₹{amount:,}" if amount else "the hospital-estimated treatment cost"
    city = slots.get("district") or slots.get("state") or doc.get("hospital_or_city") or "India"
    age = slots.get("patient_age")
    age_part = f" ({age} years old)" if age else ""

    title = f"Urgent Support Needed for {proc} in {city}"
    story = (
        f"Our family member{age_part} from {city} has been advised {proc}. "
        f"The hospital estimate is {amount_str}, which is beyond our family's savings. "
        "We are simultaneously checking all eligible government health schemes, and every contribution "
        "or share will directly help cover the verified hospital treatment costs. "
        "Hospital estimate and medical records are available for platform verification."
    )
    whatsapp_share = (
        f"🙏 *Urgent Medical Appeal*\n"
        f"Our family member{age_part} in {city} urgently needs *{proc}* (Est. {amount_str}).\n"
        f"Every small donation or forward helps save a life.\n"
        f"Campaign link: [Paste your Milaap / Ketto link here]"
    )
    return {
        "campaign_title": title,
        "english_story": story,
        "whatsapp_share_text": whatsapp_share,
        "recommended_platforms": [
            {"name": "Milaap (0% platform fee)", "url": "https://milaap.org/"},
            {"name": "Ketto", "url": "https://www.ketto.org/"},
            {"name": "ImpactGuru", "url": "https://www.impactguru.com/"},
        ],
        "verification_checklist": [
            "Hospital Cost Estimate on official hospital letterhead (signed & stamped)",
            "Doctor's diagnosis summary / admission note",
            "Patient & family campaigner Aadhaar card",
            "Hospital bank details (enables faster direct transfer verification)",
        ],
    }
