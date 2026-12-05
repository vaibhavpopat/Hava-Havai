"""Deterministic ~2ms Post-Generation Claim Verifier for Raahat.

Runs in pure Python on every LLM draft reply (conversational + audit) BEFORE delivery
to catch structural hallucinations with ZERO extra API latency on clean turns:
  1. Hallucinated `/card/` links or untrusted/fabricated URLs/domains
  2. Unverified rupee (`₹` / `Rs.`) amounts not grounded in verified KB facts,
     LIVE_GOV_SEARCH_NOTES, user query, or recent session history
  3. Unverified toll-free / 10-digit helpline numbers not present in official KB/sources
  4. False hospital empanelment assertions when `hospital_verified` is False
  5. Raw square-bracket template placeholders (`[Patient Name]`, `[Hospital]`, etc.)

If `ok` is False, callers run at most ONE targeted temperature=0.0 repair retry using
`correction_instruction`, followed by deterministic sanitization if any critical artifact remains.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlparse

from app.engine.eligibility import SCHEMES_DB, get_handoff_links
from app.engine.freshness import get_allowed_gov_source_domains
from app.engine.playbooks import PLAYBOOKS_DB


# Static statutory / universal numbers present across official UI & KB copy
_BASE_VERIFIED_HELPLINES: Set[str] = {
    "104",
    "112",
    "14555",
    "155388",
    "18001808080",   # Jan Aushadhi Sugam toll-free helpline
    "1800111565",    # PM-JAY national toll-free alternate
    "7290823838",    # NHA Ayushman Sarathi WhatsApp
    "917290823838",
}

_BASE_ALLOWED_DOMAINS: Set[str] = {
    "janaushadhi.gov.in",
    "nha.gov.in",
    "wa.me",
}

# Currency regex: captures ₹ / Rs / INR followed by number + optional scale word
_CURRENCY_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*"
    r"(cr(?:ore)?s?|crore|करोड़|लाख|lakh?s?|lac|l\b|k\b|thousand|हजार|हज़ार|ಲಕ್ಷ|લાખ)?",
    re.IGNORECASE,
)

# URL & bare domain regex
_URL_RE = re.compile(
    r"(?:https?://[^\s\)\]>\"']+|(?<![@\w])(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:gov\.in|nic\.in|co\.in|org\.in|com|org|in)(?:/[^\s\)\]>\"']*)?)",
    re.IGNORECASE,
)

# Explicit `/card/` URL hallucination detector
_FAKE_CARD_RE = re.compile(r"(?:https?://[^\s]+)?/card/[A-Za-z0-9._-]+", re.IGNORECASE)

# Raw template bracket placeholder detector (e.g., [Hospital Name], [Patient Name], [Insert Amount])
_RAW_BRACKET_RE = re.compile(r"\[[A-Za-z][A-Za-z0-9 _/\-]{2,40}\]")

# Toll-free or 10-digit phone numbers (avoids matching 6-digit PINs or ₹ amounts)
_PHONE_RE = re.compile(r"(?<!\d)(?:1800[-\s]?\d{3}[-\s]?\d{3,4}|\+?91[-\s]?[6-9]\d{4}[-\s]?\d{5})(?!\d)")

# Negation / caveat window before an empanelment assertion
_EMPANEL_CAVEAT_RE = re.compile(
    r"\b(not|cannot|can't|couldn't|unable|unverified|confirm|check|verify|whether|if|"
    r"ask|unclear|don't know|do not know|not listed|not in|visit an?|at any|at an?|"
    r"नहीं|पुष्टि|जाँच|तपासा|ಪರಿಶೀಲಿಸಿ|ચકાસો)\b",
    re.IGNORECASE,
)

# Generic sentence splitter across English & Indic scripts
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\n+")

# Strong hospital-empanelment assertion (always refers to a hospital)
_STRONG_EMPANEL_CLAIM_RE = re.compile(
    r"\b(?:is|are)\s+(?:an?\s+)?(?:officially\s+|already\s+|confirmed\s+)?"
    r"(?:empanelled|empaneled|network\s+hospital)\b|"
    r"\baccepts?\s+(?:pm-?jay|ayushman|mjpjay|ab-?ark|pmjay-?ma|cashless)\b|"
    r"(?:पैनलबद्ध|एम्पैनल्ड)\s+है",
    re.IGNORECASE,
)

# Broader covered/eligible phrasing — only treated as a hospital empanelment claim
# when the SAME sentence actually refers to a hospital (never procedures like "dialysis is covered")
_COVERED_ELIGIBLE_CLAIM_RE = re.compile(
    r"\b(?:is|are)\s+(?:officially\s+|already\s+|confirmed\s+)?(?:covered|eligible)\s+"
    r"(?:under|for|with)\s+(?:pm-?jay|ayushman|mjpjay|ab-?ark|pmjay-?ma|cashless)\b",
    re.IGNORECASE,
)

_HOSPITAL_SUBJECT_RE = re.compile(
    r"\b(?:hospital|clinic|nursing\s+home|medical\s+centre|medical\s+center|healthcare\s+center|"
    r"your\s+hospital|this\s+hospital|the\s+hospital)\b|"
    r"(?:अस्पताल|हॉस्पिटल|आस्पत्रे|હોસ્પિટલ)",
    re.IGNORECASE,
)

_GENERIC_EMPANELLED_HOSPITALS_RE = re.compile(
    r"\b(?:at|an?|any|nearby|verified|govt|government)\s+(?:pm-?jay\s+|ayushman\s+)?empanelled\s+hospitals?\b|"
    r"\bempanelled\s+hospitals\b",
    re.IGNORECASE,
)

# Unqualified personal eligibility assertion when ration/Ayushman card isn't verified
_UNQUALIFIED_PERSONAL_ELIG_RE = re.compile(
    r"(?:\b(?:you|patient|he|she|they|family)\s+(?:are|is)\s+(?:already\s+)?eligible\s+(?:under|for)\b|"
    r"(?:^|[:\-–•*]\s*)eligible\s+(?:under|for)\s+(?:maharashtra\s+|karnataka\s+|gujarat\s+)?(?:mjpjay|pm-?jay|ab-?ark|pmjay-?ma))",
    re.IGNORECASE,
)

_ELIG_QUALIFIER_RE = re.compile(
    r"\b(?:may|might|could|potentially|potential|if|subject\s+to|confirm|verify|check|"
    r"who\s+qualifies|ration\s+card|yellow|orange|white|bpl|apl|income|70\+|70\s+years|senior|"
    r"vay\s+vandana|ayushman\s+mitra)\b",
    re.IGNORECASE,
)


def _load_verified_helplines() -> Set[str]:
    nums: Set[str] = set(_BASE_VERIFIED_HELPLINES)
    for scheme in SCHEMES_DB.get("schemes", []):
        for m in re.findall(r"(?:1800[\d\-\s]{6,12}|1\d{2,5}|\+?91[\d\-\s]{10,12})", str(scheme.get("helpline") or "")):
            d = re.sub(r"\D+", "", m)
            if d:
                nums.add(d)
                if len(d) == 12 and d.startswith("91"):
                    nums.add(d[2:])
    for val in (PLAYBOOKS_DB.get("metadata", {}).get("escalation_helplines") or {}).values():
        for m in re.findall(r"(?:1800[\d\-\s]{6,12}|1\d{2,5}|\+?91[\d\-\s]{10,12})", str(val)):
            d = re.sub(r"\D+", "", m)
            if d:
                nums.add(d)
    for val in get_handoff_links().values():
        for m in re.findall(r"(?:1800[\d\-\s]{6,12}|\+?91[\d\-\s]{10,12})", str(val)):
            d = re.sub(r"\D+", "", m)
            if d:
                nums.add(d)
                if len(d) == 12 and d.startswith("91"):
                    nums.add(d[2:])
    return nums


def _load_verified_domains() -> Set[str]:
    domains: Set[str] = set(_BASE_ALLOWED_DOMAINS)
    for d in get_allowed_gov_source_domains():
        domains.add(d.lower().lstrip("www."))
    for url in get_handoff_links().values():
        s = str(url or "")
        if "://" in s:
            host = (urlparse(s).hostname or "").lower().lstrip("www.")
            if host:
                domains.add(host)
    for scheme in SCHEMES_DB.get("schemes", []):
        url = str(scheme.get("official_url") or "")
        if "://" in url:
            host = (urlparse(url).hostname or "").lower().lstrip("www.")
            if host:
                domains.add(host)
    return domains


_VERIFIED_HELPLINES = _load_verified_helplines()
_VERIFIED_DOMAINS = _load_verified_domains()


def _parse_currency_value(num_str: str, unit_str: Optional[str]) -> Optional[float]:
    try:
        base = float(num_str.replace(",", ""))
    except ValueError:
        return None
    unit = (unit_str or "").strip().lower()
    if unit in {"cr", "crore", "crores", "करोड़"}:
        return base * 10_000_000.0
    if unit in {"l", "lac", "lakh", "lakhs", "लाख", "ಲಕ್ಷ", "લાખ"}:
        return base * 100_000.0
    if unit in {"k", "thousand", "हजार", "हज़ार"}:
        return base * 1_000.0
    return base


def extract_currency_amounts(text: str) -> List[Tuple[str, float]]:
    """Extracts explicit rupee amounts `(raw_match, numeric_inr)` from text."""
    results: List[Tuple[str, float]] = []
    for m in _CURRENCY_RE.finditer(text or ""):
        val = _parse_currency_value(m.group(1), m.group(2))
        if val is not None and val > 0:
            results.append((m.group(0).strip(), val))
    return results


def _collect_numbers_and_text(obj: Any, nums: Set[float], texts: List[str]) -> None:
    if obj is None:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if obj > 0:
            nums.add(float(obj))
        return
    if isinstance(obj, str):
        texts.append(obj)
        for _, val in extract_currency_amounts(obj):
            nums.add(val)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers_and_text(v, nums, texts)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_numbers_and_text(item, nums, texts)


def _is_number_grounded(val: float, allowed_nums: Set[float], derived_nums: Set[float]) -> bool:
    for ref in allowed_nums | derived_nums:
        if ref <= 0:
            continue
        # Exact or tight rounding tolerance (±5% for >=₹1,000, ±₹5 for small medicine prices)
        tol = max(5.0, ref * 0.05) if ref >= 1000 else max(5.0, ref * 0.08)
        if abs(val - ref) <= tol:
            return True
    return False


def _domain_is_allowed(raw_url: str, extra_domains: Set[str]) -> bool:
    cleaned = raw_url.rstrip(".,;:!?)")
    parsed_url = urlparse(cleaned if "://" in cleaned else f"https://{cleaned}")
    host = (parsed_url.hostname or "").lower().lstrip("www.")
    if not host:
        return True
    all_allowed = _VERIFIED_DOMAINS | extra_domains
    for allowed in all_allowed:
        if host == allowed or host.endswith(f".{allowed}"):
            return True
    return False


def _extract_domains_from_texts(texts: Iterable[str]) -> Set[str]:
    found: Set[str] = set()
    for t in texts:
        for m in _URL_RE.finditer(t or ""):
            raw = m.group(0).rstrip(".,;:!?)")
            host = (urlparse(raw if "://" in raw else f"https://{raw}").hostname or "").lower().lstrip("www.")
            if host:
                found.add(host)
    return found


def verify_reply_claims(
    *,
    voice_script: str,
    whatsapp_text: str,
    verified_context: Dict[str, Any],
    user_query: str = "",
    history: Optional[List[Dict[str, str]]] = None,
    hospital_verification: Optional[Dict[str, Any]] = None,
    live_gov_notes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministically verifies a draft LLM reply against verified context in ~1–2ms.

    Returns:
        {
            "ok": bool,
            "violations": List[Dict[str, str]],
            "correction_instruction": str,
        }
    """
    combined = f"{whatsapp_text or ''}\n{voice_script or ''}"
    violations: List[Dict[str, str]] = []

    # Collect all grounded numbers, domains, and phone digits from verified context + user/history
    allowed_nums: Set[float] = set()
    context_texts: List[str] = []
    _collect_numbers_and_text(verified_context, allowed_nums, context_texts)
    if live_gov_notes:
        _collect_numbers_and_text(live_gov_notes, allowed_nums, context_texts)
    if user_query:
        _collect_numbers_and_text(user_query, allowed_nums, context_texts)
    for msg in (history or [])[-6:]:
        _collect_numbers_and_text(msg.get("text") or "", allowed_nums, context_texts)

    # Also allow natural derived arithmetic (e.g., savings = quote - pmjay_max, gap = quote - cap)
    derived_nums: Set[float] = set()
    sorted_nums = sorted(n for n in allowed_nums if 1 <= n <= 50_000_000)
    if len(sorted_nums) <= 60:
        for i, a in enumerate(sorted_nums):
            for b in sorted_nums[i + 1 :]:
                diff = b - a
                if diff > 0:
                    derived_nums.add(diff)
                # Common 30% co-pay / 70% share calculations (e.g. AB-ArK APL)
                derived_nums.add(a * 0.30)
                derived_nums.add(a * 0.70)
            derived_nums.add(a * 0.30)
            derived_nums.add(a * 0.70)
    # Also allow statutory PM-JAY ₹5L / ₹10L figures if those schemes are mentioned in context text
    joined_ctx_lower = " ".join(context_texts).lower()
    if any(k in joined_ctx_lower for k in ("pm-jay", "pmjay", "ayushman", "vay vandana", "mjpjay", "ab-ark")):
        allowed_nums.add(500_000.0)
    if any(k in joined_ctx_lower for k in ("pmjay-ma", "gujarat", "10 lakh", "10,00,000")):
        allowed_nums.add(1_000_000.0)
    if any(k in joined_ctx_lower for k in ("ran", "rashtriya arogya nidhi", "15 lakh", "15,00,000")):
        allowed_nums.add(1_500_000.0)

    extra_domains = _extract_domains_from_texts(context_texts)
    # If live gov notes exist, also trust any official .gov.in / .nic.in domain surfaced in them
    extra_phones: Set[str] = set()
    for t in context_texts:
        for m in _PHONE_RE.finditer(t or ""):
            extra_phones.add(re.sub(r"\D+", "", m.group(0)))

    # 1. Hallucinated `/card/` URLs (only pipeline.py may append real card URLs)
    fake_cards = _FAKE_CARD_RE.findall(combined)
    if fake_cards:
        violations.append(
            {
                "type": "hallucinated_card_url",
                "detail": f"Invented card URL(s) inside LLM reply: {', '.join(fake_cards[:2])}",
            }
        )

    # 2. Raw `[Bracket]` template placeholders
    brackets = _RAW_BRACKET_RE.findall(combined)
    if brackets:
        violations.append(
            {
                "type": "raw_bracket_placeholder",
                "detail": f"Raw template placeholder(s) found: {', '.join(brackets[:3])}",
            }
        )

    # 3. Untrusted / fabricated URLs or domains
    for m in _URL_RE.finditer(combined):
        raw_url = m.group(0).rstrip(".,;:!?)")
        if "/card/" in raw_url.lower():
            continue  # Already caught by Check 1
        if not _domain_is_allowed(raw_url, extra_domains):
            violations.append(
                {
                    "type": "unverified_url",
                    "detail": f"URL/domain '{raw_url}' is not in verified official sources or context.",
                }
            )
            break

    # 4. Unverified explicit rupee amounts
    ungrounded_amounts: List[str] = []
    for raw_amt, val in extract_currency_amounts(combined):
        if not _is_number_grounded(val, allowed_nums, derived_nums):
            if raw_amt not in ungrounded_amounts:
                ungrounded_amounts.append(raw_amt)
    if ungrounded_amounts:
        violations.append(
            {
                "type": "unverified_currency_amount",
                "detail": (
                    f"Rupee amount(s) not backed by verified facts or user quote: "
                    f"{', '.join(ungrounded_amounts[:4])}"
                ),
            }
        )

    # 5. Unverified toll-free / 10-digit phone numbers
    all_allowed_phones = _VERIFIED_HELPLINES | extra_phones
    for m in _PHONE_RE.finditer(combined):
        digits = re.sub(r"\D+", "", m.group(0))
        short_10 = digits[2:] if len(digits) == 12 and digits.startswith("91") else digits
        if digits not in all_allowed_phones and short_10 not in all_allowed_phones:
            violations.append(
                {
                    "type": "unverified_helpline",
                    "detail": f"Phone/helpline '{m.group(0)}' is not in verified official helplines.",
                }
            )
            break

    # 6. Sentence-level subject-aware hospital empanelment guard (when hospital_verified is False)
    hv = hospital_verification or {}
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(combined) if s.strip()]
    if not hv.get("hospital_verified"):
        nearby_names = [
            str(h.get("name") or "").lower()
            for h in (
                (verified_context.get("eligibility_result") or {}).get("nearby_hospitals")
                or (verified_context.get("kb_facts") or {}).get("nearby_hospitals")
                or []
            )
            if h.get("name")
        ]
        queried_hosp = str(hv.get("hospital_name") or "").strip().lower()
        for sent in sentences:
            sent_lower = sent.lower()
            if _EMPANEL_CAVEAT_RE.search(sent):
                continue
            if _GENERIC_EMPANELLED_HOSPITALS_RE.search(sent) and (not queried_hosp or queried_hosp not in sent_lower):
                continue
            mentions_verified_nearby = any(
                nm[:10] in sent_lower for nm in nearby_names if len(nm) >= 6
            )
            if mentions_verified_nearby:
                continue

            strong_match = _STRONG_EMPANEL_CLAIM_RE.search(sent)
            covered_match = _COVERED_ELIGIBLE_CLAIM_RE.search(sent)
            refers_to_hospital = bool(
                _HOSPITAL_SUBJECT_RE.search(sent)
                or (queried_hosp and len(queried_hosp) >= 4 and queried_hosp in sent_lower)
            )
            matched_phrase = (
                strong_match.group(0)
                if strong_match
                else (covered_match.group(0) if (covered_match and refers_to_hospital) else None)
            )
            if matched_phrase:
                violations.append(
                    {
                        "type": "unverified_hospital_empanelment",
                        "detail": (
                            f"Asserted hospital empanelment ('{matched_phrase}') while hospital_verified is False."
                        ),
                    }
                )
                break

    # 7. Unqualified personal eligibility over-claim guard (unless 70+ universal or card confirmed)
    patient_slots = (
        verified_context.get("patient_slots")
        or (verified_context.get("session_memory") or {}).get("known_slots")
        or {}
    )
    age_val = patient_slots.get("age")
    is_universal_senior = isinstance(age_val, (int, float)) and age_val >= 70
    card_confirmed = bool(
        patient_slots.get("has_ayushman_card") is True
        or patient_slots.get("ration_card") is True
        or patient_slots.get("ration_card_type")
    )
    if not is_universal_senior and not card_confirmed:
        for sent in sentences:
            m_elig = _UNQUALIFIED_PERSONAL_ELIG_RE.search(sent)
            if m_elig and not _ELIG_QUALIFIER_RE.search(sent):
                violations.append(
                    {
                        "type": "overconfident_eligibility_claim",
                        "detail": (
                            f"Asserted confirmed eligibility ('{m_elig.group(0).strip()}') without "
                            "stating the required ration card / income verification condition."
                        ),
                    }
                )
                break

    if not violations:
        return {"ok": True, "violations": [], "correction_instruction": ""}

    bullet_list = "\n".join(f"- [{v['type']}] {v['detail']}" for v in violations)
    correction_instruction = (
        "CLAIM VERIFICATION FAILED — FIX THESE UNVERIFIED ITEMS IMMEDIATELY:\n"
        f"{bullet_list}\n\n"
        "REWRITE RULES:\n"
        "1. Remove EVERY unverified rupee amount, unverified URL, unverified helpline, raw [bracket], or false empanelment claim.\n"
        "2. If a requested price, hospital empanelment status, or scheme rule is not in the provided verified JSON context, "
        "honestly say Raahat does not have that exact figure/status verified locally and give the official verification step "
        "(hospitals.pmjay.gov.in / beneficiary.nha.gov.in / 14555 / Jan Aushadhi Sugam / 1800-180-8080).\n"
        "3. Keep the reply calm, concise, strictly in the target language's native script, and answering ONLY what the user asked."
    )
    return {
        "ok": False,
        "violations": violations,
        "correction_instruction": correction_instruction,
    }


def sanitize_residual_artifacts(text: str) -> str:
    """Last-resort deterministic strip if a fake /card/ URL or raw [bracket] survives even after 1 retry."""
    out = _FAKE_CARD_RE.sub("", text or "")
    out = _RAW_BRACKET_RE.sub("", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()
