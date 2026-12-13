"""Live NHA Hospital Empanelment Module (HEM 2.0) public lookup client for Raahat.

Queries NHA's live production public search endpoint (`https://apisprod.nha.gov.in/pmjay/prodhem/hem/external/hospital/list`)
to verify real-time PM-JAY hospital empanelment across all of India (By PIN Code, By Facility Name, and By State/District).

Reliability & Safety Guarantees:
  - Strict 3.5s HTTP timeout per call + pooled `httpx.Client` (never stalls a user turn).
  - 15-minute in-memory TTL cache (repeat lookups take 0 ms).
  - Graceful silent degradation: if NHA HEM 2.0 is slow, rate-limited, or offline (e.g. Zero-Key Docker mode),
    returns empty/None so `eligibility.py` seamlessly falls back to local `data/kb.sqlite` (<2.5 ms).
  - Explicitly checks `deempanelStatus` so de-empanelled / suspended hospitals are never surfaced as active.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

import httpx

from app.config import DATA_DIR

logger = logging.getLogger(__name__)

HEM_HOSPITAL_LIST_URL = "https://apisprod.nha.gov.in/pmjay/prodhem/hem/external/hospital/list"
HEM_TIMEOUT_SECONDS = 3.5
HEM_CACHE_TTL_SECONDS = 900  # 15 minutes

_HEM_HEADERS = {
    "accept": "application/json, text/plain, */*",
    "appname": "HEM",
    "authorization": "Bearer undefined",
    "content-type": "application/json; charset=UTF-8",
    "origin": "https://hem.nha.gov.in",
    "referer": "https://hem.nha.gov.in/",
    "request-agent": "web",
    "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
}

# Standard Indian LGD State Codes used by NHA HEM 2.0
LGD_STATE_CODES: Dict[str, str] = {
    "jammu and kashmir": "1",
    "himachal pradesh": "2",
    "punjab": "3",
    "chandigarh": "4",
    "uttarakhand": "5",
    "haryana": "6",
    "delhi": "7",
    "rajasthan": "8",
    "uttar pradesh": "9",
    "bihar": "10",
    "sikkim": "11",
    "arunachal pradesh": "12",
    "nagaland": "13",
    "manipur": "14",
    "mizoram": "15",
    "tripura": "16",
    "meghalaya": "17",
    "assam": "18",
    "west bengal": "19",
    "jharkhand": "20",
    "odisha": "21",
    "chhattisgarh": "22",
    "madhya pradesh": "23",
    "gujarat": "24",
    "dadra and nagar haveli": "26",
    "daman and diu": "26",
    "maharashtra": "27",
    "andhra pradesh": "28",
    "karnataka": "29",
    "goa": "30",
    "lakshadweep": "31",
    "kerala": "32",
    "tamil nadu": "33",
    "puducherry": "34",
    "andaman and nicobar islands": "35",
    "telangana": "36",
    "ladakh": "37",
}

_client_lock = threading.Lock()
_shared_client: Optional[httpx.Client] = None
_cache_lock = threading.Lock()
_cache: Dict[str, Tuple[float, Any]] = {}

_NHA_DISTRICTS_BY_STATE: Dict[str, Dict[str, int]] = {}
_nha_dist_path: Path = DATA_DIR / "nha_districts.json"
if _nha_dist_path.exists():
    try:
        _NHA_DISTRICTS_BY_STATE = json.loads(_nha_dist_path.read_text(encoding="utf-8")).get("districts_by_state") or {}
    except Exception:
        _NHA_DISTRICTS_BY_STATE = {}


def resolve_nha_state_district_codes(state: Optional[str], district: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    """Resolves (state, district) to official NHA LGD (stateCode, distCode) using data/nha_districts.json."""
    st_n = re.sub(r"\s+", " ", (state or "").strip().lower())
    st_code = LGD_STATE_CODES.get(st_n)
    if not st_code:
        return None, None
    dist_n = re.sub(r"\s+", " ", (district or "").strip().lower())
    if not dist_n:
        return st_code, None
    dist_map = _NHA_DISTRICTS_BY_STATE.get(st_n) or {}
    if dist_n in dist_map:
        return st_code, int(dist_map[dist_n])
    # Normalized substring/alias match (e.g. 'bengaluru' vs 'bengaluru urban', 'hubli-dharwad' vs 'dharwad')
    dist_clean = re.sub(r"[^a-z0-9]+", "", dist_n)
    for k, code in dist_map.items():
        k_clean = re.sub(r"[^a-z0-9]+", "", k)
        if dist_clean == k_clean or (len(dist_clean) >= 4 and (dist_clean in k_clean or k_clean in dist_clean)):
            return st_code, int(code)
    return st_code, None


def is_live_hem_enabled() -> bool:
    return os.getenv("ENABLE_LIVE_HEM", "true").strip().lower() not in {"0", "false", "no", "off"}


def _get_client() -> httpx.Client:
    global _shared_client
    with _client_lock:
        if _shared_client is None or _shared_client.is_closed:
            _shared_client = httpx.Client(
                timeout=HEM_TIMEOUT_SECONDS,
                headers=_HEM_HEADERS,
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            )
        return _shared_client


def _cache_get(key: str) -> Optional[Any]:
    now = time.monotonic()
    with _cache_lock:
        entry = _cache.get(key)
        if entry and (now - entry[0]) < HEM_CACHE_TTL_SECONDS:
            return entry[1]
        if entry:
            _cache.pop(key, None)
    return None


def _cache_set(key: str, value: Any) -> None:
    with _cache_lock:
        if len(_cache) > 512:
            # Evict oldest quarter
            oldest = sorted(_cache.items(), key=lambda kv: kv[1][0])[:128]
            for k, _ in oldest:
                _cache.pop(k, None)
        _cache[key] = (time.monotonic(), value)


def _post_hem_list(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not is_live_hem_enabled():
        return []
    try:
        resp = _get_client().post(HEM_HOSPITAL_LIST_URL, json=payload)
        if resp.status_code != 200 or not resp.content:
            return []
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("content"), list):
            return data["content"]
    except Exception as exc:
        logger.debug("Live NHA HEM 2.0 call failed (graceful fallback): %s", exc)
    return []


def _parse_float(val: Any) -> Optional[float]:
    try:
        v = float(str(val).strip())
        return round(v, 6) if v != 0.0 else None
    except (TypeError, ValueError):
        return None


def _normalize_hem_record(
    raw: Dict[str, Any],
    *,
    state_hint: Optional[str] = None,
    district_hint: Optional[str] = None,
    pincode_hint: Optional[str] = None,
) -> Dict[str, Any]:
    name = re.sub(r"\s+", " ", str(raw.get("hospName") or "").strip())
    addr = re.sub(r"\s+", " ", str(raw.get("hospAddress") or "").strip()).strip(" ,")
    htype_code = str(raw.get("hospTypeCode") or "").upper()
    ftype = "Government" if htype_code == "G" else ("Private" if htype_code == "P" else "Hospital")
    deemp = raw.get("deempanelStatus")
    is_active = deemp is None or str(deemp).strip().lower() in {"", "null", "none", "active"}
    phone = str(raw.get("hospContactNumber") or raw.get("hospMobileNumber") or "").strip()
    if phone in {"0", "None", "null"}:
        phone = ""
    lat = _parse_float(raw.get("hospLatitude"))
    lng = _parse_float(raw.get("hospLongitude"))
    scheme_code = str(raw.get("schemeCode") or "PM-JAY").strip()
    if scheme_code.upper() == "PMJAY":
        scheme_code = "PM-JAY"

    state = state_hint or ""
    district = district_hint or ""
    maps_q = ", ".join(p for p in [name, district, state] if p) or name
    if lat is not None and lng is not None and -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0 and (abs(lat) > 0.1 or abs(lng) > 0.1):
        maps_url = f"https://maps.google.com/?q={lat:.5f},{lng:.5f}"
    elif maps_q:
        maps_url = f"https://maps.google.com/?q={quote_plus(maps_q)}"
    else:
        maps_url = ""

    return {
        "id": f"hem_{raw.get('facilityId') or raw.get('hospitalId') or name[:20]}",
        "facility_id": raw.get("facilityId"),
        "hfr_id": raw.get("hfrId"),
        "name": name,
        "state": state,
        "district": district,
        "pincode": pincode_hint or str(raw.get("hospPin") or ""),
        "address": addr,
        "helpline": phone,
        "facility_type": ftype,
        "type": ftype,
        "lat": lat,
        "lng": lng,
        "accepted_schemes": [scheme_code],
        "schemes": [scheme_code],
        "empaneled_date": str(raw.get("empaneledDate") or "")[:10] or None,
        "deempanel_status": str(deemp) if not is_active else None,
        "empanelment_verified": is_active,
        "live_nha_verified": True,
        "source": "Live NHA HEM 2.0 (hem.nha.gov.in/search)",
        "maps_url": maps_url,
    }


_NARROW_SPECIALTY_PENALTIES: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (("psychiatr", "mental"), ("psych", "mental", "behav")),
    (("dental", "dentist"), ("dent", "oral")),
    (("eye", "netralaya", "ophthalm"), ("ophth", "eye", "cataract", "retina")),
    (("maternity",), ("matern", "obstet", "gynae", "gynec", "deliver", "cesarean", "c-section")),
    (("ayush", "homeopath", "unani", "ayurved"), ("ayush", "homeopath", "unani", "ayurved")),
    (("tb sanit", "tuberculosis"), ("tb", "tubercul", "pulmon")),
)


def _rank_hem_hospital(
    h: Dict[str, Any],
    *,
    town_tokens: Optional[List[str]] = None,
    specialty: Optional[str] = None,
) -> Tuple[int, int, int, str]:
    name_l = str(h.get("name") or "").lower()
    addr_l = str(h.get("address") or "").lower()
    spec_l = (specialty or "").strip().lower()
    blob = f"{name_l} {addr_l}"
    town_pen = 0 if (town_tokens and any(t in blob for t in town_tokens)) else (1 if town_tokens else 0)

    is_narrow_mismatch = False
    for fac_kws, allowed_spec_kws in _NARROW_SPECIALTY_PENALTIES:
        if any(k in name_l for k in fac_kws):
            if not (spec_l and any(sk in spec_l for sk in allowed_spec_kws)):
                is_narrow_mismatch = True
                break

    if is_narrow_mismatch:
        is_major = 4
    elif "chc " in name_l or name_l.startswith("chc") or "community health" in name_l:
        is_major = 3
    elif "phc " in name_l or name_l.startswith("phc") or "uphc" in name_l or "primary health" in name_l:
        is_major = 2
    elif any(
        k in name_l
        for k in (
            "gmc", "medical college", "aiims", "district hospital", "sub district",
            "civil hospital", "cancer", "multi", "heart", "sadar hospital",
            "general hospital", "super special", "rims", "igims", "pmch",
        )
    ):
        is_major = 0
    else:
        is_major = 1
    is_gov = 0 if h.get("facility_type") == "Government" else 1
    return (town_pen, is_major, is_gov, name_l)


def search_hem_by_pincode(
    pincode: str,
    *,
    state_hint: Optional[str] = None,
    district_hint: Optional[str] = None,
    specialty: Optional[str] = None,
    limit: int = 4,
) -> List[Dict[str, Any]]:
    """Live NHA HEM 2.0 search for active PM-JAY empanelled Govt + Private hospitals by 6-digit PIN."""
    pin = re.sub(r"\D+", "", str(pincode or ""))
    if len(pin) != 6 or not is_live_hem_enabled():
        return []

    cache_key = f"pin:{pin}"
    cached = _cache_get(cache_key)
    if cached is not None:
        active = list(cached)
        active.sort(key=lambda h: _rank_hem_hospital(h, specialty=specialty))
        return active[:limit]

    base_payload = {"facilityName": "", "pageNo": 1, "size": 10, "card": "hosp_type_code", "pincode": pin}
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_gov = pool.submit(_post_hem_list, {**base_payload, "value": "G"})
        f_prv = pool.submit(_post_hem_list, {**base_payload, "value": "P"})
        raw_rows = f_gov.result() + f_prv.result()

    active: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for row in raw_rows:
        norm = _normalize_hem_record(row, state_hint=state_hint, district_hint=district_hint, pincode_hint=pin)
        if not norm["name"] or not norm["empanelment_verified"]:
            continue
        key = re.sub(r"[^a-z0-9]+", "", norm["name"].lower())
        if key in seen:
            continue
        seen.add(key)
        active.append(norm)

    _cache_set(cache_key, active)
    active.sort(key=lambda h: _rank_hem_hospital(h, specialty=specialty))
    return active[:limit]


def search_hem_by_state_district(
    state: Optional[str],
    district: Optional[str],
    *,
    town_hint: Optional[str] = None,
    specialty: Optional[str] = None,
    limit: int = 4,
) -> List[Dict[str, Any]]:
    """Live NHA HEM 2.0 search for active PM-JAY empanelled Govt + Private hospitals by State & District.

    Fetches up to 40 Govt + 40 Private hospitals for the district (cached 15 min) and boosts any hospital
    whose `hospName` OR `hospAddress` matches `town_hint` (e.g. 'Jamjodhpur' inside Jamnagar district) to #1.
    """
    if not is_live_hem_enabled() or not state or not district:
        return []
    st_code, dist_code = resolve_nha_state_district_codes(state, district)
    if not st_code:
        return []

    if dist_code is None:
        # Sub-district / town name (e.g. 'Jamjodhpur', 'Warora', 'Dhrol'): search live HEM by town name within stateCode!
        town = re.sub(r"\s+", " ", str(district or "").strip())
        if len(town) < 3:
            return []
        cache_key = f"town:{st_code}:{town.lower()}"
        base_payload = {
            "stateCode": st_code,
            "facilityName": town,
            "pageNo": 1,
            "size": 25,
            "card": "hosp_type_code",
            "pincode": "",
        }
    else:
        cache_key = f"dist:{st_code}:{dist_code}"
        base_payload = {
            "stateCode": st_code,
            "distCode": dist_code,
            "facilityName": "",
            "pageNo": 1,
            "size": 25,
            "card": "hosp_type_code",
            "pincode": "",
        }

    cached = _cache_get(cache_key)
    if cached is not None:
        active = list(cached)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_gov = pool.submit(_post_hem_list, {**base_payload, "value": "G"})
            f_prv = pool.submit(_post_hem_list, {**base_payload, "value": "P"})
            raw_rows = f_gov.result() + f_prv.result()

        active = []
        seen: set[str] = set()
        for row in raw_rows:
            norm = _normalize_hem_record(row, state_hint=state, district_hint=district)
            if not norm["name"] or not norm["empanelment_verified"]:
                continue
            key = re.sub(r"[^a-z0-9]+", "", norm["name"].lower())
            if key in seen:
                continue
            seen.add(key)
            active.append(norm)
        _cache_set(cache_key, active)

    # Extract distinctive town tokens from `town_hint` (excluding generic words + state/district name itself)
    town_tokens: List[str] = []
    if town_hint:
        skip = _GENERIC_HOSP_WORDS | {
            t for t in re.findall(r"[a-zA-Z]+", f"{state or ''} {district or ''}".lower())
        } | {"tell", "find", "show", "give", "list", "near", "nearby", "empanelled", "empanel", "want", "need", "please", "any", "all", "are", "there", "have", "you", "can", "from", "what", "which", "where", "town", "city", "village", "area", "pincode", "pin", "code"}
        town_tokens = [
            t for t in re.findall(r"[a-zA-Z]{4,}", town_hint.lower())
            if t not in skip
        ][:4]

    ranked = sorted(
        active,
        key=lambda h: _rank_hem_hospital(h, town_tokens=town_tokens or None, specialty=specialty),
    )
    return ranked[:limit]


_GENERIC_HOSP_WORDS = {
    "hospital", "hospitals", "govt", "government", "clinic", "medical", "college",
    "centre", "center", "civil", "district", "sub", "general", "multi", "multispeciality",
    "multispecialty", "super", "speciality", "specialty", "care", "health", "healthcare",
    "nursing", "home", "trust", "charitable", "memorial", "institute", "research",
    "of", "and", "the", "in", "at", "near", "for", "private", "public", "pmjay", "ayushman",
}


def _distinctive_name_query(name: str) -> str:
    tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", name.lower()) if len(t) >= 3 and t not in _GENERIC_HOSP_WORDS]
    return " ".join(tokens[:3]).strip()


def verify_hospital_live_hem(
    hospital_name: str,
    *,
    state: Optional[str] = None,
    district: Optional[str] = None,
    pincode: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Live real-time NHA HEM 2.0 verification for a specific named hospital across India.

    Handles word-order differences (e.g. 'Jamjodhpur Government Hospital' vs NHA's
    'GOVERNMENT HOSPITAL JAMJODHPUR') by falling back to distinctive non-generic tokens
    when the exact phrase returns 0 rows, while strictly verifying token overlap.
    """
    clean_name = re.sub(r"\s+", " ", str(hospital_name or "").strip())
    if len(clean_name) < 3 or not is_live_hem_enabled():
        return None

    state_code = LGD_STATE_CODES.get((state or "").strip().lower())
    pin = re.sub(r"\D+", "", str(pincode or ""))
    pin = pin if len(pin) == 6 else ""

    cache_key = f"name:{clean_name.lower()}:{state_code or ''}:{pin}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached if cached != "__NOT_FOUND__" else None

    def _query_hem(q_name: str) -> List[Dict[str, Any]]:
        base_payload: Dict[str, Any] = {
            "facilityName": q_name,
            "pageNo": 1,
            "size": 8,
            "card": "hosp_type_code",
        }
        if state_code:
            base_payload["stateCode"] = state_code
        if pin:
            base_payload["pincode"] = pin
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_gov = pool.submit(_post_hem_list, {**base_payload, "value": "G"})
            f_prv = pool.submit(_post_hem_list, {**base_payload, "value": "P"})
            return f_gov.result() + f_prv.result()

    raw_rows = _query_hem(clean_name)

    # Fallback: NHA HEM does strict substring match, so 'Jamjodhpur Government Hospital' misses
    # 'GOVERNMENT HOSPITAL JAMJODHPUR'. Retry with distinctive non-generic tokens (e.g. 'Jamjodhpur').
    dist_q = _distinctive_name_query(clean_name)
    if not raw_rows and dist_q and dist_q.lower() != clean_name.lower():
        cand_rows = _query_hem(dist_q)
        wants_gov = any(w in clean_name.lower() for w in ("government", "govt", "civil", "district", "gmc", "chc", "phc"))
        dist_tokens = [t for t in dist_q.split() if len(t) >= 3]
        filtered: List[Dict[str, Any]] = []
        for r in cand_rows:
            hname_l = str(r.get("hospName") or "").lower()
            haddr_l = str(r.get("hospAddress") or "").lower()
            blob = f"{hname_l} {haddr_l}"
            # Require ALL distinctive tokens to appear in the hospital name/address (prevents false matches)
            if not all(t in blob for t in dist_tokens):
                continue
            if wants_gov and str(r.get("hospTypeCode") or "").upper() != "G":
                continue
            filtered.append(r)
        raw_rows = filtered

    if not raw_rows:
        _cache_set(cache_key, "__NOT_FOUND__")
        return None

    best = _normalize_hem_record(raw_rows[0], state_hint=state, district_hint=district, pincode_hint=pin or None)
    if best["empanelment_verified"]:
        result = {
            "hospital_name": best["name"],
            "hospital_verified": True,
            "live_nha_verified": True,
            "matched_hospital": best,
            "verification_note": (
                f"LIVE VERIFIED on NHA HEM 2.0 (hem.nha.gov.in/search): '{best['name']}' "
                f"(Facility ID: {best.get('facility_id') or 'N/A'}, HFR ID: {best.get('hfr_id') or 'N/A'}, "
                f"{best.get('facility_type')}, Scheme: {', '.join(best.get('schemes') or ['PM-JAY'])}). "
                "Always confirm active specialty coverage at the hospital's Ayushman Mitra desk."
            ),
        }
    else:
        result = {
            "hospital_name": best["name"],
            "hospital_verified": False,
            "live_nha_verified": True,
            "deempanelled": True,
            "matched_hospital": best,
            "verification_note": (
                f"WARNING (Live NHA HEM 2.0): '{best['name']}' currently shows status "
                f"'{best.get('deempanel_status')}' on hem.nha.gov.in/search — do NOT assume cashless PM-JAY "
                "acceptance; confirm at hem.nha.gov.in/search or call 14555."
            ),
        }

    _cache_set(cache_key, result)
    return result
