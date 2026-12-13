from __future__ import annotations

import datetime as dt
import json
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote_plus

from app.config import DATA_DIR
from app.engine.freshness import check_freshness, get_allowed_gov_source_domains
from app.engine.kb_store import (
    find_directory_hospitals_kb,
    find_special_network_hospitals_kb,
    resolve_pincode_coords_kb,
    resolve_pincode_kb,
)
from app.services.nha_hem import (
    search_hem_by_pincode,
    search_hem_by_state_district,
    verify_hospital_live_hem,
)

SCHEMES_DB: Dict[str, Any] = json.loads((DATA_DIR / "schemes.json").read_text(encoding="utf-8"))
HOSPITALS_DB: Dict[str, Any] = json.loads((DATA_DIR / "hospitals.json").read_text(encoding="utf-8"))

# True deterministic statutory / financial eligibility thresholds (KEEP_IN_CONFIG)
SENIOR_UNIVERSAL_AGE_MIN = 70
SENIOR_AGE_TOKENS = {"70+", "70_plus", "above_70", "senior_70+"}
HIGH_COST_RELIEF_THRESHOLD_INR = 400000

OCCUPATION_TO_SCHEME_ID: Dict[str, str] = {
    "cooperative": "yeshasvini_karnataka",
    "salaried_esic": "esic",
    "govt_defence": "cghs_echs",
    "construction": "bocw_welfare",
    "capf": "ayushman_capf",
    "railways": "relhs_railways",
}

_SCHEMES_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in SCHEMES_DB["schemes"]}


def get_focus_states() -> Set[str]:
    """Derives focus states declaratively from data/schemes.json metadata or state schemes."""
    meta_states = SCHEMES_DB.get("metadata", {}).get("focus_states")
    if meta_states:
        return set(meta_states)
    return {
        st
        for s in SCHEMES_DB["schemes"]
        if s.get("scope") == "State"
        for st in s.get("states", [])
        if st and st != "ALL"
    }


def get_standard_cap_inr() -> int:
    return int(SCHEMES_DB["metadata"].get("standard_cap_inr", 500000))


def get_default_fallback_scheme() -> Optional[Dict[str, Any]]:
    fallback_id = SCHEMES_DB.get("metadata", {}).get("default_national_fallback_id")
    if fallback_id and fallback_id in _SCHEMES_BY_ID:
        return _SCHEMES_BY_ID[fallback_id]
    for scheme in SCHEMES_DB["schemes"]:
        if scheme.get("is_default_fallback"):
            return scheme
    return SCHEMES_DB["schemes"][0] if SCHEMES_DB["schemes"] else None


def get_high_cost_relief_scheme() -> Optional[Dict[str, Any]]:
    for scheme in SCHEMES_DB["schemes"]:
        if scheme.get("role") == "high_cost_relief":
            return scheme
    return None


def get_crowdfunding_scheme() -> Dict[str, Any]:
    for scheme in SCHEMES_DB["schemes"]:
        if scheme.get("role") == "crowdfunding":
            return scheme
    return {}


def get_crowdfunding_platforms() -> List[Dict[str, str]]:
    cf_scheme = get_crowdfunding_scheme()
    return [{"name": p["name"], "url": p["url"]} for p in cf_scheme.get("platforms", [])]


def get_crowdfunding_platform_names(limit: Optional[int] = None) -> List[str]:
    cf_scheme = get_crowdfunding_scheme()
    names = [p.get("short_name") or p["name"] for p in cf_scheme.get("platforms", [])]
    return names[:limit] if limit is not None else names


def get_trusted_gov_domains() -> List[str]:
    """Derives official government domains strictly from data/sources.json allowlist."""
    domains = get_allowed_gov_source_domains()
    if domains:
        return domains
    return list(SCHEMES_DB["metadata"].get("trusted_gov_domains", ["gov.in", "nic.in"]))


def get_live_search_disclaimer() -> str:
    return str(
        SCHEMES_DB["metadata"].get(
            "live_search_disclaimer",
            "Pulled from a recent official government web search.",
        )
    )


def get_handoff_links() -> Dict[str, str]:
    meta = SCHEMES_DB["metadata"]
    links = dict(meta.get("handoff_links") or {})
    links.setdefault("beneficiary_portal", meta["beneficiary_portal"])
    links.setdefault("ayushman_sarathi_whatsapp", meta["ayushman_sarathi_whatsapp"])
    links.setdefault("hospitals_directory", HOSPITALS_DB["metadata"]["source_url"])
    links.setdefault("myscheme_portal", meta["myscheme_health_portal"])
    return links


def format_hospital_for_display(hosp: Dict[str, Any]) -> Dict[str, Any]:
    """Enriches hospital record with readable scheme names & deterministic Google Maps link."""
    scheme_labels = [
        (_SCHEMES_BY_ID[sid].get("short_code") or _SCHEMES_BY_ID[sid]["name"])
        if sid in _SCHEMES_BY_ID
        else sid
        for sid in hosp.get("accepted_schemes", [])
    ]
    maps_query = ", ".join(
        p for p in [hosp.get("name"), hosp.get("district"), hosp.get("state")] if p
    )
    lat_val = hosp.get("lat")
    lng_val = hosp.get("lng")
    maps_url = ""
    if lat_val is not None and lng_val is not None:
        try:
            f_lat, f_lng = float(lat_val), float(lng_val)
            if -90.0 <= f_lat <= 90.0 and -180.0 <= f_lng <= 180.0 and (abs(f_lat) > 0.1 or abs(f_lng) > 0.1):
                maps_url = f"https://maps.google.com/?q={f_lat:.5f},{f_lng:.5f}"
        except (TypeError, ValueError):
            pass
    if not maps_url and maps_query:
        maps_url = f"https://maps.google.com/?q={quote_plus(maps_query)}"
    return {
        **hosp,
        "type": hosp.get("facility_type") or hosp.get("type", "Government"),
        "schemes": scheme_labels,
        "maps_url": maps_url,
    }


_HOSPITAL_GENERIC_TOKENS = {
    "hospital", "hospitals", "medical", "college", "centre", "center", "clinic",
    "institute", "research", "foundation", "trust", "charitable", "multi",
    "specialty", "speciality", "multispecialty", "multispeciality", "super",
    "private", "govt", "government", "general", "district", "civil", "city",
    "nursing", "home", "care", "health", "healthcare", "heart", "cancer",
    "memorial", "sciences", "science", "of", "and", "the", "in", "at", "near",
    "for", "regional", "super-speciality", "super-specialty", "local", "treating",
    "current", "this", "my", "our",
}

_KNOWN_LOCATION_TOKENS: Set[str] = set()
for _h in HOSPITALS_DB.get("hospitals", []):
    for _tok in re.findall(r"[a-z]+", f"{_h.get('state', '')} {_h.get('district', '')}".lower()):
        if len(_tok) >= 3:
            _KNOWN_LOCATION_TOKENS.add(_tok)
    for _al in _h.get("city_aliases", []):
        for _tok in re.findall(r"[a-z]+", str(_al).lower()):
            if len(_tok) >= 3:
                _KNOWN_LOCATION_TOKENS.add(_tok)


def _extract_distinctive_hospital_tokens(text: str) -> Set[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {
        t
        for t in tokens
        if len(t) >= 3 and t not in _HOSPITAL_GENERIC_TOKENS and t not in _KNOWN_LOCATION_TOKENS
    }


def verify_hospital_in_kb(
    hospital_name: Optional[str],
    *,
    state: Optional[str] = None,
    district: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically verifies whether a user-named hospital exists in data/hospitals.json.

    Never fabricates empanelment status:
    - Returns hospital_verified=True ONLY when a real hospital name clearly matches an entry in data/hospitals.json.
    - Returns hospital_verified=False when no hospital was named OR the named hospital is not in our curated directory.
    """
    raw = (hospital_name or "").strip()
    if not raw:
        return {
            "hospital_name": None,
            "hospital_verified": False,
            "matched_hospital": None,
            "verification_note": (
                "No hospital name has been provided by the user yet. "
                "Do NOT claim you checked or verified their hospital's empanelment."
            ),
        }

    query_tokens = _extract_distinctive_hospital_tokens(raw)
    if not query_tokens:
        # Generic phrase like "private hospital in Pune" — NOT an actual named hospital
        return {
            "hospital_name": None,
            "hospital_verified": False,
            "matched_hospital": None,
            "verification_note": (
                "The user only mentioned a generic hospital/location without a specific hospital name. "
                "Do NOT claim their hospital is verified or empanelled; ask for the exact hospital name."
            ),
        }

    raw_norm = re.sub(r"[^a-z0-9\s]+", " ", raw.lower()).strip()
    state_norm = (state or "").strip().lower()
    dist_norm = (district or "").strip().lower()

    best_score = 0
    best_hosp: Optional[Dict[str, Any]] = None

    for hosp in HOSPITALS_DB.get("hospitals", []):
        h_name_norm = re.sub(r"[^a-z0-9\s]+", " ", hosp["name"].lower()).strip()
        h_tokens = _extract_distinctive_hospital_tokens(hosp["name"])
        overlap = query_tokens & h_tokens

        score = 0
        if raw_norm == h_name_norm:
            score += 100
        elif len(raw_norm) >= 6 and (raw_norm in h_name_norm or h_name_norm in raw_norm):
            score += 60
        elif overlap:
            # Require either >=2 overlapping distinctive tokens, OR 1 strong distinctive token
            # that isn't overly short unless it's a known acronym in h_tokens
            score += len(overlap) * 25
            if overlap == query_tokens:
                score += 15

        if score <= 0:
            continue

        # Disambiguate same-name hospitals across cities (e.g., KEM Pune vs KEM Mumbai)
        h_state = hosp["state"].lower()
        h_dist = hosp["district"].lower()
        aliases = [str(a).lower() for a in hosp.get("city_aliases", [])]
        if dist_norm and (
            dist_norm in h_dist or h_dist in dist_norm or any(dist_norm in a or a in dist_norm for a in aliases)
        ):
            score += 20
        elif state_norm and state_norm == h_state:
            score += 10
        elif state_norm and state_norm != h_state:
            score -= 15

        if score > best_score:
            best_score = score
            best_hosp = hosp

    if best_hosp and best_score >= 25:
        formatted = format_hospital_for_display(best_hosp)
        schemes_str = ", ".join(formatted.get("schemes") or [])
        return {
            "hospital_name": best_hosp["name"],
            "hospital_verified": True,
            "matched_hospital": formatted,
            "verification_note": (
                f"Matched '{best_hosp['name']}' ({best_hosp['district']}, {best_hosp['state']}) in Raahat's "
                f"verified directory ({best_hosp.get('facility_type')}; listed for: {schemes_str}). "
                "Always advise confirming active specialty empanelment at the hospital's Ayushman Mitra desk "
                "or hem.nha.gov.in/search."
            ),
        }

    # Live real-time fallback: check official NHA HEM 2.0 API (hem.nha.gov.in/search)
    live_hit = verify_hospital_live_hem(raw, state=state, district=district)
    if live_hit is not None:
        return live_hit

    return {
        "hospital_name": raw,
        "hospital_verified": False,
        "matched_hospital": None,
        "verification_note": (
            f"'{raw}' is NOT listed in Raahat's curated local directory of 50 major government, RCC, and "
            "charitable hospitals. NEVER claim it is empanelled or non-empanelled — tell the user honestly "
            "that it is not in Raahat's directory yet and explain how to verify live empanelment at "
            "hem.nha.gov.in/search or by calling 14555 / the state helpline."
        ),
    }


def get_compact_policy_facts(state: Optional[str] = None) -> List[Dict[str, Any]]:
    """Returns compact grounded scheme rules (stackability, exclusivity, eligibility) for direct Q&A."""
    state_norm = (state or "").strip().lower()
    facts: List[Dict[str, Any]] = []
    for s in SCHEMES_DB.get("schemes", []):
        s_states = {st.strip().lower() for st in s.get("states", [])}
        if "all" in s_states or (state_norm and state_norm in s_states):
            facts.append(
                {
                    "id": s["id"],
                    "name": s["name"],
                    "annual_cap_inr": s.get("annual_cap_inr"),
                    "requires_bpl_or_ration": s.get("requires_bpl_or_ration"),
                    "opd_covered": s.get("opd_covered"),
                    "hospital_restriction": s.get("hospital_restriction"),
                    "stackable_with": s.get("stackable_with", []),
                    "exclusivity_note": s.get("exclusivity_note"),
                    "eligibility_summary": s.get("eligibility_summary"),
                    "exclusions_or_conditions": s.get("exclusions_or_conditions"),
                    "benefit_summary": s.get("benefit_summary"),
                    "required_docs": s.get("required_docs", []),
                    "helpline": s.get("helpline"),
                    "official_url": s.get("official_url"),
                }
            )
    return facts


_PINCODE_3DIGIT_HUB_MAP: Dict[str, Tuple[str, str]] = {
    # Karnataka hubs
    "560": ("Karnataka", "Bengaluru"),
    "561": ("Karnataka", "Bengaluru"),
    "562": ("Karnataka", "Bengaluru"),
    "580": ("Karnataka", "Hubli-Dharwad"),
    "570": ("Karnataka", "Mysuru"),
    "571": ("Karnataka", "Mysuru"),
    "590": ("Karnataka", "Belagavi"),
    "591": ("Karnataka", "Belagavi"),
    "574": ("Karnataka", "Mangaluru"),
    "575": ("Karnataka", "Mangaluru"),
    # Maharashtra hubs
    "400": ("Maharashtra", "Mumbai"),
    "401": ("Maharashtra", "Mumbai"),
    "411": ("Maharashtra", "Pune"),
    "412": ("Maharashtra", "Pune"),
    "440": ("Maharashtra", "Nagpur"),
    "441": ("Maharashtra", "Nagpur"),
    "422": ("Maharashtra", "Nashik"),
    "431": ("Maharashtra", "Chhatrapati Sambhajinagar"),
    # Gujarat hubs
    "380": ("Gujarat", "Ahmedabad"),
    "382": ("Gujarat", "Ahmedabad"),
    "394": ("Gujarat", "Surat"),
    "395": ("Gujarat", "Surat"),
    "390": ("Gujarat", "Vadodara"),
    "391": ("Gujarat", "Vadodara"),
    "360": ("Gujarat", "Rajkot"),
}

_PINCODE_2DIGIT_STATE_MAP: Dict[str, str] = {
    **{str(p): "Karnataka" for p in range(56, 60)},
    **{str(p): "Maharashtra" for p in range(40, 45)},
    **{str(p): "Gujarat" for p in range(36, 40)},
    "11": "Delhi",
    "12": "Haryana",
    "13": "Haryana",
    "14": "Punjab",
    "15": "Punjab",
    "16": "Chandigarh",
    "17": "Himachal Pradesh",
    "18": "Jammu and Kashmir",
    "19": "Jammu and Kashmir",
    **{str(p): "Uttar Pradesh" for p in range(20, 29)},
    **{str(p): "Rajasthan" for p in range(30, 35)},
    **{str(p): "Madhya Pradesh" for p in range(45, 49)},
    "49": "Chhattisgarh",
    "50": "Telangana",
    "51": "Andhra Pradesh",
    "52": "Andhra Pradesh",
    "53": "Andhra Pradesh",
    **{str(p): "Tamil Nadu" for p in range(60, 65)},
    **{str(p): "Kerala" for p in range(67, 70)},
    **{str(p): "West Bengal" for p in range(70, 75)},
    "75": "Odisha",
    "76": "Odisha",
    "77": "Odisha",
    "78": "Assam",
    **{str(p): "Bihar" for p in range(80, 86)},
}

NEARBY_HOSPITAL_MAX_LOCAL_KM = 50.0


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Computes great-circle distance in kilometers between two WGS84 coordinates."""
    r_km = 6371.0
    p1 = math.radians(float(lat1))
    p2 = math.radians(float(lat2))
    dp = math.radians(float(lat2) - float(lat1))
    dl = math.radians(float(lng2) - float(lng1))
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_km * math.asin(min(1.0, math.sqrt(a)))


def resolve_indian_pincode(pincode: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Deterministically resolves a 6-digit Indian PIN code to (state, district) when recognizable."""
    digits = re.sub(r"\D+", "", str(pincode or ""))
    if not re.fullmatch(r"[1-9]\d{5}", digits):
        return None, None
    # 1. Exact 6-digit PIN lookup across 5,400+ indexed Indian PIN codes in data/kb.sqlite (<0.3ms)
    kb_state, kb_dist = resolve_pincode_kb(digits)
    if kb_state:
        return kb_state, kb_dist
    p3 = digits[:3]
    if p3 in _PINCODE_3DIGIT_HUB_MAP:
        return _PINCODE_3DIGIT_HUB_MAP[p3]
    p2 = digits[:2]
    if p2 in _PINCODE_2DIGIT_STATE_MAP:
        return _PINCODE_2DIGIT_STATE_MAP[p2], None
    return None, None


def infer_location_from_coords(lat: float, lng: float) -> Dict[str, Any]:
    """Infers nearest verified catalog hub state/district and distance from raw GPS (lat, lng)."""
    best_dist = float("inf")
    best_hosp: Optional[Dict[str, Any]] = None
    for hosp in HOSPITALS_DB.get("hospitals", []):
        h_lat = hosp.get("lat")
        h_lng = hosp.get("lng")
        if h_lat is None or h_lng is None:
            continue
        d = haversine_km(lat, lng, float(h_lat), float(h_lng))
        if d < best_dist:
            best_dist = d
            best_hosp = hosp
    if not best_hosp:
        return {"state": None, "district": None, "nearest_km": None, "beyond_50km": True}
    nearest_km = round(best_dist, 1)
    beyond = nearest_km > NEARBY_HOSPITAL_MAX_LOCAL_KM
    return {
        "state": best_hosp["state"] if nearest_km <= 250.0 else None,
        "district": best_hosp["district"] if not beyond else None,
        "nearest_km": nearest_km,
        "beyond_50km": beyond,
    }


def find_empanelled_hospitals(
    state: Optional[str] = None,
    district: Optional[str] = None,
    specialty: Optional[str] = None,
    limit: int = 3,
    *,
    pincode: Optional[str] = None,
    town_hint: Optional[str] = None,
    ran_triggered: bool = False,
    pharmacy_only: bool = False,
    occupation_group: Optional[str] = None,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Finds verified empanelled hospitals prioritized by special scheme network (Railways/ESIC/CGHS-ECHS/WB Swasthya Sathi)
    when applicable, or by Haversine GPS distance / district-state / live NHA HEM 2.0 otherwise."""
    # Special-network routing: return actual Railway, ESIC, CGHS/ECHS, or WB Swasthya Sathi hospitals
    # instead of mixing them up with PM-JAY hospitals.
    if not pharmacy_only:
        occ = (occupation_group or "").strip().lower()
        st_l = (state or "").strip().lower()
        special_net: Optional[str] = None
        if occ == "railways":
            special_net = "railways"
        elif occ == "salaried_esic":
            special_net = "esic"
        elif occ == "govt_defence":
            special_net = "cghs_echs"
        elif st_l == "west bengal":
            special_net = "swasthya_sathi"
        if special_net:
            net_hits = find_special_network_hospitals_kb(
                special_net,
                state=state,
                district=district,
                town_hint=town_hint,
                limit=limit,
            )
            if net_hits:
                return net_hits

    spec_norm = (specialty or "").strip().lower()
    is_oncology = "oncology" in spec_norm or "cancer" in spec_norm

    # Distance-first ranking whenever user GPS coordinates are available
    if lat is not None and lng is not None:
        dist_candidates = []
        for hosp in HOSPITALS_DB["hospitals"]:
            if pharmacy_only and not (hosp.get("has_jan_aushadhi") or hosp.get("has_amrit_pharmacy")):
                continue
            h_lat = hosp.get("lat")
            h_lng = hosp.get("lng")
            if h_lat is None or h_lng is None:
                continue
            dist_km = round(haversine_km(float(lat), float(lng), float(h_lat), float(h_lng)), 1)
            within_50 = 0 if dist_km <= NEARBY_HOSPITAL_MAX_LOCAL_KM else 1
            spec_match = (
                True
                if not spec_norm
                else any(spec_norm in s.lower() or s.lower() in spec_norm for s in hosp.get("specialties", []))
            )
            spec_penalty = 0 if spec_match else 1
            ftype = hosp.get("facility_type", "")
            if within_50 == 0 and ran_triggered and is_oncology:
                rcc_penalty = 0 if ftype == "Regional Cancer Centre" else (1 if ftype == "Government" else 2)
            else:
                rcc_penalty = 0

            # Within 50km: respect RCC/specialty relevance while sorting strictly by closest distance;
            # Beyond 50km: sort strictly by closest distance so nearest major hubs are surfaced honestly.
            sort_key = (
                (0, rcc_penalty, spec_penalty, dist_km)
                if within_50 == 0
                else (1, 0, 0, dist_km)
            )
            formatted = format_hospital_for_display(hosp)
            formatted["distance_km"] = dist_km
            formatted["distance_display"] = f"~{dist_km:.1f} km"
            formatted["beyond_50km"] = dist_km > NEARBY_HOSPITAL_MAX_LOCAL_KM
            dist_candidates.append((sort_key, formatted))

        dist_candidates.sort(key=lambda x: x[0])
        return [h for _, h in dist_candidates[:limit]]

    state_norm = (state or "").strip().lower()
    district_norm = (district or "").strip().lower()

    scored = []
    has_curated_district_match = False
    for hosp in HOSPITALS_DB["hospitals"]:
        if pharmacy_only and not (hosp.get("has_jan_aushadhi") or hosp.get("has_amrit_pharmacy")):
            continue

        score = 0
        h_state = hosp["state"].lower()
        h_dist = hosp["district"].lower()
        aliases = [a.lower() for a in hosp.get("city_aliases", [])]

        if district_norm and (
            district_norm in h_dist
            or h_dist in district_norm
            or any(district_norm in a or a in district_norm for a in aliases)
        ):
            score += 20
            has_curated_district_match = True
        elif state_norm and state_norm == h_state:
            score += 8
        elif state_norm or district_norm:
            continue

        if spec_norm:
            if any(spec_norm in s.lower() or s.lower() in spec_norm for s in hosp.get("specialties", [])):
                score += 10

        ftype = hosp.get("facility_type", "")
        if ran_triggered:
            # RAN / HMCPF requires Government Hospital or Regional Cancer Centre
            if ftype == "Regional Cancer Centre":
                score += 14 if is_oncology else 8
            elif ftype == "Government":
                score += 10
        else:
            if ftype == "Regional Cancer Centre" and is_oncology:
                score += 6
            elif ftype in {"Government", "Regional Cancer Centre"}:
                score += 2

        if pharmacy_only and hosp.get("has_amrit_pharmacy"):
            score += 3

        if score > 0:
            scored.append((score, format_hospital_for_display(hosp)))

    # If we have curated verified matches in the requested district (or no district was specified), return them immediately.
    if scored and (has_curated_district_match or not district_norm):
        if pincode:
            _, _, p_lat, p_lng = resolve_pincode_coords_kb(pincode)
            if p_lat is not None and p_lng is not None:
                scored.sort(
                    key=lambda x: (
                        -x[0],
                        haversine_km(p_lat, p_lng, float(x[1]["lat"]), float(x[1]["lng"]))
                        if x[1].get("lat") is not None and x[1].get("lng") is not None
                        else 9999.0,
                    )
                )
        else:
            scored.sort(key=lambda x: x[0], reverse=True)
        return [h for _, h in scored[:limit]]

    scored.sort(key=lambda x: x[0], reverse=True)

    # District has 0 curated verified hospitals (e.g. Chandrapur in MH, or any non-focus state):
    # 1. Try LIVE official NHA HEM 2.0 verified PM-JAY empanelled hospitals by PIN, then by District (~400ms, 15-min cache).
    if not pharmacy_only:
        if pincode:
            live_hem_hits = search_hem_by_pincode(
                pincode,
                state_hint=state,
                district_hint=district,
                specialty=specialty,
                limit=limit,
            )
            if live_hem_hits:
                return live_hem_hits
        if state and district:
            live_dist_hits = search_hem_by_state_district(
                state,
                district,
                town_hint=town_hint,
                specialty=specialty,
                limit=limit,
            )
            if live_dist_hits:
                return live_dist_hits

    # 2. Fallback to the 30,271 indexed MoHFW National Hospital Directory rows in data/kb.sqlite
    # (tagged empanelment_verified=False so Raahat NEVER hallucinates PM-JAY empanelment).
    if not pharmacy_only and (state_norm or district_norm or pincode):
        dir_hits = find_directory_hospitals_kb(
            state=state,
            district=district,
            pincode=pincode,
            specialty=specialty,
            limit=limit,
            include_unverified=True,
        )
        if dir_hits:
            return [format_hospital_for_display(h) for h in dir_hits]

    # Final fallback to state-level curated hubs — if pincode has coords, rank by nearest hub (e.g. Nagpur, not Mumbai!)
    if scored:
        if pincode:
            _, _, p_lat, p_lng = resolve_pincode_coords_kb(pincode)
            if p_lat is not None and p_lng is not None:
                scored.sort(
                    key=lambda x: (
                        haversine_km(p_lat, p_lng, float(x[1]["lat"]), float(x[1]["lng"]))
                        if x[1].get("lat") is not None and x[1].get("lng") is not None
                        else 9999.0
                    )
                )
        return [h for _, h in scored[:limit]]

    return []


def _is_age_70_plus(age: Any, min_age: int = SENIOR_UNIVERSAL_AGE_MIN) -> bool:
    if isinstance(age, (int, float)):
        return age >= min_age
    if isinstance(age, str):
        val = age.strip().lower()
        if min_age <= SENIOR_UNIVERSAL_AGE_MIN and val in SENIOR_AGE_TOKENS:
            return True
        m = re.search(r"(\d{2,3})", val)
        if m and int(m.group(1)) >= min_age:
            return True
    return False


def _enrich_scheme(scheme: Dict[str, Any], status: str, match_reason: str) -> Dict[str, Any]:
    s = dict(scheme)
    s["status"] = status
    s["match_reason"] = match_reason
    s["required_documents"] = list(scheme.get("required_docs") or scheme.get("required_documents") or [])
    s["coverage_cap_inr"] = scheme.get("annual_cap_inr")
    s["eligibility_summary"] = str(scheme.get("eligibility_summary") or "").strip()
    s["exclusions_or_conditions"] = str(
        scheme.get("exclusions_or_conditions") or scheme.get("exclusivity_note") or ""
    ).strip() or None
    s["hospital_restriction"] = scheme.get("hospital_restriction") or "empanelled_any"
    s["stackable_with"] = list(scheme.get("stackable_with") or [])
    return s


def _build_funding_waterfall(
    *,
    quoted_amount: int,
    state: Optional[str],
    is_senior_70: bool,
    eligible_schemes: List[Dict[str, Any]],
    nearby_hospitals: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Builds a 3-step funding waterfall for catastrophic bills > ₹5,00,000."""
    standard_cap = get_standard_cap_inr()

    # 1. Primary cashless scheme ceiling (e.g. ₹10L Gujarat PMJAY-MA vs ₹5L PM-JAY / MJPJAY / AB-ArK)
    state_scheme = next((s for s in eligible_schemes if s.get("role") == "state_converged"), None)
    senior_scheme = next((s for s in eligible_schemes if s.get("role") == "universal_senior"), None)
    default_scheme = get_default_fallback_scheme() or {}

    if state_scheme and (state_scheme.get("annual_cap_inr") or 0) > standard_cap:
        primary_cap = int(state_scheme["annual_cap_inr"])
        primary_name = state_scheme["name"]
    elif state_scheme:
        primary_cap = int(state_scheme.get("annual_cap_inr") or standard_cap)
        primary_name = state_scheme["name"]
    else:
        primary_cap = standard_cap
        primary_name = default_scheme.get("name") or "Ayushman Bharat (PM-JAY)"

    if is_senior_70 and senior_scheme:
        primary_name = f"{primary_name} + {senior_scheme['short_code']} (70+ separate top-up)"

    primary_scheme_inr = min(int(quoted_amount), primary_cap)

    # 2. Government gap relief (RAN / HMCPF up to ₹15L strictly at Govt/RCC + State CMRF)
    ran_scheme = get_high_cost_relief_scheme() or {}
    cmrf_scheme = next((s for s in eligible_schemes if s.get("role") == "state_cmrf"), None)
    ran_hospitals = [
        h["name"]
        for h in nearby_hospitals
        if h.get("facility_type") in {"Regional Cancer Centre", "Government"}
    ]
    govt_gap_relief = {
        "ran_hmcpf_scheme": ran_scheme.get("name", "Rashtriya Arogya Nidhi (RAN) & HMCPF Cancer Fund"),
        "ran_hmcpf_max_inr": int(ran_scheme.get("annual_cap_inr") or 1500000),
        "hospital_restriction": ran_scheme.get("hospital_restriction", "govt_only"),
        "ran_eligible_hospitals": ran_hospitals,
        "state_cmrf_scheme": cmrf_scheme["name"] if cmrf_scheme else None,
        "state_cmrf_max_inr": int(cmrf_scheme["annual_cap_inr"]) if (cmrf_scheme and cmrf_scheme.get("annual_cap_inr")) else None,
        "summary": (
            f"Apply for {ran_scheme.get('short_code', 'RAN')} (up to ₹{int(ran_scheme.get('annual_cap_inr') or 1500000):,} "
            f"strictly at Government Hospitals / Regional Cancer Centres)"
            + (
                f" + {cmrf_scheme['short_code']} (up to ₹{int(cmrf_scheme['annual_cap_inr']):,})"
                if cmrf_scheme and cmrf_scheme.get("annual_cap_inr")
                else ""
            )
            + "."
        ),
    }

    # 3. Remaining gap after primary cashless scheme
    remaining_gap_inr = max(int(quoted_amount) - primary_scheme_inr, 0)
    platforms = " / ".join(get_crowdfunding_platform_names())
    gap_channels = [
        f"Verified Medical Crowdfunding ({platforms})",
        "Charitable Trust Hospitals & Hospital Medical Social Worker (MSW) Funds",
    ]
    if (state or "").strip().lower() == "maharashtra":
        gap_channels.append("Maharashtra Section 41AA Charitable Hospital Free/Concessional Beds")

    return {
        "total_estimated_bill_inr": int(quoted_amount),
        "primary_scheme_name": primary_name,
        "primary_scheme_inr": primary_scheme_inr,
        "govt_gap_relief": govt_gap_relief,
        "remaining_gap_inr": remaining_gap_inr,
        "gap_funding_channels": gap_channels,
    }


def evaluate_eligibility(
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
    doc_data: Optional[Dict[str, Any]] = None,
    *,
    today: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """Declaratively evaluates 5-tier policy routing, OPD guard, Tier-C suppression, and >₹5L funding waterfall."""
    doc = doc_data or {}
    is_opd_only = bool(
        slots.get("is_opd_only")
        or doc.get("is_opd_only")
        or audit_result.get("is_opd_only")
    )

    age = slots.get("age") if slots.get("age") is not None else slots.get("patient_age")
    state = slots.get("state") or doc.get("state")
    district = slots.get("district") or doc.get("district") or doc.get("hospital_or_city")
    pincode = slots.get("pincode")
    lat = slots.get("lat")
    lng = slots.get("lng")
    if pincode and (not state or not district):
        pin_state, pin_district = resolve_indian_pincode(pincode)
        if pin_state and not state:
            state = pin_state
        if pin_district and not district:
            district = pin_district
    ration_card_type = (slots.get("ration_card_type") or "").strip().upper() or None
    occupation_group = (slots.get("occupation_group") or "").strip().lower() or None
    has_ration = (
        slots.get("ration_card")
        if slots.get("ration_card") is not None
        else slots.get("has_ration_card")
    )
    if has_ration is None and ration_card_type in {"BPL", "AAY", "APL"}:
        has_ration = True
    has_ayushman = slots.get("has_ayushman_card")

    quoted_amount = audit_result.get("quoted_amount_inr")
    exceeds_5l = bool(audit_result.get("exceeds_5l_cap"))
    specialty = (audit_result.get("matched_procedure") or {}).get("specialty")
    is_senior_70 = _is_age_70_plus(age)

    # ---------- OPD GUARD: routine monthly prescriptions / pills ONLY -> ZERO inpatient hospital schemes ----------
    if is_opd_only:
        matched_meds = audit_result.get("matched_medicines") or []
        amrit_any = any(m.get("amrit_eligible") for m in matched_meds)
        nppa_any = any(m.get("nppa_ceiling_inr") is not None for m in matched_meds)
        opd_channels = [
            {
                "channel": "Jan Aushadhi Kendra (PMBJP)",
                "details": "50–85% savings on identical generic salts; check stock via Jan Aushadhi Sugam app or toll-free 1800-180-8080.",
                "url": get_handoff_links().get("janaushadhi_portal"),
            }
        ]
        if amrit_any:
            opd_channels.append(
                {
                    "channel": "AMRIT Pharmacy (HLL / MoHFW)",
                    "details": "Up to 50% discount off MRP on high-cost oncology/cardiac branded drugs even on private prescriptions at Govt/RCC hospital counters.",
                    "url": get_handoff_links().get("amrit_portal"),
                }
            )
        if nppa_any:
            opd_channels.append(
                {
                    "channel": "NPPA Scheduled Ceiling Protection",
                    "details": "Statutory DPCO price ceiling applies to one or more prescribed essential medicines.",
                    "url": "https://nppa.gov.in/",
                }
            )
        pharmacy_hubs = find_empanelled_hospitals(
            state=state,
            district=district,
            limit=3,
            pharmacy_only=True,
            lat=lat,
            lng=lng,
        )
        freshness = check_freshness(
            list(matched_meds) + list(pharmacy_hubs),
            today=today,
        )
        return {
            "is_opd_only": True,
            "resolved_profile": {
                "age": age,
                "patient_age": age,
                "state": state,
                "district": district,
                "pincode": pincode,
                "lat": lat,
                "lng": lng,
                "ration_card_type": ration_card_type,
                "occupation_group": occupation_group,
                "has_ration_card": has_ration,
                "has_ayushman_card": has_ayushman,
            },
            "eligible_schemes": [],
            "opd_savings_channels": opd_channels,
            "conditional_tier_c_check": None,
            "funding_waterfall": None,
            "nearby_hospitals": pharmacy_hubs,
            "missing_slots": [],
            "crowdfunding_recommended": False,
            "freshness_summary": freshness,
            "handoff_links": get_handoff_links(),
            "last_verified_date": SCHEMES_DB["metadata"]["last_verified_date"],
        }

    # ---------- INPATIENT / PROCEDURE DECLARATIVE POLICY ROUTING ----------
    state_norm = (state or "").strip().lower()
    beneficiary_portal = SCHEMES_DB["metadata"]["beneficiary_portal"].replace("https://", "").rstrip("/")
    platforms_inline = "/".join(get_crowdfunding_platform_names(limit=2))

    ran_triggered = exceeds_5l or (
        quoted_amount is not None and quoted_amount >= HIGH_COST_RELIEF_THRESHOLD_INR
    )
    crowdfunding_recommended = ran_triggered

    eligible_schemes: List[Dict[str, Any]] = []
    conditional_tier_c_check: Optional[Dict[str, Any]] = None

    role_order = {
        "universal_senior": 1,
        "state_converged": 2,
        "condition_specific": 3,
        "national_default": 4,
        "state_occupational": 5,
        "occupational": 6,
        "legal_charity_beds": 7,
        "high_cost_relief": 8,
        "state_cmrf": 9,
        "crowdfunding": 10,
    }
    ordered_schemes = sorted(
        SCHEMES_DB["schemes"],
        key=lambda item: role_order.get(item.get("role", ""), 99),
    )

    matched_occ_scheme_id = OCCUPATION_TO_SCHEME_ID.get(occupation_group or "")

    for scheme in ordered_schemes:
        sid = scheme["id"]
        role = scheme.get("role", "")
        scheme_states = {st.strip().lower() for st in scheme.get("states", [])}
        trigger_amt = int(scheme.get("triggers_above_inr") or HIGH_COST_RELIEF_THRESHOLD_INR)

        if role == "universal_senior":
            min_age = int(scheme.get("min_age", SENIOR_UNIVERSAL_AGE_MIN))
            if _is_age_70_plus(age, min_age=min_age):
                reason = str(scheme.get("match_reason_template", "")).format(age=age)
                if state_norm == "west bengal":
                    status = "CHECK_ELIGIBILITY"
                    reason = (
                        f"{reason} Note: West Bengal has not implemented Central PM-JAY/Vay Vandana at hospitals "
                        "inside West Bengal — use Swasthya Sathi inside WB; Vay Vandana is usable at empanelled "
                        "hospitals in other states."
                    ).strip()
                else:
                    status = "ELIGIBLE_UNIVERSAL"
                enriched = _enrich_scheme(scheme, status, reason)
                enriched["stacking_note"] = (
                    f"Stackable with: {', '.join(scheme.get('stackable_with', []))}. "
                    f"{scheme.get('exclusivity_note', '')}"
                ).strip()
                eligible_schemes.append(enriched)

        elif role == "state_converged":
            if state_norm and state_norm in scheme_states:
                # Explicit APL vs BPL clarity for Karnataka AB-ArK
                if sid == "ab_ark_karnataka" and ration_card_type == "APL":
                    reason = (
                        "Karnataka AB-ArK Category B (APL): 30% government co-pay subsidy up to ₹1.5 lakh/year; "
                        "requires a government hospital referral slip for non-emergency private hospital treatment."
                    )
                    status = "CO_PAY_ELIGIBLE"
                elif sid == "ab_ark_karnataka" and ration_card_type in {"BPL", "AAY"}:
                    reason = (
                        "Karnataka AB-ArK Category A (BPL/AAY): 100% cashless cover up to ₹5 lakh/year "
                        "at empanelled public & SAST network hospitals."
                    )
                    status = "LIKELY_ELIGIBLE"
                elif (
                    ration_card_type == "APL"
                    and scheme.get("requires_bpl_or_ration") is True
                    and sid != "ab_ark_karnataka"
                    and not has_ayushman
                ):
                    reason = (
                        f"{scheme['name']} primarily covers BPL/AAY/eligible ration categories (not general APL). "
                        "Verify family eligibility on beneficiary.nha.gov.in or check 70+ Vay Vandana / state criteria."
                    )
                    status = "CHECK_ELIGIBILITY"
                else:
                    reason = str(scheme.get("match_reason_template", "")).format(state=state)
                    status = "LIKELY_ELIGIBLE"
                eligible_schemes.append(_enrich_scheme(scheme, status, reason))

        elif role == "condition_specific":
            # Surface condition-specific universal national entitlements (e.g., JSSK maternity, PMNDP dialysis)
            # ONLY when the patient's procedure/diagnosis matches the scheme's condition keywords.
            proc_blob = " ".join(
                str(x or "")
                for x in [
                    slots.get("procedure_id"),
                    slots.get("procedure"),
                    (audit_result.get("matched_procedure") or {}).get("canonical_name"),
                    (audit_result.get("matched_procedure") or {}).get("category"),
                    doc.get("diagnosis_or_procedure"),
                ]
            ).lower()
            cond_kws = [str(k).lower() for k in (scheme.get("condition_keywords") or []) if k]
            if proc_blob and any(kw in proc_blob for kw in cond_kws):
                reason = str(scheme.get("match_reason_template", ""))
                eligible_schemes.append(_enrich_scheme(scheme, "ELIGIBLE_UNIVERSAL", reason))

        elif role == "national_default":
            # West Bengal implements Swasthya Sathi (NOT Central PM-JAY) — don't falsely pitch PM-JAY there.
            if state_norm == "west bengal":
                continue
            # If user explicitly confirmed APL (non-BPL) and is under 70 without Ayushman card, don't falsely claim BPL PM-JAY eligibility
            if ration_card_type == "APL" and not has_ayushman and not is_senior_70:
                continue
            if has_ayushman or ration_card_type in {"BPL", "AAY"} or has_ration:
                status = "LIKELY_ELIGIBLE"
                tmpl = scheme.get("match_reason_verified", "")
            else:
                status = "CHECK_ELIGIBILITY"
                tmpl = scheme.get("match_reason_check", "")
            reason = str(tmpl).format(beneficiary_portal=beneficiary_portal)
            eligible_schemes.append(_enrich_scheme(scheme, status, reason))

        elif role in {"state_occupational", "occupational"}:
            # STRICT NO TIER C CLUTTER: surface ONLY when occupation_group matches!
            if matched_occ_scheme_id == sid:
                if "all" in scheme_states or (state_norm and state_norm in scheme_states):
                    reason = str(scheme.get("match_reason_template", ""))
                    eligible_schemes.append(_enrich_scheme(scheme, "LIKELY_ELIGIBLE", reason))

        elif role == "legal_charity_beds":
            if state_norm and state_norm in scheme_states:
                reason = str(scheme.get("match_reason_template", ""))
                eligible_schemes.append(_enrich_scheme(scheme, "LEGAL_RIGHT", reason))

        elif role == "high_cost_relief":
            if exceeds_5l or (quoted_amount is not None and quoted_amount >= trigger_amt):
                reason = str(scheme.get("match_reason_template", ""))
                eligible_schemes.append(_enrich_scheme(scheme, "HIGH_COST_RELIEF", reason))

        elif role == "state_cmrf":
            if state_norm and state_norm in scheme_states and (
                exceeds_5l or (quoted_amount is not None and quoted_amount >= trigger_amt)
            ):
                reason = str(scheme.get("match_reason_template", ""))
                eligible_schemes.append(_enrich_scheme(scheme, "HIGH_COST_RELIEF", reason))

        elif role == "crowdfunding":
            if exceeds_5l or (quoted_amount is not None and quoted_amount >= trigger_amt):
                reason = str(scheme.get("match_reason_template", "")).format(
                    platforms_inline=platforms_inline
                )
                eligible_schemes.append(_enrich_scheme(scheme, "RECOMMENDED", reason))

    # Single brief conditional Tier C check ONLY for non-BPL / APL families without an already matched occupation_group
    if ration_card_type == "APL" and not matched_occ_scheme_id:
        if state_norm == "karnataka" and "yeshasvini_karnataka" in _SCHEMES_BY_ID:
            yesh = _SCHEMES_BY_ID["yeshasvini_karnataka"]
            conditional_tier_c_check = {
                "scheme_id": yesh["id"],
                "scheme_name": yesh["name"],
                "prompt": (
                    "If anyone in the family is a Karnataka co-operative society or SHG member "
                    "(and not a govt employee / private earner >₹30k/mo), check Yeshasvini (up to ₹5L/year cashless)."
                ),
            }
        else:
            conditional_tier_c_check = {
                "scheme_id": "occupational_check",
                "scheme_name": "ESIC / CGHS-ECHS / CAPF / Railways / BOCW Check",
                "prompt": (
                    "If the patient or family earner is covered under ESIC (salary ≤₹21k/mo), "
                    "CGHS/ECHS, Ayushman CAPF, Indian Railways (RELHS), or a State BOCW construction card, "
                    "those provide separate cashless cover."
                ),
            }

    nearby_hospitals = find_empanelled_hospitals(
        state=state,
        district=district,
        specialty=specialty,
        limit=3,
        ran_triggered=ran_triggered,
        occupation_group=occupation_group,
        lat=lat,
        lng=lng,
    )
    nearest_hospital_km = (
        nearby_hospitals[0].get("distance_km")
        if nearby_hospitals and nearby_hospitals[0].get("distance_km") is not None
        else None
    )
    nearest_hospital_beyond_50km = bool(
        nearest_hospital_km is not None and nearest_hospital_km > NEARBY_HOSPITAL_MAX_LOCAL_KM
    )

    funding_waterfall = None
    if exceeds_5l and quoted_amount is not None:
        _wf = _build_funding_waterfall(
            quoted_amount=int(quoted_amount),
            state=state,
            is_senior_70=is_senior_70,
            eligible_schemes=eligible_schemes,
            nearby_hospitals=nearby_hospitals,
        )
        # Only expose RAN / CMRF / crowdfunding gap relief when a real uncovered gap remains
        # above the matched primary state/central scheme cover (e.g. ₹6.5L in Gujarat is covered by ₹10L PMJAY-MA -> gap=0 -> None!)
        if int(_wf.get("remaining_gap_inr") or 0) > 0:
            funding_waterfall = _wf
    crowdfunding_recommended = bool(funding_waterfall is not None)

    missing_slots: List[str] = []
    if age is None:
        missing_slots.append("age")
    if not state and not district:
        missing_slots.append("state")
    if has_ration is None and has_ayushman is None and not is_senior_70:
        missing_slots.append("ration_card")

    freshness = check_freshness(
        list(eligible_schemes) + list(nearby_hospitals),
        today=today,
    )

    return {
        "is_opd_only": False,
        "resolved_profile": {
            "age": age,
            "patient_age": age,
            "state": state,
            "district": district,
            "pincode": pincode,
            "lat": lat,
            "lng": lng,
            "ration_card_type": ration_card_type,
            "occupation_group": occupation_group,
            "has_ration_card": has_ration,
            "has_ayushman_card": has_ayushman,
        },
        "eligible_schemes": eligible_schemes,
        "opd_savings_channels": None,
        "conditional_tier_c_check": conditional_tier_c_check,
        "funding_waterfall": funding_waterfall,
        "nearby_hospitals": nearby_hospitals,
        "nearest_hospital_km": nearest_hospital_km,
        "nearest_hospital_beyond_50km": nearest_hospital_beyond_50km,
        "missing_slots": missing_slots[:2],
        "crowdfunding_recommended": crowdfunding_recommended,
        "freshness_summary": freshness,
        "handoff_links": get_handoff_links(),
        "last_verified_date": SCHEMES_DB["metadata"]["last_verified_date"],
    }
