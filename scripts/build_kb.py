#!/usr/bin/env python3
"""Build Raahat's read-only, FTS5-indexed SQLite Knowledge Base (data/kb.sqlite).

Combines:
  1. Curated, human-verified JSON records:
     - data/hospitals.json  (verified PM-JAY / MJPJAY / AB-ArK / PMJAY-MA empanelled hospitals)
     - data/medicines.json  (curated medicines with brand aliases, NPPA implant caps, AMRIT flags)
     - data/procedures.json (curated PM-JAY HBP surgical/medical packages & doctor questions)
  2. Authoritative All-India Open Government Datasets:
     - PMBI Jan Aushadhi Product List (2,479 official generic medicines + MRP + branded compare price)
     - MoHFW National Hospital Directory via data.gov.in (30,273 hospitals across all 36 States & UTs,
       tagged empanelment_verified=0 so Raahat NEVER hallucinates PM-JAY empanelment)
  3. Auto-derived All-India 6-digit PIN Code lookup table (state, district, centroid lat/lng).

Usage:
  .venv/bin/python scripts/build_kb.py --raw-dir /path/to/raw_kb
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_OUT = DATA_DIR / "kb.sqlite"

DOSE_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:mg|mcg|iu|ml|gm|g|%|w/v|w/w)(?:\s*/\s*\d*(?:\.\d+)?\s*(?:ml|mg|g|gm))?)",
    re.IGNORECASE,
)
PRICE_NUM_RE = re.compile(r"(\d+(?:,\d+)*(?:\.\d+)?)")


def _norm(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip().lower())


def _clean_field(val: Any) -> str:
    s = str(val or "").strip()
    if s in {"0", "NA", "N/A", "null", "None", "-", "--"}:
        return ""
    return s


def _parse_price(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val) if val > 0 else None
    m = PRICE_NUM_RE.search(str(val))
    if not m:
        return None
    try:
        v = float(m.group(1).replace(",", ""))
        return v if v > 0 else None
    except ValueError:
        return None


def _parse_lat_lng(coords: str) -> Tuple[Optional[float], Optional[float]]:
    s = _clean_field(coords)
    if not s or "," not in s:
        return None, None
    parts = s.split(",")
    if len(parts) < 2:
        return None, None
    try:
        lat = float(parts[0].strip())
        lng = float(parts[1].strip())
        # India bounding box sanity check
        if 6.0 <= lat <= 38.0 and 68.0 <= lng <= 98.0:
            return round(lat, 6), round(lng, 6)
    except ValueError:
        pass
    return None, None


def _extract_salt_and_strength(generic_name: str) -> Tuple[str, str]:
    """Splits a PMBI generic name like 'Atorvastatin Tablets IP 20 mg' into (salt, strength)."""
    clean = re.sub(r"\s+", " ", (generic_name or "").strip())
    doses = DOSE_RE.findall(clean)
    strength = " + ".join(re.sub(r"\s+", "", d) for d in doses[:3]) if doses else ""
    # Strip common pharmacopoeia/formulation suffixes for cleaner salt matching
    salt = re.sub(
        r"\b(Tablets?|Capsules?|Injection|Syrup|Suspension|Solution|Cream|Ointment|Gel|Drops|Powder|"
        r"Sachet|Inhaler|Spray|Lotion|Oral|Film[- ]?Coated|Gastro[- ]?Resistant|Sustained[- ]?Release|"
        r"Extended[- ]?Release|Prolonged[- ]?Release|Dispersible|Chewable|IP|BP|USP)\b",
        " ",
        clean,
        flags=re.IGNORECASE,
    )
    salt = DOSE_RE.sub(" ", salt)
    salt = re.sub(r"\s+", " ", salt).strip(" ,-+()/")
    return (salt or clean), strength


def _infer_formulation(generic_name: str) -> str:
    low = (generic_name or "").lower()
    for word, label in [
        ("tablet", "Tablet"),
        ("capsule", "Capsule"),
        ("injection", "Injection"),
        ("syrup", "Syrup"),
        ("suspension", "Suspension"),
        ("cream", "Cream"),
        ("ointment", "Ointment"),
        ("gel", "Gel"),
        ("drop", "Drops"),
        ("inhaler", "Inhaler"),
        ("powder", "Powder"),
        ("sachet", "Sachet"),
    ]:
        if word in low:
            return label
    return "Medicine"


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;

        DROP TABLE IF EXISTS hospitals_fts;
        DROP TABLE IF EXISTS hospitals;
        DROP TABLE IF EXISTS medicines_fts;
        DROP TABLE IF EXISTS medicines;
        DROP TABLE IF EXISTS procedures_fts;
        DROP TABLE IF EXISTS procedures;
        DROP TABLE IF EXISTS pincode_lookup;
        DROP TABLE IF EXISTS kb_meta;

        CREATE TABLE kb_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE hospitals (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            state TEXT NOT NULL,
            state_norm TEXT NOT NULL,
            district TEXT NOT NULL,
            district_norm TEXT NOT NULL,
            pincode TEXT NOT NULL,
            address TEXT NOT NULL,
            phone TEXT NOT NULL,
            facility_type TEXT NOT NULL,
            lat REAL,
            lng REAL,
            empanelment_verified INTEGER NOT NULL DEFAULT 0,
            has_jan_aushadhi INTEGER NOT NULL DEFAULT 0,
            has_amrit_pharmacy INTEGER NOT NULL DEFAULT 0,
            specialties_text TEXT NOT NULL,
            accepted_schemes_text TEXT NOT NULL,
            city_aliases_text TEXT NOT NULL,
            source TEXT NOT NULL,
            raw_json TEXT NOT NULL
        );

        CREATE INDEX idx_hosp_state_dist
            ON hospitals (state_norm, district_norm, empanelment_verified DESC);
        CREATE INDEX idx_hosp_pincode
            ON hospitals (pincode, empanelment_verified DESC);
        CREATE INDEX idx_hosp_lat_lng
            ON hospitals (lat, lng);
        CREATE INDEX idx_hosp_verified
            ON hospitals (empanelment_verified, state_norm);

        CREATE VIRTUAL TABLE hospitals_fts USING fts5(
            name,
            district,
            state,
            pincode,
            address,
            specialties_text,
            city_aliases_text,
            content='hospitals',
            content_rowid='rowid',
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE TABLE medicines (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            drug_code TEXT NOT NULL,
            generic_salt TEXT NOT NULL,
            salt_norm TEXT NOT NULL,
            strength TEXT NOT NULL,
            unit_size TEXT NOT NULL,
            category TEXT NOT NULL,
            formulation TEXT NOT NULL,
            brand_aliases_text TEXT NOT NULL,
            jan_aushadhi_mrp_inr REAL,
            branded_mrp_approx_inr REAL,
            nppa_ceiling_inr REAL,
            amrit_eligible INTEGER NOT NULL DEFAULT 0,
            curated INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL,
            raw_json TEXT NOT NULL
        );

        CREATE INDEX idx_med_salt ON medicines (salt_norm, curated DESC);
        CREATE INDEX idx_med_curated ON medicines (curated DESC);

        CREATE VIRTUAL TABLE medicines_fts USING fts5(
            generic_salt,
            strength,
            brand_aliases_text,
            category,
            content='medicines',
            content_rowid='rowid',
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE TABLE procedures (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            canonical_name TEXT NOT NULL,
            category TEXT NOT NULL,
            specialty TEXT NOT NULL,
            pmjay_min_inr REAL,
            pmjay_max_inr REAL,
            aliases_text TEXT NOT NULL,
            raw_json TEXT NOT NULL
        );

        CREATE INDEX idx_proc_specialty ON procedures (specialty);

        CREATE VIRTUAL TABLE procedures_fts USING fts5(
            canonical_name,
            aliases_text,
            category,
            specialty,
            content='procedures',
            content_rowid='rowid',
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE TABLE pincode_lookup (
            pincode TEXT PRIMARY KEY,
            state TEXT NOT NULL,
            district TEXT NOT NULL,
            lat REAL,
            lng REAL,
            hospital_count INTEGER NOT NULL DEFAULT 0
        );
        """
    )


def ingest_curated_hospitals(conn: sqlite3.Connection) -> int:
    data = json.loads((DATA_DIR / "hospitals.json").read_text(encoding="utf-8"))
    count = 0
    for h in data.get("hospitals", []):
        hid = str(h.get("id") or f"curated_{count}")
        name = str(h.get("name") or "").strip()
        state = str(h.get("state") or "").strip()
        district = str(h.get("district") or "").strip()
        pincode = re.sub(r"\D+", "", str(h.get("pincode") or ""))[:6]
        address = str(h.get("address") or "").strip()
        phone = str(h.get("helpline") or h.get("phone") or "").strip()
        ftype = str(h.get("facility_type") or h.get("type") or "Government").strip()
        lat = h.get("lat")
        lng = h.get("lng")
        specs = h.get("specialties") or []
        schemes = h.get("accepted_schemes") or []
        aliases = h.get("city_aliases") or []
        enriched = dict(h)
        enriched["empanelment_verified"] = True
        conn.execute(
            """
            INSERT OR REPLACE INTO hospitals (
                id, name, state, state_norm, district, district_norm, pincode,
                address, phone, facility_type, lat, lng, empanelment_verified,
                has_jan_aushadhi, has_amrit_pharmacy, specialties_text,
                accepted_schemes_text, city_aliases_text, source, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                hid,
                name,
                state,
                _norm(state),
                district,
                _norm(district),
                pincode,
                address,
                phone,
                ftype,
                float(lat) if lat is not None else None,
                float(lng) if lng is not None else None,
                1 if h.get("has_jan_aushadhi") else 0,
                1 if h.get("has_amrit_pharmacy") else 0,
                " | ".join(str(x) for x in specs),
                " | ".join(str(x) for x in schemes),
                " | ".join(str(x) for x in aliases),
                "curated_verified_empanelled",
                json.dumps(enriched, ensure_ascii=False),
            ),
        )
        count += 1
    return count


def ingest_national_hospital_directory(conn: sqlite3.Connection, csv_path: Path) -> int:
    if not csv_path.exists():
        print(f"Skipping national hospital CSV (not found at {csv_path})")
        return 0

    # Track curated names (state_norm, name_norm) to avoid duplicating verified entries
    existing = {
        (row[0], _norm(row[1]))
        for row in conn.execute("SELECT state_norm, name FROM hospitals").fetchall()
    }

    batch: List[Tuple[Any, ...]] = []
    inserted = 0
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            name = _clean_field(row.get("Hospital_Name"))
            state = _clean_field(row.get("State"))
            if not name or not state:
                continue
            state_n = _norm(state)
            if (state_n, _norm(name)) in existing:
                continue

            district = _clean_field(row.get("District")) or _clean_field(row.get("Town")) or state
            pincode = re.sub(r"\D+", "", _clean_field(row.get("Pincode")))
            if not re.fullmatch(r"[1-9]\d{5}", pincode):
                pincode = ""

            addr = _clean_field(row.get("Address_Original_First_Line")) or _clean_field(row.get("Location"))
            phone = (
                _clean_field(row.get("Emergency_Num"))
                or _clean_field(row.get("Telephone"))
                or _clean_field(row.get("Mobile_Number"))
            )
            raw_cat = _clean_field(row.get("Hospital_Category"))
            if "public" in raw_cat.lower() or "govt" in raw_cat.lower() or "government" in raw_cat.lower():
                ftype = "Government"
            elif "private" in raw_cat.lower():
                ftype = "Private"
            else:
                low_name = name.lower()
                if any(k in low_name for k in ("govt", "government", "district hospital", "civil hospital", "phc", "chc", "aiims", "medical college")):
                    ftype = "Government"
                else:
                    ftype = "Hospital"

            lat, lng = _parse_lat_lng(row.get("Location_Coordinates") or "")
            raw_specs = _clean_field(row.get("Specialties"))
            specs_list = [s.strip() for s in re.split(r"[,;/|]+", raw_specs) if s.strip()][:12] if raw_specs else []
            town = _clean_field(row.get("Town"))
            aliases = [t for t in [town, _clean_field(row.get("Subdistrict"))] if t and _norm(t) != _norm(district)]

            hid = f"nhd_{row.get('Sr_No') or idx}"
            batch.append(
                (
                    hid,
                    name,
                    state,
                    state_n,
                    district,
                    _norm(district),
                    pincode,
                    addr,
                    phone,
                    ftype,
                    lat,
                    lng,
                    0,
                    0,
                    0,
                    " | ".join(specs_list),
                    "",
                    " | ".join(aliases),
                    "mohfw_national_directory",
                    "",
                )
            )
            inserted += 1
            if len(batch) >= 2000:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO hospitals (
                        id, name, state, state_norm, district, district_norm, pincode,
                        address, phone, facility_type, lat, lng, empanelment_verified,
                        has_jan_aushadhi, has_amrit_pharmacy, specialties_text,
                        accepted_schemes_text, city_aliases_text, source, raw_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
                batch.clear()

    if batch:
        conn.executemany(
            """
            INSERT OR IGNORE INTO hospitals (
                id, name, state, state_norm, district, district_norm, pincode,
                address, phone, facility_type, lat, lng, empanelment_verified,
                has_jan_aushadhi, has_amrit_pharmacy, specialties_text,
                accepted_schemes_text, city_aliases_text, source, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            batch,
        )
    return inserted


def ingest_curated_medicines(conn: sqlite3.Connection) -> int:
    data = json.loads((DATA_DIR / "medicines.json").read_text(encoding="utf-8"))
    count = 0
    for m in data.get("medicines", []):
        mid = str(m.get("id") or f"med_curated_{count}")
        salt = str(m.get("generic_salt") or "").strip()
        strength = str(m.get("strength") or "").strip()
        aliases = m.get("brand_aliases") or []
        conn.execute(
            """
            INSERT OR REPLACE INTO medicines (
                id, drug_code, generic_salt, salt_norm, strength, unit_size,
                category, formulation, brand_aliases_text, jan_aushadhi_mrp_inr,
                branded_mrp_approx_inr, nppa_ceiling_inr, amrit_eligible,
                curated, source, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                mid,
                str(m.get("pmbi_drug_code") or ""),
                salt,
                _norm(salt),
                strength,
                str(m.get("pack_size") or ""),
                str(m.get("category") or ""),
                str(m.get("formulation") or "Medicine"),
                " | ".join(str(a) for a in aliases),
                _parse_price(m.get("jan_aushadhi_mrp_inr")),
                _parse_price(m.get("branded_mrp_approx_inr")),
                _parse_price(m.get("nppa_ceiling_inr")),
                1 if m.get("amrit_eligible") else 0,
                "curated_raahat",
                json.dumps(m, ensure_ascii=False),
            ),
        )
        count += 1
    return count


def ingest_pmbi_medicines(conn: sqlite3.Connection, json_path: Path) -> int:
    if not json_path.exists():
        print(f"Skipping PMBI Jan Aushadhi JSON (not found at {json_path})")
        return 0
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    batch: List[Tuple[Any, ...]] = []
    inserted = 0
    for idx, r in enumerate(rows, start=1):
        full_name = str(r.get("GenericName") or "").strip()
        if not full_name:
            continue
        drug_code = str(r.get("DrugCode") or idx).strip()
        mrp = _parse_price(r.get("MRP"))
        compare_mrp = _parse_price(r.get("comparePrice"))
        unit_size = str(r.get("UnitSize") or "").strip()
        group_name = str(r.get("GroupName") or "General").strip()
        salt, strength = _extract_salt_and_strength(full_name)
        formulation = _infer_formulation(full_name)
        mid = f"pmbi_{drug_code}"
        record = {
            "id": mid,
            "pmbi_drug_code": drug_code,
            "generic_salt": salt,
            "full_generic_name": full_name,
            "strength": strength,
            "pack_size": unit_size,
            "category": group_name,
            "formulation": formulation,
            "brand_aliases": [],
            "jan_aushadhi_mrp_inr": mrp,
            "branded_mrp_approx_inr": compare_mrp,
            "nppa_ceiling_inr": None,
            "amrit_eligible": False,
            "source_id": "pmbi_janaushadhi_catalog",
            "verified_date": "2026-12-05",
        }
        batch.append(
            (
                mid,
                drug_code,
                salt,
                _norm(salt),
                strength,
                unit_size,
                group_name,
                formulation,
                full_name,
                mrp,
                compare_mrp,
                None,
                0,
                0,
                "pmbi_janaushadhi_catalog",
                json.dumps(record, ensure_ascii=False),
            )
        )
        inserted += 1
    if batch:
        conn.executemany(
            """
            INSERT OR IGNORE INTO medicines (
                id, drug_code, generic_salt, salt_norm, strength, unit_size,
                category, formulation, brand_aliases_text, jan_aushadhi_mrp_inr,
                branded_mrp_approx_inr, nppa_ceiling_inr, amrit_eligible,
                curated, source, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            batch,
        )
    return inserted


def ingest_curated_procedures(conn: sqlite3.Connection) -> int:
    data = json.loads((DATA_DIR / "procedures.json").read_text(encoding="utf-8"))
    count = 0
    for p in data.get("procedures", []):
        pid = str(p.get("id") or f"proc_{count}")
        cname = str(p.get("canonical_name") or p.get("name") or "").strip()
        rates = p.get("pmjay_tier_rates") or {}
        aliases = p.get("aliases") or []
        conn.execute(
            """
            INSERT OR REPLACE INTO procedures (
                id, canonical_name, category, specialty, pmjay_min_inr,
                pmjay_max_inr, aliases_text, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                cname,
                str(p.get("category") or ""),
                str(p.get("specialty") or ""),
                rates.get("min_inr", p.get("pmjay_min_inr")),
                rates.get("max_inr", p.get("pmjay_max_inr")),
                " | ".join(str(a) for a in aliases),
                json.dumps(p, ensure_ascii=False),
            ),
        )
        count += 1
    return count


_GEONAMES_STATE_NORMALIZATION = {
    "jammu & kashmir": "Jammu and Kashmir",
    "andaman & nicobar islands": "Andaman and Nicobar Islands",
    "dadra & nagar haveli": "Dadra and Nagar Haveli",
    "daman & diu": "Daman and Diu",
    "nct of delhi": "Delhi",
    "national capital territory of delhi": "Delhi",
    "orissa": "Odisha",
    "pondicherry": "Puducherry",
    "uttaranchal": "Uttarakhand",
}


def build_pincode_lookup(conn: sqlite3.Connection, geonames_path: Optional[Path] = None) -> Tuple[int, int]:
    """Builds exact All-India 6-digit PIN code -> (state, district, lat, lng) table (~19,300 PINs)
    from GeoNames IN.txt + hospital-derived PINs, then backfills missing hospital GPS coords."""
    # 1. Load ~19,238 GeoNames India geocoded PIN codes (averages lat/lng across post offices per PIN)
    if geonames_path and geonames_path.exists():
        pin_agg: Dict[str, Dict[str, Any]] = {}
        with geonames_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 11:
                    continue
                pin = re.sub(r"\D+", "", parts[1])
                if not re.fullmatch(r"[1-9]\d{5}", pin):
                    continue
                raw_state = parts[3].strip()
                if not raw_state:
                    continue
                state = _GEONAMES_STATE_NORMALIZATION.get(raw_state.lower(), raw_state)
                district = parts[5].strip() or parts[2].strip() or state
                try:
                    lat = float(parts[9].strip())
                    lng = float(parts[10].strip())
                    if not (6.0 <= lat <= 38.0 and 68.0 <= lng <= 98.0):
                        lat, lng = None, None
                except ValueError:
                    lat, lng = None, None
                entry = pin_agg.get(pin)
                if entry is None:
                    pin_agg[pin] = {
                        "state": state,
                        "district": district,
                        "lat_sum": lat if lat is not None else 0.0,
                        "lng_sum": lng if lng is not None else 0.0,
                        "coord_n": 1 if lat is not None else 0,
                    }
                elif lat is not None:
                    entry["lat_sum"] += lat
                    entry["lng_sum"] += lng
                    entry["coord_n"] += 1

        batch = [
            (
                pin,
                info["state"],
                info["district"],
                round(info["lat_sum"] / info["coord_n"], 6) if info["coord_n"] else None,
                round(info["lng_sum"] / info["coord_n"], 6) if info["coord_n"] else None,
                0,
            )
            for pin, info in pin_agg.items()
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO pincode_lookup (pincode, state, district, lat, lng, hospital_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            batch,
        )

    # 2. Merge any hospital-derived PINs not present in GeoNames
    conn.execute(
        """
        INSERT OR IGNORE INTO pincode_lookup (pincode, state, district, lat, lng, hospital_count)
        SELECT
            pincode,
            MAX(state) AS state,
            MAX(district) AS district,
            AVG(CASE WHEN lat IS NOT NULL THEN lat END) AS lat,
            AVG(CASE WHEN lng IS NOT NULL THEN lng END) AS lng,
            COUNT(*) AS hospital_count
        FROM hospitals
        WHERE length(pincode) = 6
        GROUP BY pincode
        """
    )

    # 3. Update hospital_count per PIN
    conn.execute(
        """
        UPDATE pincode_lookup
        SET hospital_count = COALESCE(
            (SELECT COUNT(*) FROM hospitals h WHERE h.pincode = pincode_lookup.pincode),
            0
        )
        """
    )

    # 4. Sanitize corrupted MoHFW CSV coordinates:
    #    (a) If a MoHFW hospital's CSV (lat, lng) is > ~100 km (~1.0 deg) away from its own PIN's
    #        GeoNames (lat, lng), replace it with the clean PIN coordinate.
    #    (b) If a MoHFW hospital's CSV (lat, lng) falls outside its own state's geographic bounding
    #        box (from pincode_lookup +/- 0.6 deg), null it out so it can never pollute another state.
    cur_fix_pin = conn.execute(
        """
        UPDATE hospitals
        SET
            lat = (SELECT p.lat FROM pincode_lookup p WHERE p.pincode = hospitals.pincode AND p.lat IS NOT NULL),
            lng = (SELECT p.lng FROM pincode_lookup p WHERE p.pincode = hospitals.pincode AND p.lng IS NOT NULL)
        WHERE empanelment_verified = 0
          AND lat IS NOT NULL AND lng IS NOT NULL
          AND length(pincode) = 6
          AND EXISTS (
              SELECT 1 FROM pincode_lookup p
              WHERE p.pincode = hospitals.pincode
                AND p.lat IS NOT NULL AND p.lng IS NOT NULL
                AND (abs(hospitals.lat - p.lat) > 0.9 OR abs(hospitals.lng - p.lng) > 0.9)
          )
        """
    )
    sanitized_pin = int(cur_fix_pin.rowcount or 0)

    cur_fix_state = conn.execute(
        """
        UPDATE hospitals
        SET lat = NULL, lng = NULL
        WHERE empanelment_verified = 0
          AND lat IS NOT NULL AND lng IS NOT NULL
          AND EXISTS (
              SELECT 1
              FROM (
                  SELECT lower(state) AS st_l,
                         MIN(lat) - 0.6 AS min_lat, MAX(lat) + 0.6 AS max_lat,
                         MIN(lng) - 0.6 AS min_lng, MAX(lng) + 0.6 AS max_lng
                  FROM pincode_lookup
                  WHERE lat IS NOT NULL AND lng IS NOT NULL
                  GROUP BY lower(state)
              ) b
              WHERE b.st_l = hospitals.state_norm
                AND (hospitals.lat < b.min_lat OR hospitals.lat > b.max_lat
                     OR hospitals.lng < b.min_lng OR hospitals.lng > b.max_lng)
          )
        """
    )
    sanitized_state = int(cur_fix_state.rowcount or 0)

    # 5. Backfill missing hospital (lat, lng) from geocoded pincode_lookup
    cur = conn.execute(
        """
        UPDATE hospitals
        SET
            lat = (SELECT p.lat FROM pincode_lookup p WHERE p.pincode = hospitals.pincode AND p.lat IS NOT NULL),
            lng = (SELECT p.lng FROM pincode_lookup p WHERE p.pincode = hospitals.pincode AND p.lng IS NOT NULL)
        WHERE (lat IS NULL OR lng IS NULL)
          AND length(pincode) = 6
          AND EXISTS (SELECT 1 FROM pincode_lookup p WHERE p.pincode = hospitals.pincode AND p.lat IS NOT NULL)
        """
    )
    backfilled = int(cur.rowcount or 0)
    total_pins = int(conn.execute("SELECT COUNT(*) FROM pincode_lookup").fetchone()[0])
    print(f"  Sanitized corrupted MoHFW GPS: {sanitized_pin} replaced via PIN + {sanitized_state} out-of-state nulled")
    return total_pins, backfilled


def rebuild_fts_and_optimize(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        INSERT INTO hospitals_fts(hospitals_fts) VALUES('rebuild');
        INSERT INTO medicines_fts(medicines_fts) VALUES('rebuild');
        INSERT INTO procedures_fts(procedures_fts) VALUES('rebuild');
        INSERT INTO hospitals_fts(hospitals_fts) VALUES('optimize');
        INSERT INTO medicines_fts(medicines_fts) VALUES('optimize');
        INSERT INTO procedures_fts(procedures_fts) VALUES('optimize');
        ANALYZE;
        VACUUM;
        """
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/Users/vaibhavpopat/.gemini/antigravity/brain/a1725105-3965-48a5-96aa-af83fd0d7676/scratch/raw_kb"),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.out.exists():
        args.out.unlink()

    conn = sqlite3.connect(str(args.out))
    try:
        create_schema(conn)
        n_hosp_cur = ingest_curated_hospitals(conn)
        n_hosp_nhd = ingest_national_hospital_directory(conn, args.raw_dir / "hospital_directory.csv")
        n_med_cur = ingest_curated_medicines(conn)
        n_med_pmbi = ingest_pmbi_medicines(conn, args.raw_dir / "jan_aushadhi_products.json")
        n_proc = ingest_curated_procedures(conn)
        n_pins, n_backfilled = build_pincode_lookup(conn, args.raw_dir / "geonames_IN.txt")
        n_hosp_gps = int(conn.execute("SELECT COUNT(*) FROM hospitals WHERE lat IS NOT NULL AND lng IS NOT NULL").fetchone()[0])
        conn.executemany(
            "INSERT OR REPLACE INTO kb_meta (key, value) VALUES (?, ?)",
            [
                ("built_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                ("hospitals_curated_verified", str(n_hosp_cur)),
                ("hospitals_mohfw_directory", str(n_hosp_nhd)),
                ("hospitals_with_gps", str(n_hosp_gps)),
                ("hospitals_gps_backfilled", str(n_backfilled)),
                ("medicines_curated", str(n_med_cur)),
                ("medicines_pmbi", str(n_med_pmbi)),
                ("procedures_curated", str(n_proc)),
                ("pincodes_indexed", str(n_pins)),
            ],
        )
        conn.commit()
        rebuild_fts_and_optimize(conn)
    finally:
        conn.close()

    size_mb = args.out.stat().st_size / (1024 * 1024)
    elapsed = time.perf_counter() - t0
    print(f"Built {args.out} in {elapsed:.2f}s ({size_mb:.2f} MB)")
    print(f"  Hospitals : {n_hosp_cur} curated verified + {n_hosp_nhd} MoHFW all-India = {n_hosp_cur + n_hosp_nhd} ({n_hosp_gps} with GPS, +{n_backfilled} backfilled)")
    print(f"  Medicines : {n_med_cur} curated + {n_med_pmbi} PMBI Jan Aushadhi = {n_med_cur + n_med_pmbi}")
    print(f"  Procedures: {n_proc}")
    print(f"  PIN codes : {n_pins} geocoded PINs indexed across India")


if __name__ == "__main__":
    main()
