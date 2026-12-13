"""Index official Special-Network Hospitals into data/kb.sqlite (FTS5 + B-Tree).

Covers the 4 major non-PMJAY hospital networks in India so Raahat returns actual local
hospitals directly in chat instead of sending users away to external portals:
  1. `railways`       — Indian Railways Zonal Central & Divisional Hospitals (RELHS / UMID)
  2. `esic`           — ESIC Medical College, Model & State ESI Hospitals (e-Pehchan)
  3. `cghs_echs`      — Command / Military Hospitals (ECHS) & Major CGHS Central Referral Hospitals
  4. `swasthya_sathi` — West Bengal Swasthya Sathi Government Medical Colleges & District Hubs
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import quote_plus

BASE_DIR = Path(__file__).resolve().parent.parent
KB_SQLITE_PATH = BASE_DIR / "data" / "kb.sqlite"

# Tuple format: (network, name, state, district, facility_type, helpline, note)
SPECIAL_HOSPITALS: List[Tuple[str, str, str, str, str, str, str]] = [
    # =========================================================================
    # 1. INDIAN RAILWAYS / RELHS (Zonal Central & Divisional Railway Hospitals)
    # =========================================================================
    ("railways", "Northern Railway Central Hospital, Basant Lane", "Delhi", "New Delhi", "Railway Central Hospital", "139", "Northern Railway HQ Central Hospital; cashless on UMID/RELHS card."),
    ("railways", "Dr. Babasaheb Ambedkar Memorial Central Railway Hospital, Byculla", "Maharashtra", "Mumbai", "Railway Central Hospital", "139", "Central Railway HQ Central Hospital; cashless on UMID/RELHS card."),
    ("railways", "Jagjivan Ram Western Railway Central Hospital, Mumbai Central", "Maharashtra", "Mumbai", "Railway Central Hospital", "139", "Western Railway HQ Central Hospital; cashless on UMID/RELHS card."),
    ("railways", "Divisional Railway Hospital, Pune", "Maharashtra", "Pune", "Railway Divisional Hospital", "139", "Central Railway Pune Division Hospital; issues private referral memos on UMID."),
    ("railways", "Divisional Railway Hospital, Nagpur (Ajni)", "Maharashtra", "Nagpur", "Railway Divisional Hospital", "139", "Central Railway Nagpur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Bhusaval", "Maharashtra", "Jalgaon", "Railway Divisional Hospital", "139", "Central Railway Bhusaval Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Solapur", "Maharashtra", "Solapur", "Railway Divisional Hospital", "139", "Central Railway Solapur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Nanded", "Maharashtra", "Nanded", "Railway Divisional Hospital", "139", "South Central Railway Nanded Division Hospital; cashless on UMID/RELHS."),
    ("railways", "B. R. Singh Eastern Railway Central Hospital, Sealdah", "West Bengal", "Kolkata", "Railway Central Hospital", "139", "Eastern Railway HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "South Eastern Railway Central Hospital, Garden Reach", "West Bengal", "Kolkata", "Railway Central Hospital", "139", "South Eastern Railway HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Howrah", "West Bengal", "Howrah", "Railway Divisional Hospital", "139", "Eastern Railway Howrah Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Kharagpur", "West Bengal", "Paschim Medinipur", "Railway Divisional Hospital", "139", "South Eastern Railway Kharagpur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Asansol", "West Bengal", "Paschim Bardhaman", "Railway Divisional Hospital", "139", "Eastern Railway Asansol Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Malda", "West Bengal", "Malda", "Railway Divisional Hospital", "139", "Eastern Railway Malda Division Hospital; cashless on UMID/RELHS."),
    ("railways", "East Central Railway Central Hospital, Karbigahiya", "Bihar", "Patna", "Railway Central Hospital", "139", "East Central Railway HQ Central Hospital (Patna/Hajipur); cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Danapur", "Bihar", "Patna", "Railway Divisional Hospital", "139", "East Central Railway Danapur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Samastipur", "Bihar", "Samastipur", "Railway Divisional Hospital", "139", "East Central Railway Samastipur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Sonpur", "Bihar", "Saran", "Railway Divisional Hospital", "139", "East Central Railway Sonpur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Katihar", "Bihar", "Katihar", "Railway Divisional Hospital", "139", "Northeast Frontier Railway Katihar Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Dhanbad", "Jharkhand", "Dhanbad", "Railway Divisional Hospital", "139", "East Central Railway Dhanbad Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Ranchi (Hatia)", "Jharkhand", "Ranchi", "Railway Divisional Hospital", "139", "South Eastern Railway Ranchi Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Chakradharpur", "Jharkhand", "West Singhbhum", "Railway Divisional Hospital", "139", "South Eastern Railway Chakradharpur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "East Coast Railway Central Hospital, Mancheswar", "Odisha", "Bhubaneswar", "Railway Central Hospital", "139", "East Coast Railway HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Khurda Road (Jatni)", "Odisha", "Khordha", "Railway Divisional Hospital", "139", "East Coast Railway Khurda Road Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Sambalpur", "Odisha", "Sambalpur", "Railway Divisional Hospital", "139", "East Coast Railway Sambalpur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "North Central Railway Central Hospital, Prayagraj", "Uttar Pradesh", "Prayagraj", "Railway Central Hospital", "139", "North Central Railway HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "Lalit Narayan Mishra North Eastern Railway Central Hospital, Gorakhpur", "Uttar Pradesh", "Gorakhpur", "Railway Central Hospital", "139", "North Eastern Railway HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Lucknow (Alambagh / Badshahnagar)", "Uttar Pradesh", "Lucknow", "Railway Divisional Hospital", "139", "NR/NER Lucknow Divisional Railway Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Varanasi (Manduadih / DLW)", "Uttar Pradesh", "Varanasi", "Railway Divisional Hospital", "139", "NER Varanasi Division & BLW Railway Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Agra", "Uttar Pradesh", "Agra", "Railway Divisional Hospital", "139", "North Central Railway Agra Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Jhansi", "Uttar Pradesh", "Jhansi", "Railway Divisional Hospital", "139", "North Central Railway Jhansi Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Moradabad", "Uttar Pradesh", "Moradabad", "Railway Divisional Hospital", "139", "Northern Railway Moradabad Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Izatnagar (Bareilly)", "Uttar Pradesh", "Bareilly", "Railway Divisional Hospital", "139", "North Eastern Railway Izatnagar Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Northeast Frontier Railway Central Hospital, Maligaon", "Assam", "Guwahati", "Railway Central Hospital", "139", "NFR HQ Central Hospital (Kamrup Metro); cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Lumding", "Assam", "Hojai", "Railway Divisional Hospital", "139", "NFR Lumding Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Tinsukia", "Assam", "Tinsukia", "Railway Divisional Hospital", "139", "NFR Tinsukia Division Hospital; cashless on UMID/RELHS."),
    ("railways", "North Western Railway Central Hospital, Jaipur", "Rajasthan", "Jaipur", "Railway Central Hospital", "139", "North Western Railway HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Jodhpur", "Rajasthan", "Jodhpur", "Railway Divisional Hospital", "139", "NWR Jodhpur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Ajmer", "Rajasthan", "Ajmer", "Railway Divisional Hospital", "139", "NWR Ajmer Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Bikaner", "Rajasthan", "Bikaner", "Railway Divisional Hospital", "139", "NWR Bikaner Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Kota", "Rajasthan", "Kota", "Railway Divisional Hospital", "139", "West Central Railway Kota Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Southern Railway Headquarters Hospital, Perambur", "Tamil Nadu", "Chennai", "Railway Central Hospital", "139", "Southern Railway HQ Super-Speciality Cardiac & Tertiary Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Madurai", "Tamil Nadu", "Madurai", "Railway Divisional Hospital", "139", "Southern Railway Madurai Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Golden Rock (Tiruchirappalli)", "Tamil Nadu", "Tiruchirappalli", "Railway Divisional Hospital", "139", "Southern Railway Trichy Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Salem", "Tamil Nadu", "Salem", "Railway Divisional Hospital", "139", "Southern Railway Salem Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Pettah (Thiruvananthapuram)", "Kerala", "Thiruvananthapuram", "Railway Divisional Hospital", "139", "Southern Railway Thiruvananthapuram Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Palakkad", "Kerala", "Palakkad", "Railway Divisional Hospital", "139", "Southern Railway Palakkad Division Hospital; cashless on UMID/RELHS."),
    ("railways", "South Central Railway Central Hospital, Lallaguda", "Telangana", "Hyderabad", "Railway Central Hospital", "139", "South Central Railway HQ Central Hospital (Secunderabad); cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Vijayawada", "Andhra Pradesh", "Vijayawada", "Railway Divisional Hospital", "139", "South Central Railway Vijayawada Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Visakhapatnam (Waltair)", "Andhra Pradesh", "Visakhapatnam", "Railway Divisional Hospital", "139", "East Coast Railway Waltair Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Guntur", "Andhra Pradesh", "Guntur", "Railway Divisional Hospital", "139", "South Central Railway Guntur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "South Western Railway Central Hospital, Hubballi", "Karnataka", "Hubli-Dharwad", "Railway Central Hospital", "139", "South Western Railway HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Bengaluru (M.G. Railway Colony)", "Karnataka", "Bengaluru", "Railway Divisional Hospital", "139", "South Western Railway Bengaluru Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Mysuru", "Karnataka", "Mysuru", "Railway Divisional Hospital", "139", "South Western Railway Mysuru Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Ahmedabad (Sabarmati)", "Gujarat", "Ahmedabad", "Railway Divisional Hospital", "139", "Western Railway Ahmedabad Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Vadodara (Pratapnagar)", "Gujarat", "Vadodara", "Railway Divisional Hospital", "139", "Western Railway Vadodara Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Rajkot", "Gujarat", "Rajkot", "Railway Divisional Hospital", "139", "Western Railway Rajkot Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Bhavnagar", "Gujarat", "Bhavnagar", "Railway Divisional Hospital", "139", "Western Railway Bhavnagar Division Hospital; cashless on UMID/RELHS."),
    ("railways", "West Central Railway Central Hospital, Jabalpur", "Madhya Pradesh", "Jabalpur", "Railway Central Hospital", "139", "West Central Railway HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Bhopal (Nishatpura)", "Madhya Pradesh", "Bhopal", "Railway Divisional Hospital", "139", "West Central Railway Bhopal Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Ratlam", "Madhya Pradesh", "Ratlam", "Railway Divisional Hospital", "139", "Western Railway Ratlam Division Hospital; cashless on UMID/RELHS."),
    ("railways", "South East Central Railway Central Hospital, Bilaspur", "Chhattisgarh", "Bilaspur", "Railway Central Hospital", "139", "SECR HQ Central Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Raipur", "Chhattisgarh", "Raipur", "Railway Divisional Hospital", "139", "SECR Raipur Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Ambala Cantt", "Haryana", "Ambala", "Railway Divisional Hospital", "139", "Northern Railway Ambala Division Hospital; cashless on UMID/RELHS."),
    ("railways", "Divisional Railway Hospital, Firozpur", "Punjab", "Firozpur", "Railway Divisional Hospital", "139", "Northern Railway Firozpur Division Hospital; cashless on UMID/RELHS."),
    # =========================================================================
    # 2. ESIC HOSPITALS (Model Hospitals, Medical College & State ESI Hospitals)
    # =========================================================================
    ("esic", "ESIC Model Hospital & PGIMSR, Basaidarapur", "Delhi", "New Delhi", "ESIC Hospital", "1800-11-2526", "Flagship ESIC PGIMSR Hospital Delhi; cashless on ESIC e-Pehchan card."),
    ("esic", "ESIC Hospital, Rohini (Sector 15)", "Delhi", "New Delhi", "ESIC Hospital", "1800-11-2526", "ESIC Multi-Speciality Hospital North Delhi; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Okhla", "Delhi", "New Delhi", "ESIC Hospital", "1800-11-2526", "ESIC Hospital South Delhi; cashless on e-Pehchan."),
    ("esic", "ESIC Medical College & Hospital, Faridabad (NH-3)", "Haryana", "Faridabad", "ESIC Medical College", "1800-11-2526", "ESIC Medical College & Super-Speciality Hospital; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Gurugram (Sector 9A)", "Haryana", "Gurugram", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Gurugram; cashless + tie-up referrals on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Noida (Sector 24)", "Uttar Pradesh", "Gautam Buddha Nagar", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Noida; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Sarojini Nagar, Lucknow", "Uttar Pradesh", "Lucknow", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Lucknow; cashless + tie-up referrals on e-Pehchan."),
    ("esic", "ESIC Hospital, Pandu Nagar, Kanpur", "Uttar Pradesh", "Kanpur", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Kanpur; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Pandeypur, Varanasi", "Uttar Pradesh", "Varanasi", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Varanasi; cashless on e-Pehchan."),
    ("esic", "ESIC Medical College & Hospital, Bihta", "Bihar", "Patna", "ESIC Medical College", "1800-11-2526", "ESIC Medical College Hospital Patna/Bihta; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Phulwari Sharif, Patna", "Bihar", "Patna", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Patna; cashless on e-Pehchan."),
    ("esic", "ESIC Medical College & Hospital, Joka", "West Bengal", "Kolkata", "ESIC Medical College", "1800-11-2526", "ESIC Medical College & PGIMSR Kolkata; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Manicktala", "West Bengal", "Kolkata", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Kolkata; cashless on e-Pehchan."),
    ("esic", "ESIC Medical College & PGIMSR, Rajajinagar", "Karnataka", "Bengaluru", "ESIC Medical College", "1800-11-2526", "ESIC Medical College & Model Hospital Bengaluru; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Peenya", "Karnataka", "Bengaluru", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Peenya Industrial Area, Bengaluru; cashless on e-Pehchan."),
    ("esic", "ESIC Medical College & Hospital, Kalaburagi (Gulbarga)", "Karnataka", "Kalaburagi", "ESIC Medical College", "1800-11-2526", "ESIC Medical College Hospital Kalaburagi; cashless on e-Pehchan."),
    ("esic", "ESIS Hospital, Hubballi", "Karnataka", "Hubli-Dharwad", "ESIC Hospital", "1800-11-2526", "ESI Hospital Hubballi; cashless + tie-up referrals on e-Pehchan."),
    ("esic", "ESIC Medical College & PGIMSR, K.K. Nagar", "Tamil Nadu", "Chennai", "ESIC Medical College", "1800-11-2526", "ESIC Medical College Hospital Chennai; cashless on e-Pehchan."),
    ("esic", "ESIC Medical College & Hospital, Coimbatore (Singanallur)", "Tamil Nadu", "Coimbatore", "ESIC Medical College", "1800-11-2526", "ESIC Medical College Hospital Coimbatore; cashless on e-Pehchan."),
    ("esic", "ESIC Medical College & Super-Speciality Hospital, Sanathnagar", "Telangana", "Hyderabad", "ESIC Medical College", "1800-11-2526", "ESIC Medical College & Super-Speciality Hospital Hyderabad; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Visakhapatnam (Malkapuram)", "Andhra Pradesh", "Visakhapatnam", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Visakhapatnam; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Vijayawada (Gunadala)", "Andhra Pradesh", "Vijayawada", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Vijayawada; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Andheri East", "Maharashtra", "Mumbai", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Mumbai; cashless + tie-up referrals on e-Pehchan."),
    ("esic", "MGM ESIS Hospital, Parel", "Maharashtra", "Mumbai", "ESIC Hospital", "1800-11-2526", "Mahatma Gandhi Memorial ESIS Hospital Mumbai; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Bibvewadi / Aundh / Chinchwad", "Maharashtra", "Pune", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Pune & Pimpri-Chinchwad; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Somwari Peth, Nagpur", "Maharashtra", "Nagpur", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Nagpur; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Bapunagar", "Gujarat", "Ahmedabad", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Ahmedabad; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Naroda", "Gujarat", "Ahmedabad", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Naroda Ahmedabad; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Gotri Road, Vadodara", "Gujarat", "Vadodara", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Vadodara; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Udhna, Surat", "Gujarat", "Surat", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Surat; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Sodala, Jaipur", "Rajasthan", "Jaipur", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Jaipur; cashless on e-Pehchan."),
    ("esic", "ESIC Medical College & Hospital, Alwar", "Rajasthan", "Alwar", "ESIC Medical College", "1800-11-2526", "ESIC Medical College Hospital Alwar; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Nanda Nagar, Indore", "Madhya Pradesh", "Indore", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Indore; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Sonagiri, Bhopal", "Madhya Pradesh", "Bhopal", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Bhopal; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Rourkela", "Odisha", "Sundargarh", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Rourkela; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Bhubaneswar", "Odisha", "Bhubaneswar", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Bhubaneswar; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Beltola, Guwahati", "Assam", "Guwahati", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Guwahati; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Bharat Nagar, Ludhiana", "Punjab", "Ludhiana", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Ludhiana; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Chandigarh (Ram Darbar)", "Chandigarh", "Chandigarh", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Chandigarh; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Baddi", "Himachal Pradesh", "Solan", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Baddi Industrial Area; cashless on e-Pehchan."),
    ("esic", "ESIC Model & Super-Speciality Hospital, Asramam (Kollam)", "Kerala", "Kollam", "ESIC Hospital", "1800-11-2526", "ESIC Model & Super-Speciality Hospital Kerala; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Udyogamandal (Kochi)", "Kerala", "Ernakulam", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Kochi; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Namkum, Ranchi", "Jharkhand", "Ranchi", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Ranchi; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Raipur", "Chhattisgarh", "Raipur", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Raipur; cashless on e-Pehchan."),
    ("esic", "ESIC Model Hospital, Bari Brahmana, Jammu", "Jammu and Kashmir", "Jammu", "ESIC Hospital", "1800-11-2526", "ESIC Model Hospital Jammu; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Margao", "Goa", "South Goa", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Margao Goa; cashless on e-Pehchan."),
    ("esic", "ESIC Hospital, Gorimedu, Puducherry", "Puducherry", "Puducherry", "ESIC Hospital", "1800-11-2526", "ESIC Hospital Puducherry; cashless on e-Pehchan."),
    # =========================================================================
    # 3. CGHS & ECHS (Military / Command Hospitals & Central Referral Institutes)
    # =========================================================================
    ("cghs_echs", "Army Hospital (Research & Referral), Delhi Cantt", "Delhi", "New Delhi", "Military / ECHS Hospital", "1800-11-4115", "Apex Armed Forces & ECHS Tertiary Referral Hospital."),
    ("cghs_echs", "Base Hospital, Delhi Cantt", "Delhi", "New Delhi", "Military / ECHS Hospital", "1800-11-4115", "Major ECHS Military Hospital Delhi Cantt."),
    ("cghs_echs", "Dr. Ram Manohar Lohia (RML) Hospital & Safdarjung Hospital", "Delhi", "New Delhi", "CGHS Central Govt Hospital", "1800-208-8900", "Apex Central Govt CGHS Hospitals (direct cashless for CGHS beneficiaries)."),
    ("cghs_echs", "Command Hospital (Southern Command), Wanowrie, Pune", "Maharashtra", "Pune", "Military / ECHS Hospital", "1800-11-4115", "Southern Command Tertiary Military & ECHS Hospital, Pune."),
    ("cghs_echs", "INHS Asvini (Naval Hospital), Colaba, Mumbai", "Maharashtra", "Mumbai", "Military / ECHS Hospital", "1800-11-4115", "Premier Naval & ECHS Tertiary Hospital, Mumbai."),
    ("cghs_echs", "Command Hospital Air Force, Bengaluru (Old Airport Road)", "Karnataka", "Bengaluru", "Military / ECHS Hospital", "1800-11-4115", "Command Hospital Air Force Bengaluru; ECHS & Defence tertiary care."),
    ("cghs_echs", "Command Hospital (Eastern Command), Alipore, Kolkata", "West Bengal", "Kolkata", "Military / ECHS Hospital", "1800-11-4115", "Eastern Command Tertiary Military & ECHS Hospital, Kolkata."),
    ("cghs_echs", "Command Hospital (Central Command), Lucknow Cantt", "Uttar Pradesh", "Lucknow", "Military / ECHS Hospital", "1800-11-4115", "Central Command Tertiary Military & ECHS Hospital, Lucknow."),
    ("cghs_echs", "Command Hospital (Western Command), Chandimandir", "Chandigarh", "Chandigarh", "Military / ECHS Hospital", "1800-11-4115", "Western Command Military & ECHS Hospital serving Chandigarh/Panchkula/Mohali."),
    ("cghs_echs", "PGIMER, Chandigarh", "Chandigarh", "Chandigarh", "CGHS Central Govt Hospital", "1800-208-8900", "Apex Central Govt Institute accepting CGHS/ECHS referrals."),
    ("cghs_echs", "Command Hospital (Northern Command), Udhampur", "Jammu and Kashmir", "Udhampur", "Military / ECHS Hospital", "1800-11-4115", "Northern Command Tertiary Military & ECHS Hospital, J&K."),
    ("cghs_echs", "Military Hospital, St. Thomas Mount, Chennai", "Tamil Nadu", "Chennai", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Chennai."),
    ("cghs_echs", "Military Hospital, Trimulgherry, Secunderabad", "Telangana", "Hyderabad", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Secunderabad/Hyderabad."),
    ("cghs_echs", "INHS Kalyani (Naval Hospital), Visakhapatnam", "Andhra Pradesh", "Visakhapatnam", "Military / ECHS Hospital", "1800-11-4115", "Eastern Naval Command & ECHS Tertiary Hospital, Visakhapatnam."),
    ("cghs_echs", "Military Hospital, Shahibaug, Ahmedabad", "Gujarat", "Ahmedabad", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Ahmedabad Cantt."),
    ("cghs_echs", "Military Hospital, Jaipur", "Rajasthan", "Jaipur", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Jaipur."),
    ("cghs_echs", "Military Hospital, Bhopal (Bairagarh)", "Madhya Pradesh", "Bhopal", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Bhopal; AIIMS Bhopal also accepts CGHS."),
    ("cghs_echs", "Military Hospital, Jabalpur", "Madhya Pradesh", "Jabalpur", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Jabalpur."),
    ("cghs_echs", "Military Hospital, Dehradun (Garhi Cantt)", "Uttarakhand", "Dehradun", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Dehradun; AIIMS Rishikesh also accepts CGHS."),
    ("cghs_echs", "151 Base Hospital, Basistha, Guwahati", "Assam", "Guwahati", "Military / ECHS Hospital", "1800-11-4115", "Major Armed Forces & ECHS Hospital Guwahati."),
    ("cghs_echs", "Military Hospital, Shillong", "Meghalaya", "East Khasi Hills", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Shillong."),
    ("cghs_echs", "Military Hospital, Pangode, Thiruvananthapuram", "Kerala", "Thiruvananthapuram", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Thiruvananthapuram."),
    ("cghs_echs", "INHS Sanjivani (Naval Hospital), Kochi", "Kerala", "Ernakulam", "Military / ECHS Hospital", "1800-11-4115", "Southern Naval Command & ECHS Hospital, Kochi."),
    ("cghs_echs", "AIIMS Patna (CGHS / ECHS Referral Institute)", "Bihar", "Patna", "CGHS Central Govt Hospital", "1800-208-8900", "AIIMS Patna accepts CGHS & ECHS cashless/referral beneficiaries."),
    ("cghs_echs", "AIIMS Bhubaneswar (CGHS / ECHS Referral Institute)", "Odisha", "Bhubaneswar", "CGHS Central Govt Hospital", "1800-208-8900", "AIIMS Bhubaneswar accepts CGHS & ECHS beneficiaries."),
    ("cghs_echs", "AIIMS Raipur (CGHS / ECHS Referral Institute)", "Chhattisgarh", "Raipur", "CGHS Central Govt Hospital", "1800-208-8900", "AIIMS Raipur accepts CGHS & ECHS beneficiaries."),
    ("cghs_echs", "Military Hospital, Namkum, Ranchi", "Jharkhand", "Ranchi", "Military / ECHS Hospital", "1800-11-4115", "Military & ECHS Hospital Ranchi."),
    ("cghs_echs", "JIPMER, Puducherry (CGHS / ECHS Referral Institute)", "Puducherry", "Puducherry", "CGHS Central Govt Hospital", "1800-208-8900", "Central Govt Institute accepting CGHS & ECHS beneficiaries."),
    ("cghs_echs", "INHS Dhanvantari, Port Blair", "Andaman and Nicobar Islands", "South Andaman", "Military / ECHS Hospital", "1800-11-4115", "Armed Forces & ECHS Hospital Port Blair."),
    # =========================================================================
    # 4. WEST BENGAL SWASTHYA SATHI (State Govt Medical Colleges & Major Hubs)
    # =========================================================================
    ("swasthya_sathi", "IPGMER & SSKM Hospital, Kolkata", "West Bengal", "Kolkata", "Government", "1800-345-5384", "Apex WB Govt Super-Speciality Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "Calcutta Medical College & Hospital", "West Bengal", "Kolkata", "Government", "1800-345-5384", "Premier WB Govt Medical College Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "Nil Ratan Sircar (NRS) Medical College & Hospital", "West Bengal", "Kolkata", "Government", "1800-345-5384", "Major WB Govt Tertiary Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "R. G. Kar Medical College & Hospital", "West Bengal", "Kolkata", "Government", "1800-345-5384", "Major WB Govt Medical College Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "Chittaranjan National Cancer Institute (CNCI), Kolkata", "West Bengal", "Kolkata", "Regional Cancer Centre", "1800-345-5384", "Apex Cancer Institute in WB accepting Swasthya Sathi & RAN."),
    ("swasthya_sathi", "Howrah District Hospital", "West Bengal", "Howrah", "Government", "1800-345-5384", "WB Govt District Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "North Bengal Medical College & Hospital, Siliguri", "West Bengal", "Darjeeling", "Government", "1800-345-5384", "Apex North Bengal Tertiary Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "Burdwan Medical College & Hospital", "West Bengal", "Purba Bardhaman", "Government", "1800-345-5384", "Major WB Govt Medical College Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "Midnapore Medical College & Hospital", "West Bengal", "Paschim Medinipur", "Government", "1800-345-5384", "Major WB Govt Medical College Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "Bankura Sammilani Medical College & Hospital", "West Bengal", "Bankura", "Government", "1800-345-5384", "Major WB Govt Medical College Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "Malda Medical College & Hospital", "West Bengal", "Malda", "Government", "1800-345-5384", "Major WB Govt Medical College Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "Murshidabad Medical College & Hospital, Berhampore", "West Bengal", "Murshidabad", "Government", "1800-345-5384", "Major WB Govt Medical College Hospital accepting Swasthya Sathi."),
    ("swasthya_sathi", "College of Medicine & JNM Hospital, Kalyani", "West Bengal", "Nadia", "Government", "1800-345-5384", "Major WB Govt Medical College Hospital accepting Swasthya Sathi."),
]

NETWORK_LABELS = {
    "railways": "Indian Railways / RELHS (UMID)",
    "esic": "ESIC (e-Pehchan)",
    "cghs_echs": "CGHS / ECHS",
    "swasthya_sathi": "West Bengal Swasthya Sathi",
}


def ingest_special_hospitals(db_path: Path = KB_SQLITE_PATH) -> int:
    conn = sqlite3.connect(db_path.as_posix())
    try:
        conn.execute("DROP TABLE IF EXISTS special_network_hospitals_fts")
        conn.execute("DROP TABLE IF EXISTS special_network_hospitals")
        conn.execute(
            """
            CREATE TABLE special_network_hospitals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                network TEXT NOT NULL,
                network_label TEXT NOT NULL,
                name TEXT NOT NULL,
                state TEXT NOT NULL,
                state_norm TEXT NOT NULL,
                district TEXT NOT NULL,
                district_norm TEXT NOT NULL,
                facility_type TEXT NOT NULL,
                helpline TEXT,
                note TEXT,
                maps_url TEXT
            )
            """
        )
        conn.execute("CREATE INDEX idx_snh_network_state ON special_network_hospitals(network, state_norm)")
        conn.execute("CREATE INDEX idx_snh_network_dist ON special_network_hospitals(network, district_norm)")

        conn.execute(
            """
            CREATE VIRTUAL TABLE special_network_hospitals_fts USING fts5(
                name,
                state,
                district,
                network_label,
                note,
                content='special_network_hospitals',
                content_rowid='id',
                tokenize='porter unicode61'
            )
            """
        )

        for network, name, state, district, ftype, helpline, note in SPECIAL_HOSPITALS:
            maps_q = f"{name}, {district}, {state}"
            maps_url = f"https://www.google.com/maps/search/?api=1&query={quote_plus(maps_q)}"
            conn.execute(
                """
                INSERT INTO special_network_hospitals (
                    network, network_label, name, state, state_norm,
                    district, district_norm, facility_type, helpline, note, maps_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    network,
                    NETWORK_LABELS[network],
                    name,
                    state,
                    state.strip().lower(),
                    district,
                    district.strip().lower(),
                    ftype,
                    helpline,
                    note,
                    maps_url,
                ),
            )

        conn.execute("INSERT INTO special_network_hospitals_fts(special_network_hospitals_fts) VALUES('rebuild')")
        conn.execute(
            "INSERT OR REPLACE INTO kb_meta(key, value) VALUES('special_network_hospitals_count', ?)",
            (str(len(SPECIAL_HOSPITALS)),),
        )
        conn.commit()
    finally:
        conn.close()
    return len(SPECIAL_HOSPITALS)


if __name__ == "__main__":
    n = ingest_special_hospitals()
    counts: Dict[str, int] = {}
    for row in SPECIAL_HOSPITALS:
        counts[row[0]] = counts.get(row[0], 0) + 1
    print(f"Indexed {n} special-network hospitals into {KB_SQLITE_PATH}: {counts}")
