<p align="center">
  <img src="static/raahat_full_logo_blue_green.jpg" alt="Raahat Logo" width="260" />
</p>

<h1 align="center">Raahat — Care Shouldn't Cost a Family Its Savings</h1>

<p align="center">
  <strong>A voice-first WhatsApp &amp; web healthcare companion across 23 Indian languages.</strong><br/>
  Built for the <strong>Scaler × Wispr Flow ("India Runs on Voice")</strong> Finale by <em>Team Hava Havai (Happy &amp; Vaibhav)</em>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Languages-23%20Indian%20Languages-00ACA9?style=for-the-badge" alt="23 Indian Languages" />
  <img src="https://img.shields.io/badge/Schemes-413%20(All%2036%20States%2FUTs)-013766?style=for-the-badge" alt="413 Schemes" />
  <img src="https://img.shields.io/badge/Hospitals-30%2C475%20%2B%20Live%20NHA%20HEM%202.0-32A826?style=for-the-badge" alt="Live NHA HEM 2.0" />
  <img src="https://img.shields.io/badge/Safety-Zero%20Medical%20Advice-D97706?style=for-the-badge" alt="Zero Medical Advice" />
</p>

<p align="center">
  <a href="https://raahat-healthcare-companion.up.railway.app/"><strong>🌐 Try Live Voice Web App</strong></a> &nbsp;·&nbsp;
  <a href="https://wa.me/919730641996?text=Namaste%20Raahat%2C%20%E0%A4%A4%E0%A5%81%E0%A4%AE%20%E0%A4%AE%E0%A5%87%E0%A4%B0%E0%A5%80%20%E0%A4%95%E0%A5%88%E0%A4%B8%E0%A5%87%20%E0%A4%AE%E0%A4%A6%E0%A4%A6%20%E0%A4%95%E0%A4%B0%20%E0%A4%B8%E0%A4%95%E0%A4%A4%E0%A5%87%20%E0%A4%B9%E0%A5%8B%3F"><strong>💬 Chat on WhatsApp</strong></a> &nbsp;·&nbsp;
  <a href="https://raahat-healthcare-companion.up.railway.app/qr"><strong>📱 WhatsApp QR</strong></a> &nbsp;·&nbsp;
  <a href="https://raahat-healthcare-companion.up.railway.app/offline"><strong>🧮 Zero-Key Offline Auditor</strong></a>
</p>

---

## Why We Built Raahat

Imagine standing outside a Tier-2 hospital billing desk holding a **₹3.5 lakh surgery estimate** for your father. You have 20 minutes before admission. You don't know if the bill is inflated, whether your state scheme or senior 70+ cover applies, which nearby hospital actually accepts Ayushman Bharat, or that the prescribed medicines cost **50–90% less** at a Jan Aushadhi store down the road.

- **40 Crore+ Indians (30%+)** have **zero health insurance** *(NITI Aayog)*.
- **₹4.06 Lakh Crore/year (42.7%)** of India's health spend is paid **straight from family pockets** *(MoHFW National Health Accounts 2023–24)*.
- Only **10–12% of India speaks English**, while **50+ Crore (500M+) Indians already use WhatsApp** *(Meta)* and **98% of Indian internet users** use regional languages *(IAMAI-Kantar)*.

Families don't need another English web portal or app download during a medical crisis. They need a **calm, honest voice companion right inside WhatsApp**.

---

## Try Raahat Right Now (Scan & Speak!)

<table>
  <tr>
    <td width="220" align="center">
      <img src="static/raahat_qr.png" alt="Scan to Chat with Raahat on WhatsApp" width="185" /><br/>
      <strong>Scan to Chat on WhatsApp</strong><br/>
      <code>+91 97306 41996</code>
    </td>
    <td>
      <strong>Just send a voice note, text, or bill/prescription photo in any of 23 Indian languages:</strong>
      <ul>
        <li>🏥 <strong>Hospital Bills, Cover &amp; Live Hospitals:</strong> Audit quotes vs. PM-JAY/CGHS rates, check all <strong>36 State/UT schemes</strong> + Railways, ESIC, CGHS/ECHS &amp; CAPF, and find <strong>live NHA HEM 2.0</strong> Govt &amp; Private hospitals with real phone numbers &amp; Google Maps.</li>
        <li>🤝 <strong>High-Bill Relief, NGOs &amp; Crowdfunding:</strong> Smart cover-aware gap check (never spams crowdfunding when your state scheme covers the bill!), RAN/CMRF, <strong>4 verified Medical Trusts</strong> (Tata Trusts, ICS, CanKids, Sri Sathya Sai) &amp; opt-in Milaap/Ketto drafts.</li>
        <li>🤱 <strong>400+ Special Health &amp; Welfare Schemes:</strong> Maternity, disability &amp; assistive aids, universal 70+ seniors (Ayushman Vay Vandana), child surgery (RBSK), TB (₹1,000/mo Ni-kshay), rare diseases &amp; worker boards.</li>
        <li>💊 <strong>Cheaper Medicines:</strong> Snap a prescription photo or speak medicine names to find <strong>50–85% cheaper</strong> Jan Aushadhi &amp; AMRIT Pharmacy generics.</li>
      </ul>
      <em>Every audit includes a clean <strong>Audio-First</strong> voice reply + a native tappable <strong>Open Action Card</strong> button (zero long URLs, zero PII!).</em>
    </td>
  </tr>
</table>

> [!IMPORTANT]
> **Strict Safety Boundary:** Raahat helps with healthcare **costs, schemes, hospitals, and generic medicine prices** — it **never** provides medical diagnosis, prescriptions, or clinical treatment advice.

---

## End-to-End Voice-First Architecture

<p align="center">
  <img src="static/raahat_kb_architecture.jpg" alt="Raahat End-to-End Voice-First Healthcare Architecture" width="100%" />
</p>

**Why Raahat isn't an LLM wrapper:**
- **Real-Time Govt API + Local Hybrid KB:** Queries live **NHA HEM 2.0** (`1,581` official NHA district codes) for active Govt & Private hospitals with verified contact phones & Maps — with a `3.5s` timeout fallback to our `<2.5 ms`, `₹0/query` local **SQLite + FTS5** database (`30,475` hospitals · `19,352` PINs · `2,567` medicines · `413` schemes).
- **Deterministic Rules + `<1 ms` 4-Stage Claim Verifier:** Pricing benchmarks, non-stacking state/central scheme caps, under-70 ration-card intake, and cover-aware funding waterfalls run in pure Python — and our **Claim Verifier** inspects every reply *before* delivery to block unverified `₹` figures, fake helplines, untrusted URLs, or false empanelment claims.
- **Audio-First Across 23 Indian Languages:** Sarvam `saaras:v4` (23 languages voice-in + Gemini Audio fallback) & `bulbul:v4-flash` / `bulbul:v3` (11 native voice-out languages + SHA-256 disk cache + graceful text fallback), delivering **Voice Note first** on WhatsApp & `/live` (with a collapsed text drawer on `/live`).

---

## Explore Under the Hood (Click to Expand)

<details>
<summary><strong>📊 Inside the Hybrid Knowledge Base (413 Schemes · 30,475 Hospitals · 2,567 Medicines · 55 Verified Sources)</strong></summary>

<br/>

Raahat runs a fast, memory-mapped **2-layer hybrid deterministic KB** (`<2.5 ms` indexed queries, `₹0` DB hosting). Every curated record carries `source_id`, `verified_date`, and `ttl_days`:

| Store / Source | Records | What It Covers |
|---|---|---|
| **Live `NHA HEM 2.0` API** + `data/nha_districts.json` | **1,581 official NHA district codes (37 States/UTs)** | Real-time active Govt & Private PM-JAY empanelled hospitals by PIN, district, town, or hospital name — with verified phone & Maps (15-min cache, 3.5s timeout → SQLite fallback) |
| **`data/kb.sqlite` (SQLite + FTS5)** | **30,475 hospitals · 356 Tier-2 schemes · 19,352 PINs · 2,567 medicines** | 30,271 MoHFW hospitals (867 corrupted GPS rows cleaned) + **154 Special-Network hospitals** (65 Railways, 47 ESIC, 29 CGHS/ECHS, 13 WB Swasthya Sathi) + **356 `myScheme.gov.in` welfare schemes** + 19,352 geocoded India Post PINs + 2,474 Jan Aushadhi SKUs |
| **`data/schemes.json`** | **57 Tier-1 schemes** | **100% of all 36 States & UTs** + Central/Occupation schemes (`PM-JAY`, `Vay Vandana 70+`, `RELHS Railways`, `ESIC`, `CGHS/ECHS`, `Ayushman CAPF`, `RBSK`, `NTEP Ni-kshay`, `NPRD`, `JSSK`, `PMNDP`, `RAN`, `PMNRF`, `HMDG`, `BOCW`, **4 Verified NGO/Medical Trusts** + `Crowdfunding`) |
| **`data/procedures.json`** | **57** | PM-JAY HBP 2022 package ranges (45 inpatient + 12 diagnostics) + package inclusions & double-billing rules |
| **`data/medicines.json`** | **93** | Curated essential chronic/acute generics with brand aliases, Jan Aushadhi MRP, AMRIT Pharmacy flags & 5 NPPA-capped implants |
| **`data/hospitals.json`** | **50** | Curated geo-tagged Govt, Regional Cancer Centre & Charitable Trust hubs with AMRIT & Jan Aushadhi counter flags |
| **`data/playbooks.json`** | **4** | Hospital desk refusal counter-scripts, written denial rights, and official state SHA / grievance helplines |
| **`data/sources.json`** | **55** | Official `.gov.in` / `.nic.in` & verified institutional source allowlist powering staleness & Claim Verifier guardrails |

</details>

<details>
<summary><strong>🛡️ 4-Layer Fallbacks, 14-Day Memory & Automated Weekly Data Freshness</strong></summary>

<br/>

| Scenario | How Raahat Handles It Automatically |
|---|---|
| **Sarvam STT outage / quota limit** | Falls back automatically to **Gemini Audio transcription** (all 23 languages) |
| **Sarvam TTS unavailable / 12 text-only langs** | Persistent **SHA-256 disk cache** + clean formatted text delivery (zero crash) |
| **Gemini 503/504/429 spike** | Automatic primary → fallback model chain + deterministic 36-state offline fallback |
| **Live NHA HEM 2.0 slow / down** | `3.5s` timeout → silent fallback to **30,475-hospital local SQLite + FTS5** |
| **Hospitals de-empanelled / policies change** | Live HEM 2.0 (15m TTL) + **Weekly Sunday GitHub Actions Cron** ([`refresh-kb.yml`](.github/workflows/refresh-kb.yml) + [`refresh_kb.py`](scripts/refresh_kb.py)) with atomic staging build, Claim Verifier CI gate, human-reviewed PR, and user **Report Outdated Info (`/feedback`)** button on every Action Card |
| **Multi-day hospital visits & privacy** | **14-day inactivity session memory** (tracks up to 3 parked family cases per phone); **zero PII stored** (never asks for Aadhaar, ABHA, or bank details) |

</details>

<details>
<summary><strong>⚡ 1-Command Docker Quick Start (Zero API Keys Required) & Local Dev</strong></summary>

<br/>

No `.env` file or API keys are required to boot, run deterministic cost/scheme/hospital/medicine audits, inspect verified sources, or generate `/card/{token}` Mobile Action Cards (verified on every push via [`.github/workflows/docker-verify.yml`](.github/workflows/docker-verify.yml)):

```bash
docker compose up --build
```

Then open **[http://localhost:8000](http://localhost:8000)**.

To enable full live voice & AI locally, copy `.env.example` to `.env`, add `GEMINI_API_KEY` and `SARVAM_API_KEY`, and restart.

**Local Python Dev & Verification:**
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Validate all 6 KB JSONs (schema, coordinates, provenance)
.venv/bin/python scripts/validate_kb.py

# Run deterministic Claim Verifier (6/6) & Offline Engine Suite
.venv/bin/python scripts/test_step4_claim_verifier.py
.venv/bin/python scripts/test_engine_offline.py

# Start local server
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

</details>

<details>
<summary><strong>🔌 Zero-Key Local Mode vs. Full Live Mode Comparison</strong></summary>

<br/>

`GET /` automatically adapts to your environment (while `/offline` and `/live` always work in both modes):

| Feature | Zero-Key Mode (`docker compose up`, no `.env`) | Full Live Mode (`GEMINI_API_KEY` + `SARVAM_API_KEY` + WhatsApp) |
|---|---|---|
| **Home (`/`), Live Portal (`/live`), Offline Auditor (`/offline`)** | `GET /` serves Offline Auditor (`index.html`, `200 OK`) | `GET /` serves Voice-First Live Portal (`live.html`) with Audio-First player & collapsed text drawer |
| **Instant Cost & Hospital Check (`POST /api/offline-audit`)** | **100% Active** — 413 schemes, 57 procedures, 2,567 medicines, 30,475 hospitals & refusal scripts | **100% Active** |
| **Shareable Mobile Action Cards (`GET /card/{token}`)** | **100% Active** — compact mobile card, short 11-char tokens, tap-to-call helplines, printable PDF & WhatsApp share | **100% Active** + native WhatsApp `cta_url` button |
| **Voice & Photo Chat (`POST /api/web-turn` & `POST /webhook`)** | Local mic playback + graceful `{key_missing: true}` notice | **100% Active** — 23-lang Sarvam STT → Gemini Vision/Chat → Claim Verifier → Audio-First Bulbul TTS |

</details>
