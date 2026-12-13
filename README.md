# Raahat — Voice-first Healthcare Cost, Scheme and Medicine Navigator

> **Live Hosted App (Railway):** [https://raahat-healthcare-companion.up.railway.app/](https://raahat-healthcare-companion.up.railway.app/)  
> **Live WhatsApp Companion :** [Chat on WhatsApp](https://wa.me/919730641996?text=Namaste%20Raahat%2C%20%E0%A4%A4%E0%A5%81%E0%A4%AE%20%E0%A4%AE%E0%A5%87%E0%A4%B0%E0%A5%80%20%E0%A4%95%E0%A5%88%E0%A4%B8%E0%A5%87%20%E0%A4%AE%E0%A4%A6%E0%A4%A6%20%E0%A4%95%E0%A4%B0%20%E0%A4%B8%E0%A4%95%E0%A4%A4%E0%A5%87%20%E0%A4%B9%E0%A5%8B%3F) · [Scannable QR Poster](https://raahat-healthcare-companion.up.railway.app/qr) · [Offline Cost & Hospital Auditor](https://raahat-healthcare-companion.up.railway.app/offline)  
> *(Full live Sarvam Indic Voice + Gemini Vision OCR + WhatsApp + Zero-Key Auditor running in production)*

Built for the **Scaler × Wispr Flow ("India Runs on Voice")** hackathon, **Raahat** is a voice-first WhatsApp & web companion in **23 Indian languages** (23 voice-in, 11 native voice-out) that helps Indian families audit hospital bills/quotes, navigate **413 government health & welfare schemes** across all **36 States & UTs** (including universal 70+ **Ayushman Vay Vandana**, Railways, ESIC, CGHS/ECHS, CAPF, maternity, disability, child surgery, TB/rare diseases & worker boards), find **live real-time empanelled hospitals** via NHA HEM 2.0 (with phone numbers & Google Maps), access **>₹5L relief** (RAN/CMRF, 4 verified NGO/Medical Trusts & 1-tap Milaap/Ketto crowdfunding drafts), and switch to **50–85% cheaper Jan Aushadhi / AMRIT** generic medicines — with a strict **zero medical advice** guardrail.

---

## 1-Command Docker Quick Start (Zero `.env` / Zero API Keys Required)

```bash
docker compose up --build
```

Then open **[http://localhost:8000](http://localhost:8000)** in your browser.

No `.env` file or API keys are required to boot, run deterministic cost/scheme/hospital/medicine audits (**Instant Cost & Hospital Check**), inspect verified data sources, record local browser voice tests, or generate localized `/card/{token}` Mobile Action Cards. Every push to `main` is automatically verified against this exact zero-`.env` Docker Compose workflow in [`.github/workflows/docker-verify.yml`](.github/workflows/docker-verify.yml).

---

## Zero-Key Local Mode vs. Full Live Mode (`.env` Keys Added)

`GET /` automatically adapts to your environment (while explicit **`GET /offline`** and **`GET /live`** routes always work in both modes):
- **Zero-Key Mode (`GEMINI_API_KEY` or `SARVAM_API_KEY` unset):** `GET /` serves the form-based Zero-Key Offline Auditor (`templates/index.html`) so evaluators immediately land on a 100%-working interactive screen.
- **Full Live Mode (both `GEMINI_API_KEY` and `SARVAM_API_KEY` configured, e.g. Railway):** `GET /` serves the WhatsApp-style Voice-First Live Portal (`templates/live.html`) with waveform voice playback and a footer link to `/offline`.

| Feature | Zero-Key Mode (`docker compose up`, no `.env`) | Full Live Mode (`GEMINI_API_KEY` + `SARVAM_API_KEY` + optional WhatsApp) |
|---|---|---|
| **Adaptive Home (`GET /`), Live Portal (`GET /live`), Offline Auditor (`GET /offline`) & Health (`GET /health`)** | `GET /` serves Offline Auditor (`200 OK`, `Deterministic KB: Ready`); `/live` & `/offline` both `200 OK` | `GET /` serves Voice-First Live Portal (`live.html`); `/offline` & `/live` both `200 OK` |
| **Instant Cost & Hospital Check (`POST /api/offline-audit`)** | **100% Active** — 4 one-click presets + full custom form across all 57 PM-JAY procedures, 57 Tier-1 + 356 Tier-2 schemes, 2,567 medicines/implants, 30,475 hospitals, funding waterfall (incl. 4 NGO/Medical Trusts) & refusal scripts | **100% Active** |
| **1-Screen Collapsible Mobile Action Cards (`GET /card/{token}`)** | **100% Active** — compact 1-screen mobile card with closed accordions, 3-field scheme summaries (Name, Cover Cap, Required Docs), tap-to-call helplines, printable A4 PDF & WhatsApp family share in all 5 languages | **100% Active** |
| **Sources & Data Verification (`GET /api/kb-summary`)** | **100% Active** — live counts, `verified_date` & `ttl_days` across all 6 `data/*.json` files | **100% Active** |
| **WhatsApp Scannable QR Page (`GET /qr`)** | **100% Active** — serves committed `static/raahat_qr.png` for `+91 97306 41996` (pre-filled Hindi greeting) with zero Meta API calls | **100% Active** |
| **Talk to Raahat — Voice & Photo Input (`POST /api/web-turn`)** | Browser mic records & plays back locally + graceful `{key_missing: true}` notice (zero 500 errors) | **100% Active** — `ffmpeg` 16 kHz mono conversion → Sarvam STT → Gemini Vision/Chat → Bulbul TTS waveform playback + quick-reply buttons |
| **WhatsApp Cloud API Webhook (`POST /webhook`)** | Ready (degrades safely when `WA_ACCESS_TOKEN` is unset) | **100% Active** — blue ticks, typing indicator, voice notes, native `location_request_message`, SQLite `wamid` dedupe |

To activate live AI & voice locally, copy `.env.example` to `.env`, replace the placeholder values for `GEMINI_API_KEY` and `SARVAM_API_KEY` with your real keys (or export them in your shell), and restart `docker compose up`.

---

## Hybrid Architecture

| Layer | Engine / Model | Responsibility |
|---|---|---|
| **Deterministic Engine** | Pure Python + `data/kb.sqlite` + `data/*.json` (`audit.py`, `eligibility.py`, `crowdfunding.py`, `verifier.py`) | Ground-truth PM-JAY HBP 2022 cost benchmarks, non-stacking 36-state + occupation scheme eligibility (Railways/ESIC/CGHS/CAPF), `>₹5L` 4-tier waterfall (Cover → RAN/CMRF → 4 Medical Trusts/NGOs → Crowdfunding), 3-channel medicine savings, `<1 ms` 4-stage Claim Verifier |
| **Live Real-Time NHA HEM 2.0** | `app/services/nha_hem.py` (`apisprod.nha.gov.in`, 1,581 official NHA district codes) | Real-time active Govt (`G`) + Private (`P`) PM-JAY empanelled hospitals by PIN, district, town, or hospital name with verified phone numbers & compact Maps links (15-min cache, 3.5s timeout → silent SQLite fallback) |
| **Indic Voice (23 Languages)** | Sarvam AI `saaras:v4` (23-lang Voice-In + Gemini Audio fallback) + `bulbul:v4-flash` / `bulbul:v3` (11 native Voice-Out + SHA-256 disk cache + graceful text fallback) | Audio-first delivery on WhatsApp & `/live` (collapsed text drawer on `/live`) across all 22 Scheduled Indian Languages + English |
| **Reasoning & Vision OCR** | Google Gemini (`gemini-3.5-flash-lite` parser + `gemini-4-hydrogen` vision/replies with automatic fallback chain) | Structured intent/slot routing, hospital bill & prescription OCR, grounded native-script replies with strict zero-medical-advice guardrails |
| **State & Action Cards** | SQLite (`app/storage/sessions.py`) + stateless zlib URL codec (`card_codec.py`) | Per-sender serialized webhook locks, persistent `wamid` dedupe, **14-day multi-case session memory** (up to 3 parked cases/phone), and zero-PII shareable `/card/{token}` pages |

---

## Knowledge Base Architecture & Provenance (`data/kb.sqlite` + `data/*.json`)

![Raahat Knowledge Base Architecture](static/raahat_kb_architecture.jpg)

Raahat uses a **15.7 MB 2-layer hybrid deterministic KB** (`<2.5 ms` indexed queries, `₹0` DB hosting) — every curated record is tagged with `source_id`, `verified_date`, and `ttl_days`, and refreshed via our automated weekly GitHub Actions PR workflow ([`.github/workflows/refresh-kb.yml`](.github/workflows/refresh-kb.yml) + [`scripts/refresh_kb.py`](scripts/refresh_kb.py)):

| Store / File | Records | Coverage |
|---|---|---|
| Live `NHA HEM 2.0` API + `data/nha_districts.json` | **1,581 official NHA district codes (37 States/UTs)** | Real-time active Govt & Private PM-JAY empanelled hospitals by PIN, district, town, or hospital name — with verified contact phone & Maps link (15-min cache, 3.5s timeout → SQLite fallback) |
| `data/kb.sqlite` (SQLite + FTS5) | **30,475 hospitals · 356 Tier-2 schemes · 19,352 PINs · 2,567 medicines** | Read-only memory-mapped all-India index (`<2.5 ms`): 30,271 MoHFW hospitals (867 bad GPS fixed) + **154 Special-Network hospitals** (65 Railways, 47 ESIC, 29 CGHS/ECHS, 13 WB Swasthya Sathi) + **356 `myScheme.gov.in` health/welfare schemes** + 19,352 geocoded India Post PINs + 2,474 PMBI Jan Aushadhi SKUs |
| `data/schemes.json` | **57** | **100% of all 36 States & UTs** + Central/Occupation schemes (`PM-JAY`, universal 70+ `Ayushman Vay Vandana`, `RELHS Railways`, `ESIC`, `CGHS/ECHS`, `Ayushman CAPF`, `RBSK`, `NTEP Ni-kshay`, `NPRD Rare Diseases`, `JSSK`, `PMNDP`, `RAN`, `PMNRF`, `HMDG`, `BOCW`, **4 Verified NGO/Medical Trusts** + `Crowdfunding`) |
| `data/procedures.json` | **57** | PM-JAY HBP 2022 package ranges (45 inpatient + 12 diagnostics) across Cardiology, Oncology, Orthopaedics, Nephrology, Neurology, Ophthalmology, OB-GYN & General Surgery + package inclusions & double-billing rules |
| `data/medicines.json` | **93** | Curated essential chronic/acute generics with brand aliases, Jan Aushadhi MRP, AMRIT Pharmacy eligibility & 5 NPPA-capped implants (stents/knee implants) |
| `data/hospitals.json` | **50** | Geo-tagged (`lat`/`lng`) verified Govt, Regional Cancer Centre & Charitable Trust hubs with AMRIT & Jan Aushadhi counter flags |
| `data/playbooks.json` | **4** | Hospital desk counter-scripts, written denial rights, and state SHA / Charity Commissioner escalation helplines |
| `data/sources.json` | **55** | Official `.gov.in` / `.nic.in` regulator & scheme domain allowlist powering staleness & live verification guardrails |

---

## Local Python Dev & Verification

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Validate knowledge base schema, coordinates, & provenance
.venv/bin/python scripts/validate_kb.py

# Simulate evaluator zero-.env / zero-API-key boot & smoke checks
.venv/bin/python scripts/test_zero_key_boot.py

# Run local server
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```
