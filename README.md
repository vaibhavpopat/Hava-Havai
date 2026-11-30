# Raahat — Voice & Photo Healthcare Cost, Scheme & Medicine Navigator.

> **Live Hosted App (Railway):** `[PASTE_RAILWAY_LIVE_URL_HERE]`  
> *(Full live Sarvam Indic Voice + Gemini Vision OCR + WhatsApp + Zero-Key Auditor running in production)*

Built for the **Scaler × Wispr Flow ("India Runs on Voice")** hackathon, **Raahat** helps Tier 2, Tier 3, and rural Indian families audit hospital estimates, check government health scheme eligibility (including universal 70+ **Ayushman Vay Vandana**), find nearby empanelled hospitals via GPS or 6-digit PIN code, switch to cheaper **Jan Aushadhi / AMRIT / NPPA** generic medicines, and handle cashless refusal at hospital billing desks—in **Hindi, Marathi, Kannada, Gujarati, and English**, with a strict **zero medical advice** guardrail.

---

## 1-Command Docker Quick Start (Zero `.env` / Zero API Keys Required)

```bash
docker compose up --build
```

Then open **[http://localhost:8000](http://localhost:8000)** in your browser.

No `.env` file or API keys are required to boot, explore the verified knowledge base, record local browser voice tests, run deterministic cost/scheme/medicine audits, or generate localized `/card/{token}` Mobile Action Cards.

---

## Zero-Key Local Mode vs. Full Live Mode (`.env` Keys Added)

| Feature | Zero-Key Mode (`docker compose up`, no `.env`) | Full Live Mode (`GEMINI_API_KEY` + `SARVAM_API_KEY` + optional WhatsApp) |
|---|---|---|
| **Branded Web Dashboard (`GET /`) & Health (`GET /health`)** | Active (`200 OK`, live capability status strip) | Active |
| **Offline Deterministic Cost, Scheme & Medicine Auditor (`POST /api/offline-audit`)** | **100% Active** — 4 one-click presets + full custom form across all 57 PM-JAY procedures, 15 schemes, 93 medicines/implants, funding waterfall & refusal scripts | **100% Active** |
| **Shareable Localized Mobile Action Cards (`GET /card/{token}`)** | **100% Active** — printable A4 + WhatsApp-ready card in all 5 languages | **100% Active** |
| **Verified Knowledge Base Explorer (`GET /api/kb-summary`)** | **100% Active** — browseable counts, `verified_date` & `ttl_days` across all 6 `data/*.json` files | **100% Active** |
| **WhatsApp Scannable QR Page (`GET /qr`)** | **100% Active** — serves committed `static/raahat_qr.png` with zero Meta API calls | **100% Active** |
| **Browser Microphone Recorder & Local Playback (Panel 1)** | **Active locally** in browser + graceful `{key_missing: true}` notice | **Active** with `ffmpeg` 16 kHz mono conversion -> Sarvam STT -> Gemini -> Bulbul TTS playback |
| **Multilingual Voice, Photo OCR & Conversational AI (`POST /api/web-turn`)** | Shows clean "Key Not Set" banner (zero 500 errors) | **100% Active** (5-language STT/TTS + Bill/Prescription Vision OCR + Follow-up buttons) |
| **WhatsApp Cloud API Webhook (`POST /webhook`)** | Ready (degrades safely when `WA_ACCESS_TOKEN` unset) | **100% Active** (blue ticks, typing indicator, voice notes, native `location_request_message`, SQLite `wamid` dedupe) |

To activate live AI & voice locally, copy `.env.example` to `.env` (or export `GEMINI_API_KEY` and `SARVAM_API_KEY` in your shell) and restart `docker compose up`.

---

## Hybrid Architecture

| Layer | Engine / Model | Responsibility |
|---|---|---|
| **Deterministic Engine** | Pure Python + `data/*.json` (`audit.py`, `eligibility.py`, `playbooks.py`, `freshness.py`) | Ground-truth PM-JAY HBP 2022 cost benchmarks, non-stacking central/state scheme eligibility, `>₹5L` RAN/CMRF funding waterfall, Haversine GPS & PIN hospital ranking, 3-channel medicine savings, zero-bracket refusal playbooks |
| **Indic Voice (STT & TTS)** | Sarvam AI `saaras:v4` (`codemix`, dynamic KB keyterms) + `bulbul:v4-flash` (`16 kHz` Opus + SHA-256 disk cache + HTTP 402 fallback) | Native-script speech recognition & natural regional voice replies in `hi-IN`, `mr-IN`, `kn-IN`, `gu-IN`, `en-IN` |
| **Reasoning & Vision OCR** | Google Gemini (`gemini-3.5-flash-lite` parser + `gemini-4-hydrogen` vision/replies with automatic fallback) | Structured intent/slot routing, hospital bill & prescription OCR, grounded native-script replies with once-per-session disclaimer and strict zero-medical-advice guardrails |
| **State & Action Cards** | SQLite (`app/storage/sessions.py`) + stateless zlib URL codec (`card_codec.py`) | Per-sender serialized webhook locks, persistent `wamid` dedupe, 20-message session memory, non-repeating follow-up buttons, and shareable `/card/{token}` pages |

---

## Provenance-Tagged Knowledge Base (`data/*.json`)

Every record in Raahat's knowledge base is tagged with `source_id`, `verified_date`, and `ttl_days` and validated by `scripts/validate_kb.py`:

| File | Records | Coverage |
|---|---|---|
| `data/schemes.json` | **15** | National (`PM-JAY`, universal 70+ `Ayushman Vay Vandana`, `RAN`, `ESIC`) + converged state schemes (`MJPJAY` Maharashtra + Section 41AA Charity Beds, `AB-ArK` Karnataka + Yeshasvini, `PMJAY-MA` Gujarat ₹10L) & state CMRFs |
| `data/procedures.json` | **57** | PM-JAY HBP 2022 package ranges (45 inpatient + 12 diagnostics) across Cardiology, Oncology, Orthopaedics, Nephrology, Neurology, Ophthalmology, OB-GYN & General Surgery + package inclusions & double-billing rules |
| `data/medicines.json` | **93** | 88 essential chronic/acute generics & 5 NPPA-capped implants with Jan Aushadhi MRP, AMRIT Pharmacy eligibility, and NPPA ceiling prices |
| `data/hospitals.json` | **50** | Geo-tagged (`lat`/`lng`) verified Govt, Regional Cancer Centre & Charitable Trust hospitals across 14 KA/MH/GJ hubs with AMRIT & Jan Aushadhi counter flags |
| `data/playbooks.json` | **4** | Hospital desk counter-scripts, written denial rights, and state SHA / Charity Commissioner escalation helplines |
| `data/sources.json` | **19** | Official `.gov.in` / `.nic.in` regulator & scheme domain allowlist powering staleness & live verification guardrails |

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
