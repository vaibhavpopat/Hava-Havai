# Swasthya Saathi (`havai`) — All-Sarvam Photo + Voice Healthcare Navigator

Built for the **Scaler × Wispr Flow ("India Runs on Voice")** hackathon.  
Helps Tier 2, Tier 3, and rural Indian families understand prescriptions/hospital quotations in their own language (**Hindi, Kannada, Gujarati, Marathi, English**), benchmark costs against official **PM-JAY HBP 2022** & **Jan Aushadhi** rates, check government health scheme eligibility (including universal 70+ **Ayushman Vay Vandana**), find nearby empanelled hospitals, and draft English **Milaap / Ketto** crowdfunding campaigns—all over **WhatsApp** with a strict **zero medical advice** guardrail.

## All-Sarvam AI Pipeline (Single `SARVAM_API_KEY`)

| Stage | Sarvam Model / Engine | Purpose |
|---|---|---|
| **STT** | `saaras:v4` (`mode="codemix"`, `language_code="unknown"`) | Auto-detects regional speech + keeps English medical/scheme terms intact via `keyterms` |
| **Vision** | `gemma4` (`/v2/chat/completions`) | Fast synchronous JSON extraction from prescription/quotation photos |
| **Audit & Eligibility** | Deterministic Python Engine (`data/*.json`) | Grounded PM-JAY HBP 2022 benchmarks, Jan Aushadhi drug prices, KA/MH/GJ schemes & empanelled hospitals (zero hallucination) |
| **Reasoning & Guardrail** | `sarvam-105b-conversations` | Strict zero-medical-advice reply in user's native script (`<500` chars spoken + structured WhatsApp card) |
| **TTS** | `bulbul:v4-flash` (`16000` Hz `opus`) | Natural language-matched Indian voices formatted for WhatsApp voice notes |

## Quick Start

### 1. Configure `.env`
```bash
cp .env.example .env
```
Add your `SARVAM_API_KEY` (and Meta WhatsApp credentials when connecting the webhook).

### 2. Run Offline Deterministic Tests (₹0 API cost)
```bash
.venv/bin/python scripts/test_engine_offline.py
```

### 3. Run End-to-End Local Photo + Voice Test
```bash
.venv/bin/python scripts/test_all_sarvam_e2e.py
```
Or pass your own hospital quote image and regional audio clip:
```bash
.venv/bin/python scripts/test_all_sarvam_e2e.py --image path/to/quote.jpg --audio path/to/voice.ogg
```

### 4. Start the FastAPI Server
```bash
.venv/bin/uvicorn app.main:app --reload --port 8000
```
- Health check: `GET http://localhost:8000/health`
- Local photo + audio simulator: `POST http://localhost:8000/api/simulate`
- Meta WhatsApp webhook: `GET/POST <PUBLIC_BASE_URL>/webhook`
- Companion visual audit card: `GET <PUBLIC_BASE_URL>/card/{token}`
