# Raahat (`havai`) — Hybrid Sarvam Voice + Gemini Healthcare Navigator

Built for the **Scaler × Wispr Flow ("India Runs on Voice")** hackathon.  
Helps Tier 2, Tier 3, and rural Indian families understand prescriptions/hospital quotations in their own language (**Hindi, Kannada, Gujarati, Marathi, English**), benchmark costs against official **PM-JAY HBP 2022** & **Jan Aushadhi** rates, check government health scheme eligibility (including universal 70+ **Ayushman Vay Vandana**), find nearby empanelled hospitals, and draft English **Milaap / Ketto** crowdfunding campaigns—all over **WhatsApp** with a strict **zero medical advice** guardrail.

## Hybrid Architecture (Sarvam Indic Voice + Gemini Reasoning & Vision)

| Stage | Model / Engine | Purpose |
|---|---|---|
| **STT** | Sarvam `saaras:v4` (`codemix`, `language_code="unknown"`) | Auto-detects regional speech + keeps English medical/scheme terms intact via `keyterms` |
| **First-Pass Parser** | Gemini `gemini-3.5-flash-lite` (Structured Outputs) | Classifies intent (`healthcare_navigation`, `doc_followup`, `medical_advice`, `greeting`, `out_of_scope`, `unclear_or_gibberish`), detects per-turn language switches, and extracts slots |
| **Vision OCR** | Gemini `gemini-4-hydrogen` (low thinking) | Structured JSON extraction from prescription, lab report, and hospital quotation photos |
| **Audit & Eligibility** | Hard-Gated Deterministic Engine (`data/*.json`) | Runs ONLY for `healthcare_navigation` / `doc_followup` — verified PM-JAY rates, Jan Aushadhi drug prices, KA/MH/GJ schemes & empanelled hospitals |
| **Grounded Reply** | Gemini `gemini-4-hydrogen` (low thinking) | Strict zero-medical-advice guardrails, once-per-session disclaimer, native script, `<400`-char TTS budget, WhatsApp Interactive MCQ buttons |
| **TTS** | Sarvam `bulbul:v4-flash` (`16000` Hz `opus`) | Per-turn native Indian medical/conversational speakers formatted for WhatsApp inline voice notes |

## Quick Start

1. Fill in `.env` (see `.env.example`): `SARVAM_API_KEY`, `GEMINI_API_KEY`, `WA_ACCESS_TOKEN`, `WA_PHONE_NUMBER_ID`.
2. Run offline deterministic tests: `.venv/bin/python scripts/test_engine_offline.py`
3. Run Hybrid E2E test suite: `.venv/bin/python scripts/test_hybrid_e2e.py`
4. Start FastAPI: `.venv/bin/uvicorn app.main:app --port 8000`
