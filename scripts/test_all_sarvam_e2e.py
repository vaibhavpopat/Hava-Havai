"""End-to-end local test for the All-Sarvam Photo + Voice pipeline:
  1. Image -> gemma4 (/v2/chat/completions) structured JSON extraction
  2. Regional Audio -> saaras:v4 (codemix, language_code='unknown', medical keyterms)
  3. Deterministic PM-JAY / Jan Aushadhi / Scheme Eligibility Engine
  4. Grounded Reasoning & Guardrail -> sarvam-105b-conversations (native script, <500 chars voice)
  5. Voice Synthesis -> bulbul:v4-flash (16000 Hz opus -> output .ogg)

Usage:
  .venv/bin/python scripts/test_all_sarvam_e2e.py
  .venv/bin/python scripts/test_all_sarvam_e2e.py --image path/to/quote.jpg --audio path/to/query.ogg
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import BASE_DIR, get_settings
from app.pipeline import run_turn
from app.services.sarvam import sarvam_stt_sync, sarvam_tts_sync
from app.storage.sessions import SessionStore

SAMPLES_DIR = BASE_DIR / "samples"
DEFAULT_IMAGE = SAMPLES_DIR / "sample_hospital_quote.jpg"
DEFAULT_AUDIO = SAMPLES_DIR / "sample_query_kn.ogg"
DEFAULT_OUTPUT_OGG = SAMPLES_DIR / "output_reply.ogg"

# Authentic code-mixed Kannada query (Hubli family asking about 72yo father's ₹2.8L angioplasty estimate)
SAMPLE_KANNADA_QUERY = (
    "ನಮಸ್ಕಾರ, ನಮ್ಮ ತಂದೆಗೆ 72 ವರ್ಷ, ನಾವು ಹುಬ್ಬಳ್ಳಿಯಿಂದ. "
    "ಡಾಕ್ಟರ್ angioplasty ಗೆ 2.8 lakh estimate ಕೊಟ್ಟಿದ್ದಾರೆ. "
    "ಈ rate ಸರಿಯಾಗಿದೆಯಾ? ಮತ್ತೆ Ayushman card ಅಲ್ಲಿ free treatment ಸಿಗುತ್ತಾ?"
)


def ensure_sample_audio(audio_path: Path, settings) -> Path:
    if audio_path.exists() and audio_path.stat().st_size > 0:
        return audio_path
    print(f"[Prep] Generating realistic Kannada code-mixed test voice clip -> {audio_path.name} ...")
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    clip = sarvam_tts_sync(
        SAMPLE_KANNADA_QUERY,
        lang_code="kn-IN",
        settings=settings,
        speaker_override="chaitra_kn_conversation",
    )
    if not clip:
        raise RuntimeError("Failed generating sample regional audio clip via Bulbul TTS.")
    audio_path.write_bytes(clip)
    print(f"[Prep] Saved sample input audio: {audio_path} ({len(clip):,} bytes)")
    return audio_path


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end All-Sarvam Photo + Voice pipeline test")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Path to prescription/quote image")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Path to regional voice clip")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_OGG, help="Path to save output .ogg voice note")
    parser.add_argument(
        "--live-sarvam",
        action="store_true",
        help="Call live Sarvam STT/TTS APIs (or set USE_LIVE_SARVAM=1). Default is dry-run TTS/STT to save credits.",
    )
    args = parser.parse_args()

    from scripts._sarvam_test_helpers import use_live_sarvam, verify_tts_sync

    live_sarvam = args.live_sarvam or use_live_sarvam()
    settings = get_settings()
    if live_sarvam and not settings.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is missing in .env")

    if not args.image.exists():
        raise FileNotFoundError(f"Sample image not found: {args.image}")

    img_bytes = args.image.read_bytes()
    img_mime = mimetypes.guess_type(str(args.image))[0] or "image/jpeg"

    print("\n" + "=" * 68)
    print("STEP 1 — STT (saaras:v4 | mode=codemix | language_code=unknown)")
    print("=" * 68)
    if live_sarvam:
        audio_path = ensure_sample_audio(args.audio, settings)
        audio_bytes = audio_path.read_bytes()
        audio_mime = mimetypes.guess_type(str(audio_path))[0] or "audio/ogg"
        t0 = time.perf_counter()
        transcript, detected_lang = sarvam_stt_sync(
            audio_bytes,
            settings,
            filename=audio_path.name,
            mime_type=audio_mime,
        )
        print(f"Latency       : {time.perf_counter() - t0:.2f}s")
    else:
        transcript, detected_lang = SAMPLE_KANNADA_QUERY, "kn-IN"
        print("Mode          : DRY-RUN (USE_LIVE_SARVAM not set; using sample Kannada transcript)")
    print(f"Detected Lang : {detected_lang}")
    print(f"Transcript    : {transcript}")

    print("\n" + "=" * 68)
    print("STEP 2 & 3 — Vision + Deterministic Audit + Grounded Reasoning")
    print("=" * 68)
    t1 = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        store = SessionStore(tmp_db.name)
        result = run_turn(
            phone="e2e_test_user",
            user_query=transcript,
            lang_code=detected_lang,
            store=store,
            settings=settings,
            image_bytes=img_bytes,
            image_mime=img_mime,
        )
    print(f"Pipeline Time : {time.perf_counter() - t1:.2f}s")

    print("\n--- Extracted Document JSON ---")
    print(json.dumps(result["document"], indent=2, ensure_ascii=False))

    print("\n--- Deterministic Audit Summary ---")
    audit = result["audit"]
    proc = audit.get("matched_procedure") or {}
    print(f"Matched Proc  : {proc.get('name')} (PM-JAY: ₹{proc.get('pmjay_min_inr')}–₹{proc.get('pmjay_max_inr')})")
    print(f"Quoted Cost   : ₹{audit.get('quoted_amount_inr')} -> Verdict: {audit.get('cost_verdict')}")
    print(f"Jan Aushadhi  : {[m['generic_salt'] for m in audit.get('matched_medicines', [])]}")

    elig = result["eligibility"]
    print(f"Profile Slots : {elig.get('resolved_profile')}")
    print(f"Matched Schemes: {[s['name'] + ' [' + s['status'] + ']' for s in elig.get('eligible_schemes', [])]}")
    print(f"Empanelled    : {[h['name'] for h in elig.get('nearby_hospitals', [])]}")

    print("\n--- Grounded Spoken Reply ---")
    spoken = result["spoken_reply"]
    print(f"Length        : {len(spoken)} chars (limit < 350)")
    print(spoken)

    print("\n--- Grounded WhatsApp Text Card ---")
    print(result["whatsapp_text"])

    print("\n" + "=" * 68)
    print("STEP 4 — TTS (bulbul:v4-flash | 16000 Hz opus -> WhatsApp voice note)")
    print("=" * 68)
    out_audio = verify_tts_sync("E2E Kannada Reply", spoken, detected_lang, settings, live=live_sarvam)
    if out_audio:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(out_audio)
        print(f"Saved Output  : {args.out}")
    print("\nALL-SARVAM END-TO-END TEST COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
