"""Checkpoint 1 local smoke test: verifies Gemini API + Sarvam TTS + Sarvam STT round-trip."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Allow running directly as `python scripts/test_apis.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google import genai

from app.config import BASE_DIR, get_settings
from app.services.sarvam import sarvam_stt, sarvam_tts


async def main() -> None:
    s = get_settings()
    print("=== Havai Checkpoint 1: Local API Smoke Test ===")

    # 1. Gemini check
    if not s.gemini_api_key:
        print("[FAIL] GEMINI_API_KEY missing in .env")
        return

    client = genai.Client(api_key=s.gemini_api_key)
    reply_text = ""
    last_exc = None
    for model_name in dict.fromkeys([s.gemini_model, s.gemini_fallback_model]):
        print(f"Testing Gemini model: {model_name} ...")
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=(
                    "Explain coronary angioplasty in 1 warm, simple Hindi sentence (Devanagari script) "
                    "without giving any medical advice."
                ),
            )
            reply_text = (resp.text or "").strip()
            print(f"[OK] Gemini reply ({model_name}): {reply_text}")
            break
        except Exception as exc:
            last_exc = exc
            print(f"[WARN] Gemini model '{model_name}' failed: {exc}")
    if not reply_text:
        print(f"[FAIL] All Gemini models failed: {last_exc}")
        return

    # 2. Sarvam TTS check
    if not s.sarvam_api_key:
        print("[SKIP] SARVAM_API_KEY missing in .env — add it to test voice STT/TTS.")
        return

    print(f"Testing Sarvam TTS ({s.sarvam_tts_model}, speaker={s.sarvam_tts_speaker}) ...")
    audio_bytes = await sarvam_tts(reply_text, "hi-IN", s)
    if not audio_bytes:
        print("[FAIL] Sarvam TTS returned empty audio (check ENABLE_TTS=true and credits).")
        return

    out_path = BASE_DIR / "test_reply.ogg"
    out_path.write_bytes(audio_bytes)
    is_ogg = audio_bytes[:4] == b"OggS"
    print(
        f"[OK] Sarvam TTS saved {out_path.name} "
        f"({len(audio_bytes):,} bytes, OggS header={is_ogg})"
    )

    # 3. Sarvam STT round-trip check on the generated audio
    print(f"Testing Sarvam STT ({s.sarvam_stt_model}, codemix) round-trip ...")
    transcript, detected_lang = await sarvam_stt(audio_bytes, s)
    print(f"[OK] Sarvam STT ({detected_lang}): {transcript}")
    print("\nAll Checkpoint 1 checks PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
