"""Audition helper to lock in the clearest English Bulbul v4 Flash pronunciation of 'Raahat'.

Generates 3 short en-IN (ritu_en_medical) Opus/OGG voice samples inside gitignored tmp_audio/:
  1. tmp_audio/en_raa_hut.ogg           -> "Namaste, I am Raa-hut, your healthcare cost and scheme guide."
  2. tmp_audio/en_raahat.ogg            -> "Namaste, I am Raahat, your healthcare cost and scheme guide."
  3. tmp_audio/en_devanagari_rahat.ogg  -> "Namaste, I am राहत, your healthcare cost and scheme guide."

Listen locally (e.g. `open tmp_audio/` or `afplay tmp_audio/en_raa_hut.ogg`) and update
`RAAHAT_EN_PHONETIC` in `app/services/sarvam.py` if you prefer another variant.
"""
from __future__ import annotations

import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.services.sarvam import _get_client, ensure_ogg_opus_mono

OUT_DIR = ROOT / "tmp_audio"

VARIANTS = [
    ("en_raa_hut.ogg", "Namaste, I am Raa-hut, your healthcare cost and scheme guide."),
    ("en_raahat.ogg", "Namaste, I am Raahat, your healthcare cost and scheme guide."),
    ("en_devanagari_rahat.ogg", "Namaste, I am राहत, your healthcare cost and scheme guide."),
]


def main() -> None:
    settings = get_settings()
    client = _get_client(settings)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, phrase in VARIANTS:
        resp = client.text_to_speech.convert(
            text=phrase,
            language_code="en-IN",
            model=settings.sarvam_tts_model,
            speaker="ritu_en_medical",
            output_audio_codec="opus",
            speech_sample_rate=16000,
            enable_preprocessing=True,
        )
        audios = getattr(resp, "audios", None) or []
        if not audios:
            raise RuntimeError(f"Empty audio returned for {filename}")
        raw_audio = base64.b64decode(audios[0])
        ogg_bytes = ensure_ogg_opus_mono(raw_audio)
        out_path = OUT_DIR / filename
        out_path.write_bytes(ogg_bytes)
        print(f"[OK] {out_path} ({len(ogg_bytes):,} bytes, OggS={ogg_bytes[:4] == b'OggS'}) <- {phrase!r}")


if __name__ == "__main__":
    main()
