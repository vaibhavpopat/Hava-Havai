"""Shared credit-saving Sarvam test helpers for scripts/test_*.py.

By default (USE_LIVE_SARVAM unset/false and no --live-sarvam CLI flag), tests validate:
  - voice_script presence & strict <350-char limit
  - clean_spoken_for_tts normalization (URLs/markdown stripped, 'Raahat' phonetic normalization)
  - deterministic per-language Bulbul speaker resolution
without spending live Sarvam AI credits on every refactor.

Pass `USE_LIVE_SARVAM=1` or `--live-sarvam` for live Bulbul TTS / Saaras STT verification.
"""
from __future__ import annotations

import os
import re
import sys
import time
from typing import Optional, Sequence

from app.config import Settings
from app.services.sarvam import (
    clean_spoken_for_tts,
    get_speaker_for_lang,
    sarvam_tts,
    sarvam_tts_sync,
)

_LATIN_RAAHAT_RE = re.compile(r"\b(?:raahat|rahat)\b", re.IGNORECASE)


def use_live_sarvam(argv: Optional[Sequence[str]] = None) -> bool:
    """Returns True only when explicitly opted in via USE_LIVE_SARVAM=1 or --live-sarvam."""
    args = sys.argv[1:] if argv is None else list(argv)
    if "--live-sarvam" in args:
        return True
    env_val = os.getenv("USE_LIVE_SARVAM", "").strip().lower()
    return env_val in {"1", "true", "yes", "on"}


def _assert_tts_ready(label: str, voice_script: str, lang_code: str, settings: Settings) -> tuple[str, str]:
    assert voice_script and len(voice_script) < 350, (
        f"{label}: voice_script must be non-empty and <350 chars (got {len(voice_script or '')}): {voice_script!r}"
    )
    cleaned = clean_spoken_for_tts(voice_script, lang_code=lang_code, max_chars=345)
    assert cleaned and len(cleaned) <= 345, (
        f"{label}: cleaned TTS text must be non-empty and <=345 chars (got {len(cleaned)})"
    )
    assert "http://" not in cleaned and "https://" not in cleaned, f"{label}: URL leaked into TTS text: {cleaned!r}"
    assert not _LATIN_RAAHAT_RE.search(cleaned), (
        f"{label}: un-normalized Latin 'Raahat' remained after clean_spoken_for_tts({lang_code}): {cleaned!r}"
    )
    speaker = get_speaker_for_lang(lang_code, settings)
    assert speaker, f"{label}: missing Bulbul speaker for {lang_code}"
    return cleaned, speaker


def verify_tts_sync(
    label: str,
    voice_script: str,
    lang_code: str,
    settings: Settings,
    *,
    live: Optional[bool] = None,
) -> Optional[bytes]:
    """Validates TTS readiness offline by default; runs live Sarvam Bulbul TTS when opted in."""
    cleaned, speaker = _assert_tts_ready(label, voice_script, lang_code, settings)
    is_live = use_live_sarvam() if live is None else live
    if not is_live:
        print(
            f"  [TTS DRY-RUN OK] {label}: {len(cleaned)} chars | lang={lang_code} | speaker={speaker} "
            "(set USE_LIVE_SARVAM=1 or --live-sarvam for live Bulbul)"
        )
        return None

    t0 = time.perf_counter()
    ogg = sarvam_tts_sync(voice_script, lang_code, settings)
    assert ogg and len(ogg) > 1000, f"{label}: Bulbul TTS failed or returned empty audio!"
    assert ogg[:4] == b"OggS", f"{label}: Expected OggS header, got {ogg[:4]!r}"
    assert len(ogg) <= 512 * 1024, f"{label}: Voice note exceeded 512 KB WhatsApp limit ({len(ogg)} bytes)"
    print(f"  [TTS LIVE OK] {label}: {len(cleaned)} chars -> {len(ogg):,} bytes OggS ({time.perf_counter()-t0:.2f}s)")
    return ogg


async def verify_tts_async(
    label: str,
    voice_script: str,
    lang_code: str,
    settings: Settings,
    *,
    live: Optional[bool] = None,
) -> Optional[bytes]:
    """Async counterpart of verify_tts_sync for async regression test suites."""
    cleaned, speaker = _assert_tts_ready(label, voice_script, lang_code, settings)
    is_live = use_live_sarvam() if live is None else live
    if not is_live:
        print(
            f"  [TTS DRY-RUN OK] {label}: {len(cleaned)} chars | lang={lang_code} | speaker={speaker} "
            "(set USE_LIVE_SARVAM=1 or --live-sarvam for live Bulbul)"
        )
        return None

    t0 = time.perf_counter()
    ogg = await sarvam_tts(voice_script, lang_code, settings)
    assert ogg and len(ogg) > 1000, f"{label}: Bulbul TTS failed or returned empty audio!"
    assert ogg[:4] == b"OggS", f"{label}: Expected OggS header, got {ogg[:4]!r}"
    assert len(ogg) <= 512 * 1024, f"{label}: Voice note exceeded 512 KB WhatsApp limit ({len(ogg)} bytes)"
    print(f"  [TTS LIVE OK] {label}: {len(cleaned)} chars -> {len(ogg):,} bytes OggS ({time.perf_counter()-t0:.2f}s)")
    return ogg
