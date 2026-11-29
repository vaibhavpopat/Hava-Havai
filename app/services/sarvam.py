"""Sarvam AI Indic Voice Service (Hybrid Architecture: strictly STT + TTS).

- STT: saaras:v4 (mode='codemix', language_code='unknown', dynamic keyterms from data/*.json)
- TTS: bulbul:v4-flash (16000 Hz opus, per-turn native speaker selection)
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sarvamai import SarvamAI

from app.config import DATA_DIR, Settings

logger = logging.getLogger(__name__)

SUPPORTED_LANGS = {"hi-IN", "kn-IN", "gu-IN", "mr-IN", "en-IN"}
SARVAM_MAX_KEYTERMS = 50


def _build_medical_keyterms(max_terms: int = SARVAM_MAX_KEYTERMS) -> List[str]:
    """Dynamically builds up to 50 STT keyterms from data/*.json (zero hardcoded domain lists)."""
    terms: List[str] = []
    seen: set[str] = set()

    def _add(term: Optional[str]) -> None:
        if len(terms) >= max_terms or not term:
            return
        clean = str(term).strip()
        if not clean or len(clean) > 40:
            return
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            terms.append(clean)

    def _load(name: str) -> dict:
        return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))

    schemes_db = _load("schemes.json")
    procs_db = _load("procedures.json")
    meds_db = _load("medicines.json")
    hosps_db = _load("hospitals.json")

    def _add_capped(term: Optional[str], cap_limit: int) -> None:
        if len(terms) >= min(cap_limit, max_terms):
            return
        _add(term)

    # 1. Schemes & crowdfunding platforms (up to 14 slots)
    scheme_limit = 14
    for s in schemes_db.get("schemes", []):
        _add_capped(s.get("short_code"), scheme_limit)
        for p in s.get("platforms", []):
            _add_capped(p.get("short_name"), scheme_limit)

    # 2. High-frequency procedures (up to 14 slots -> cumulative 28)
    proc_limit = min(len(terms) + 14, max_terms)
    for proc in procs_db.get("procedures", []):
        base_name = str(proc.get("canonical_name") or "").split("(")[0].strip()
        _add_capped(base_name, proc_limit)
        for alias in proc.get("aliases", []):
            a = str(alias).strip()
            if a.isascii() and 3 <= len(a) <= 16:
                _add_capped(a.upper() if len(a) <= 4 else a.title(), proc_limit)
                break

    # 3. Top medicine brands (up to 12 slots -> cumulative 40)
    med_limit = min(len(terms) + 12, max_terms)
    for med in meds_db.get("medicines", []):
        aliases = med.get("brand_aliases", [])
        if aliases:
            first = str(aliases[0]).strip()
            if first.isascii():
                _add_capped(first.title(), med_limit)

    # 4. Unique hub districts from hospitals.json (remaining slots up to 50)
    for hosp in hosps_db.get("hospitals", []):
        _add(hosp.get("district"))

    return terms[:max_terms]


MEDICAL_KEYTERMS: List[str] = _build_medical_keyterms()

# Native medical/conversational Bulbul v4 Flash voices per target language
SPEAKERS_BY_LANG: Dict[str, str] = {
    "hi-IN": "ritu_hi_medical",
    "kn-IN": "chaitra_kn_conversation",
    "gu-IN": "pooja_gu_conversational",
    "mr-IN": "ishita_mr_conversational",
    "en-IN": "ritu_en_medical",
}

LANGUAGE_DISPLAY_NAMES: Dict[str, str] = {
    "hi-IN": "Hindi (Devanagari script — हिंदी)",
    "kn-IN": "Kannada (Kannada script — ಕನ್ನಡ)",
    "gu-IN": "Gujarati (Gujarati script — ગુજરાતી)",
    "mr-IN": "Marathi (Devanagari script — मराठी)",
    "en-IN": "Indian English (Latin script ONLY)",
}


def _get_client(settings: Settings) -> SarvamAI:
    if not settings.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is not configured in .env")
    return SarvamAI(api_subscription_key=settings.sarvam_api_key)


def get_speaker_for_lang(lang_code: str, settings: Optional[Settings] = None) -> str:
    """Selects the Bulbul v4 Flash speaker strictly from the current turn's lang_code."""
    target_lang = lang_code if lang_code in SUPPORTED_LANGS else "hi-IN"
    if target_lang in SPEAKERS_BY_LANG:
        return SPEAKERS_BY_LANG[target_lang]
    if settings and settings.sarvam_tts_speaker:
        return settings.sarvam_tts_speaker
    return "ritu_hi_medical"


EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0001F1E6-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)


def clean_spoken_for_tts(text: str, max_chars: int = 345) -> str:
    """Strips URLs, markdown, emojis and hard-truncates cleanly at a sentence boundary under 350 chars."""
    cleaned = re.sub(r"https?://\S+", "", text or "")
    cleaned = EMOJI_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[*_`#•\-–—|>\[\]()]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars]
    for sep in ("।", ".", "?", "!"):
        idx = clipped.rfind(sep)
        if idx >= max_chars // 2:
            return clipped[: idx + 1].strip()
    return clipped.rsplit(" ", 1)[0].strip()


# ---------- 1. STT: saaras:v4 (codemix + auto language detect + dynamic data/*.json keyterms) ----------


def sarvam_stt_sync(
    audio_bytes: bytes,
    settings: Settings,
    filename: str = "voice.ogg",
    mime_type: str = "audio/ogg",
) -> Tuple[str, str]:
    """Transcribes audio via Sarvam Saaras v4 in codemix mode with dynamic medical/scheme keyterms."""
    client = _get_client(settings)
    resp = client.speech_to_text.transcribe(
        file=(filename, audio_bytes, mime_type),
        model=settings.sarvam_stt_model,
        mode="codemix",
        language_code="unknown",
        keyterms=MEDICAL_KEYTERMS,
    )
    transcript = (getattr(resp, "transcript", "") or "").strip()
    detected = getattr(resp, "language_code", None) or "hi-IN"
    lang_code = detected if detected in SUPPORTED_LANGS else "hi-IN"
    return transcript, lang_code


async def sarvam_stt(
    audio_bytes: bytes,
    settings: Settings,
    filename: str = "voice.ogg",
    mime_type: str = "audio/ogg",
) -> Tuple[str, str]:
    return await asyncio.to_thread(sarvam_stt_sync, audio_bytes, settings, filename, mime_type)


# ---------- 2. TTS: bulbul:v4-flash (16000 Hz Opus for WhatsApp voice notes) ----------


def sarvam_tts_sync(
    text: str,
    lang_code: str,
    settings: Settings,
    speaker_override: Optional[str] = None,
) -> Optional[bytes]:
    """Synthesizes speech via Sarvam Bulbul v4 Flash at 16 kHz Opus with hard <350-char truncation."""
    if not settings.enable_tts:
        logger.info("ENABLE_TTS is false; skipping Sarvam TTS.")
        return None
    if not settings.sarvam_api_key:
        logger.error("SARVAM_API_KEY is not set; cannot synthesize voice note!")
        return None

    clean_text = clean_spoken_for_tts(text, max_chars=345)
    if not clean_text:
        logger.warning("clean_spoken_for_tts produced empty text from input: %r", (text or "")[:120])
        return None

    target_lang = lang_code if lang_code in SUPPORTED_LANGS else "hi-IN"
    speaker = speaker_override or get_speaker_for_lang(target_lang, settings)
    logger.info(
        "Synthesizing Bulbul TTS: lang=%s speaker=%s chars=%d",
        target_lang,
        speaker,
        len(clean_text),
    )

    client = _get_client(settings)
    try:
        resp = client.text_to_speech.convert(
            text=clean_text,
            language_code=target_lang,
            model=settings.sarvam_tts_model,
            speaker=speaker,
            output_audio_codec="opus",
            speech_sample_rate=16000,
            enable_preprocessing=True,
        )
    except Exception as exc:
        logger.exception(
            "Sarvam Bulbul TTS FAILED (lang=%s speaker=%s chars=%d text=%r): %s",
            target_lang,
            speaker,
            len(clean_text),
            clean_text[:120],
            exc,
        )
        return None

    audios = getattr(resp, "audios", None) or []
    if not audios:
        logger.error("Sarvam Bulbul TTS returned empty audios list (lang=%s speaker=%s)", target_lang, speaker)
        return None
    raw_audio = base64.b64decode(audios[0])
    ogg_bytes = ensure_ogg_opus_mono(raw_audio)
    logger.info(
        "Bulbul TTS succeeded: %d bytes (OggS=%s)",
        len(ogg_bytes),
        ogg_bytes[:4] == b"OggS",
    )
    return ogg_bytes


async def sarvam_tts(
    text: str,
    lang_code: str,
    settings: Settings,
    speaker_override: Optional[str] = None,
) -> Optional[bytes]:
    return await asyncio.to_thread(sarvam_tts_sync, text, lang_code, settings, speaker_override)


def ensure_ogg_opus_mono(audio_bytes: bytes) -> bytes:
    """Ensures audio is wrapped in an OGG/Opus container for WhatsApp inline voice waveform."""
    if audio_bytes[:4] == b"OggS":
        return audio_bytes

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        logger.warning(
            "Audio does not start with OggS magic header and ffmpeg is unavailable; returning raw audio."
        )
        return audio_bytes

    with tempfile.NamedTemporaryFile(suffix=".audio") as src, tempfile.NamedTemporaryFile(
        suffix=".ogg"
    ) as dst:
        src.write(audio_bytes)
        src.flush()
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                src.name,
                "-c:a",
                "libopus",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "24k",
                dst.name,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return Path(dst.name).read_bytes()
