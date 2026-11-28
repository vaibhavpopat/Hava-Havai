"""Sarvam AI Indic Voice Service (Hybrid Architecture: strictly STT + TTS).

- STT: saaras:v4 (mode='codemix', language_code='unknown', medical/scheme keyterms)
- TTS: bulbul:v4-flash (16000 Hz opus, per-turn native speaker selection)
"""
from __future__ import annotations

import asyncio
import base64
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sarvamai import SarvamAI

from app.config import Settings

logger = logging.getLogger(__name__)

SUPPORTED_LANGS = {"hi-IN", "kn-IN", "gu-IN", "mr-IN", "en-IN"}

# Up to 50 medical & Indian govt health scheme keyterms (saaras:v4)
MEDICAL_KEYTERMS: List[str] = [
    "Ayushman Bharat",
    "PM-JAY",
    "Ayushman Vay Vandana",
    "MJPJAY",
    "AB-ArK",
    "PMJAY-MA",
    "Yeshasvini",
    "Jan Aushadhi",
    "Rashtriya Arogya Nidhi",
    "Angioplasty",
    "PTCA",
    "Angiography",
    "Stent",
    "CABG",
    "Bypass",
    "Dialysis",
    "Cataract",
    "Chemotherapy",
    "Radiotherapy",
    "Atorva",
    "Clopilet",
    "Ecosprin",
    "Telma",
    "Milaap",
    "Ketto",
    "ImpactGuru",
    "Hubli",
    "Bengaluru",
    "Ahmedabad",
    "Pune",
    "Mumbai",
    "Nagpur",
]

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

# Distinct Marathi words & character ('ळ') to disambiguate Marathi from Hindi in Devanagari
MARATHI_MARKERS = (
    "ळ",
    "आहे",
    "आहेत",
    "नाही",
    "माझे",
    "माझ्या",
    "तुमचे",
    "आमचे",
    "मध्ये",
    "साठी",
    "सांगितला",
    "सांगितले",
    "बरोबर",
    "आजी",
    "वडील",
    "मिळेल",
    "येईल",
    "काय",
    "कुठे",
    "रुग्णालय",
    "वर्षांचे",
    "वर्षांची",
    "खर्च",
    "आम्ही",
    "पुण्यात",
    "नागपूरमध्ये",
)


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


def detect_script_language(text: str) -> Optional[str]:
    """Fast deterministic Unicode script detection for text, captions, and button payloads."""
    if not text or not text.strip():
        return None
    kn_count = sum(1 for ch in text if "\u0C80" <= ch <= "\u0CFF")
    gu_count = sum(1 for ch in text if "\u0A80" <= ch <= "\u0AFF")
    deva_count = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")

    if kn_count >= 2 and kn_count >= gu_count and kn_count >= deva_count:
        return "kn-IN"
    if gu_count >= 2 and gu_count >= kn_count and gu_count >= deva_count:
        return "gu-IN"
    if deva_count >= 2:
        if "ळ" in text or sum(1 for m in MARATHI_MARKERS if m in text) >= 1:
            return "mr-IN"
        return "deva-ambiguous"
    return None


def clean_spoken_for_tts(text: str, max_chars: int = 400) -> str:
    """Strips markdown/URLs and enforces crisp <400 char TTS playback without cutting mid-sentence."""
    cleaned = re.sub(r"https?://\S+", "", text or "")
    cleaned = re.sub(r"[*_`#•]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars]
    for sep in ("।", ".", "?", "!"):
        idx = clipped.rfind(sep)
        if idx >= max_chars // 2:
            return clipped[: idx + 1].strip()
    return clipped.rsplit(" ", 1)[0].strip()


# ---------- 1. STT: saaras:v4 (codemix + auto language detect + medical keyterms) ----------


def sarvam_stt_sync(
    audio_bytes: bytes,
    settings: Settings,
    filename: str = "voice.ogg",
    mime_type: str = "audio/ogg",
) -> Tuple[str, str]:
    """Transcribes audio via Sarvam Saaras v4 in codemix mode with medical/scheme keyterms."""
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
    """Synthesizes speech via Sarvam Bulbul v4 Flash at 16 kHz Opus."""
    if not settings.enable_tts:
        logger.info("ENABLE_TTS is false; skipping Sarvam TTS to save credits.")
        return None
    if not settings.sarvam_api_key:
        logger.warning("SARVAM_API_KEY not set; skipping TTS.")
        return None

    clean_text = (text or "").strip()[:2400]
    if not clean_text:
        return None

    target_lang = lang_code if lang_code in SUPPORTED_LANGS else "hi-IN"
    speaker = speaker_override or get_speaker_for_lang(target_lang, settings)
    logger.info("Synthesizing Bulbul TTS: lang=%s speaker=%s chars=%d", target_lang, speaker, len(clean_text))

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
        if "402" in str(exc):
            logger.warning("Sarvam credits exhausted (402). Falling back to text reply.")
            return None
        raise

    audios = getattr(resp, "audios", None) or []
    if not audios:
        return None
    raw_audio = base64.b64decode(audios[0])
    return ensure_ogg_opus_mono(raw_audio)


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
