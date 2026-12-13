"""Sarvam AI Indic Voice Service (Hybrid Architecture: strictly STT + TTS).

- STT: saaras:v4 (mode='codemix', language_code='unknown', dynamic keyterms from data/*.json)
- TTS: bulbul:v4-flash (16000 Hz opus, per-turn native speaker selection)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sarvamai import SarvamAI

from app.config import DATA_DIR, Settings

logger = logging.getLogger(__name__)

# All 23 Sarvam Saaras v4 languages (all 22 Scheduled Indian Languages + English)
SUPPORTED_LANGS = {
    "en-IN", "hi-IN", "mr-IN", "kn-IN", "gu-IN",
    "ta-IN", "te-IN", "bn-IN", "ml-IN", "pa-IN", "od-IN",
    "as-IN", "ur-IN", "ne-IN", "kok-IN", "ks-IN", "sd-IN",
    "sa-IN", "sat-IN", "mni-IN", "brx-IN", "mai-IN", "doi-IN",
}

# 11 languages supported by Sarvam Bulbul TTS (5 tuned v4-flash personas + 6 v3 voices)
TTS_V4_FLASH_LANGS = {"hi-IN", "kn-IN", "gu-IN", "mr-IN", "en-IN"}
TTS_V3_LANGS = {"ta-IN", "te-IN", "bn-IN", "ml-IN", "pa-IN", "od-IN"}
TTS_SUPPORTED_LANGS = TTS_V4_FLASH_LANGS | TTS_V3_LANGS
SARVAM_MAX_KEYTERMS = 50
TTS_CACHE_DIR: Path = DATA_DIR / "tts_cache"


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

# Native medical/conversational Bulbul voices per target language
SPEAKERS_BY_LANG: Dict[str, str] = {
    "hi-IN": "ritu_hi_medical",
    "kn-IN": "chaitra_kn_conversation",
    "gu-IN": "pooja_gu_conversational",
    "mr-IN": "ishita_mr_conversational",
    "en-IN": "ritu_en_medical",
    # Bulbul v3 verified speakers for the 6 additional TTS languages
    "ta-IN": "priya",
    "te-IN": "priya",
    "bn-IN": "priya",
    "ml-IN": "priya",
    "pa-IN": "priya",
    "od-IN": "priya",
}

LANGUAGE_DISPLAY_NAMES: Dict[str, str] = {
    "en-IN": "Indian English (Latin script ONLY)",
    "hi-IN": "Hindi (Devanagari script — हिंदी)",
    "mr-IN": "Marathi (Devanagari script — मराठी)",
    "kn-IN": "Kannada (Kannada script — ಕನ್ನಡ)",
    "gu-IN": "Gujarati (Gujarati script — ગુજરાતી)",
    "ta-IN": "Tamil (Tamil script — தமிழ்)",
    "te-IN": "Telugu (Telugu script — తెలుగు)",
    "bn-IN": "Bengali (Bengali script — বাংলা)",
    "ml-IN": "Malayalam (Malayalam script — മലയാളം)",
    "pa-IN": "Punjabi (Gurmukhi script — ਪੰਜਾਬੀ)",
    "od-IN": "Odia (Odia script — ଓଡ଼ିଆ)",
    "as-IN": "Assamese (Assamese script — অসমীয়া)",
    "ur-IN": "Urdu (Urdu script — اردو)",
    "ne-IN": "Nepali (Devanagari script — नेपाली)",
    "kok-IN": "Konkani (Devanagari script — कोंकणी)",
    "ks-IN": "Kashmiri (کٲشُر / Devanagari)",
    "sd-IN": "Sindhi (सिंधी / سنڌي)",
    "sa-IN": "Sanskrit (Devanagari script — संस्कृतम्)",
    "sat-IN": "Santali (Ol Chiki / Devanagari — ᱥᱟᱱᱛᱟᱲᱤ)",
    "mni-IN": "Manipuri (Meitei Mayek / Bengali — মৈতৈলোন্)",
    "brx-IN": "Bodo (Devanagari script — बड़ो)",
    "mai-IN": "Maithili (Devanagari script — मैथिली)",
    "doi-IN": "Dogri (Devanagari script — डोगरी)",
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


RAAHAT_EN_PHONETIC: str = "राहत"

_RAAHAT_BRAND_RE = re.compile(
    r"(?:\b(?:raahat|rahat)\b|(?:ರಾ|रा|રા)a?hat\b)",
    flags=re.IGNORECASE,
)

_RAAHAT_PHONETIC_BY_LANG: Dict[str, str] = {
    "hi-IN": "राहत",
    "mr-IN": "राहत",
    "kn-IN": "ರಾಹತ್",
    "gu-IN": "રાહત",
    "ta-IN": "ராஹத்",
    "te-IN": "రాహత్",
    "bn-IN": "রাহত",
    "ml-IN": "റാഹത്",
    "pa-IN": "ਰਾਹਤ",
    "od-IN": "ରାହତ",
}


def normalize_raahat_pronunciation(text: str, lang_code: Optional[str]) -> str:
    """Normalizes Latin 'Raahat'/'Rahat' to native script or English phonetic spelling for Bulbul TTS."""
    if not text or not lang_code:
        return text
    if lang_code == "en-IN":
        replacement = RAAHAT_EN_PHONETIC
    else:
        replacement = _RAAHAT_PHONETIC_BY_LANG.get(lang_code)
    if not replacement:
        return text
    return _RAAHAT_BRAND_RE.sub(replacement, text)


def clean_spoken_for_tts(
    text: str,
    lang_code: Optional[str] = None,
    max_chars: int = 345,
) -> str:
    """Strips URLs/markdown/emojis, normalizes 'Raahat' pronunciation for Bulbul TTS, and hard-truncates <350 chars."""
    cleaned = re.sub(r"https?://\S+", "", text or "")
    cleaned = EMOJI_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[*_`#•\-–—|>\[\]()]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if lang_code:
        cleaned = normalize_raahat_pronunciation(cleaned, lang_code)
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars]
    for sep in ("।", ".", "?", "!"):
        idx = clipped.rfind(sep)
        if idx >= max_chars // 2:
            return clipped[: idx + 1].strip()
    return clipped.rsplit(" ", 1)[0].strip()


# ---------- 0. Quota Error Detection & Persistent TTS Cache Helpers ----------


def is_quota_402_error(exc: BaseException) -> bool:
    """Detects Sarvam HTTP 402 / insufficient_quota_error across SDK and httpx exceptions."""
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    if status == 402:
        return True
    msg = f"{exc} {getattr(exc, 'body', '')}".lower()
    return any(
        tok in msg
        for tok in (
            "402",
            "insufficient_quota",
            "insufficient quota",
            "payment required",
            "out of credits",
            "quota exceeded",
        )
    )


def build_tts_cache_key(
    clean_text: str,
    lang_code: str,
    speaker: str,
    model: str,
) -> str:
    """Deterministic SHA-256 cache key for (cleaned_text, lang_code, speaker, model)."""
    canonical = json.dumps(
        [clean_text, lang_code, speaker, model],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------- 1. STT: saaras:v4 (codemix + auto language detect + Gemini 402 fallback) ----------


def _wav_duration_seconds(audio_bytes: bytes) -> Optional[float]:
    """Reads duration from a WAV header in <0.1ms (returns None for non-WAV formats)."""
    if len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        return None
    try:
        import io
        import wave

        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            rate = wf.getframerate()
            if rate > 0:
                return wf.getnframes() / float(rate)
    except Exception:
        return None
    return None


def sarvam_stt_sync(
    audio_bytes: bytes,
    settings: Settings,
    filename: str = "voice.ogg",
    mime_type: str = "audio/ogg",
) -> Tuple[str, str]:
    """Transcribes audio via Sarvam Saaras v4 in codemix mode with dynamic medical/scheme keyterms.
    Seamlessly falls back to Gemini audio transcription when:
      - Audio exceeds Sarvam's 30-second REST STT cap (>29.5s WAV pre-check or HTTP 400 duration error)
      - Sarvam returns HTTP 402 / quota error, 413, or any transient API error
      - SARVAM_API_KEY is not configured
    """
    if not audio_bytes:
        return "", "hi-IN"

    clean_mime = (mime_type or "audio/ogg").split(";", 1)[0].strip().lower() or "audio/ogg"

    def _fallback_to_gemini(reason: str) -> Tuple[str, str]:
        logger.warning(
            "Sarvam STT unavailable (%s); falling back to Gemini audio transcription (%s).",
            reason,
            settings.gemini_parser_model,
        )
        if not settings.gemini_api_key:
            logger.error("GEMINI_API_KEY is missing; cannot run STT fallback.")
            return "", "hi-IN"
        from app.services.llm_gemini import transcribe_audio_gemini

        return transcribe_audio_gemini(audio_bytes, settings, mime_type=clean_mime)

    if not settings.sarvam_api_key:
        return _fallback_to_gemini("SARVAM_API_KEY not configured")

    # Fast pre-check: skip doomed Sarvam REST 400 round-trip when WAV header already exceeds 29.5s
    wav_dur = _wav_duration_seconds(audio_bytes)
    if wav_dur is not None and wav_dur > 29.5:
        return _fallback_to_gemini(f"audio duration {wav_dur:.1f}s exceeds Sarvam 30s REST cap")

    client = _get_client(settings)
    try:
        resp = client.speech_to_text.transcribe(
            file=(filename, audio_bytes, clean_mime),
            model=settings.sarvam_stt_model,
            mode="codemix",
            language_code="unknown",
            keyterms=MEDICAL_KEYTERMS,
        )
    except Exception as exc:
        if is_quota_402_error(exc):
            return _fallback_to_gemini(f"HTTP 402 / quota error: {exc}")
        if settings.gemini_api_key:
            return _fallback_to_gemini(f"Sarvam STT error ({type(exc).__name__}): {str(exc)[:180]}")
        raise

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


# ---------- 2. TTS: bulbul:v4-flash (16000 Hz Opus + persistent SHA-256 disk cache + 402 fallback) ----------


def sarvam_tts_sync(
    text: str,
    lang_code: str,
    settings: Settings,
    speaker_override: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> Optional[bytes]:
    """Synthesizes speech via Sarvam Bulbul v4 Flash at 16 kHz Opus with hard <350-char truncation.
    Checks persistent SHA-256 disk cache first (zero credit cost, <10ms latency on repeats) and
    degrades cleanly to None on HTTP 402 quota exhaustion so WhatsApp text/buttons still deliver.
    """
    if not settings.enable_tts:
        logger.info("ENABLE_TTS is false; skipping Sarvam TTS.")
        return None

    target_lang = lang_code if lang_code in SUPPORTED_LANGS else "hi-IN"
    if target_lang not in TTS_SUPPORTED_LANGS:
        logger.info(
            "Language %s is supported for STT + native text reply (23-language set) but has no Bulbul TTS voice yet; delivering text-only.",
            target_lang,
        )
        return None
    clean_text = clean_spoken_for_tts(text, lang_code=target_lang, max_chars=345)
    if not clean_text:
        logger.warning("clean_spoken_for_tts produced empty text from input: %r", (text or "")[:120])
        return None

    speaker = speaker_override or get_speaker_for_lang(target_lang, settings)
    model = "bulbul:v3" if target_lang in TTS_V3_LANGS else settings.sarvam_tts_model
    cache_root = cache_dir if cache_dir is not None else TTS_CACHE_DIR
    cache_key = build_tts_cache_key(clean_text, target_lang, speaker, model)
    cache_path = cache_root / f"{cache_key}.ogg"

    # 1. Persistent local cache check (zero API cost, <10ms return)
    try:
        if cache_path.is_file() and cache_path.stat().st_size > 0:
            cached = cache_path.read_bytes()
            logger.info(
                "Bulbul TTS cache HIT (key=%s lang=%s speaker=%s bytes=%d)",
                cache_key[:12],
                target_lang,
                speaker,
                len(cached),
            )
            return cached
    except OSError as exc:
        logger.warning("Failed reading TTS cache file %s: %s", cache_path, exc)

    if not settings.sarvam_api_key:
        logger.warning("SARVAM_API_KEY is not set; skipping TTS and degrading to text-only reply.")
        return None

    logger.info(
        "Synthesizing Bulbul TTS: lang=%s speaker=%s chars=%d cache_key=%s",
        target_lang,
        speaker,
        len(clean_text),
        cache_key[:12],
    )

    client = _get_client(settings)
    try:
        resp = client.text_to_speech.convert(
            text=clean_text,
            language_code=target_lang,
            model=model,
            speaker=speaker,
            output_audio_codec="opus",
            speech_sample_rate=16000,
            enable_preprocessing=True,
        )
    except Exception as exc:
        if is_quota_402_error(exc):
            logger.warning(
                "Sarvam Bulbul TTS quota exhausted (HTTP 402 / insufficient_quota_error) "
                "(lang=%s speaker=%s chars=%d); returning None so WhatsApp text & buttons still send: %s",
                target_lang,
                speaker,
                len(clean_text),
                exc,
            )
            return None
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

    # 2. Persist atomically into local TTS cache for zero-cost future replays
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_root / f".{cache_key}.{os.getpid()}.tmp"
        tmp_path.write_bytes(ogg_bytes)
        os.replace(tmp_path, cache_path)
    except OSError as exc:
        logger.warning("Failed writing TTS cache file %s: %s", cache_path, exc)

    logger.info(
        "Bulbul TTS succeeded: %d bytes (OggS=%s, cached=%s)",
        len(ogg_bytes),
        ogg_bytes[:4] == b"OggS",
        cache_key[:12],
    )
    return ogg_bytes


async def sarvam_tts(
    text: str,
    lang_code: str,
    settings: Settings,
    speaker_override: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> Optional[bytes]:
    return await asyncio.to_thread(
        sarvam_tts_sync,
        text,
        lang_code,
        settings,
        speaker_override,
        cache_dir,
    )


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


def convert_browser_audio_to_16k_mono(
    audio_bytes: bytes,
    filename: str = "recording.webm",
    mime_type: str = "audio/webm",
) -> Tuple[bytes, str, str]:
    """Converts browser MediaRecorder uploads (webm/mp4/ogg/wav) to 16 kHz mono WAV via ffmpeg
    for reliable Sarvam Saaras v4 transcription. Gracefully returns original bytes if ffmpeg is absent.
    """
    if not audio_bytes:
        return audio_bytes, filename, mime_type

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        logger.info("ffmpeg not found locally; passing browser audio (%s) directly to STT.", mime_type)
        return audio_bytes, filename, mime_type

    ext = Path(filename or "recording.webm").suffix or ".webm"
    try:
        with tempfile.NamedTemporaryFile(suffix=ext) as src, tempfile.NamedTemporaryFile(
            suffix=".wav"
        ) as dst:
            src.write(audio_bytes)
            src.flush()
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    src.name,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    dst.name,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
            converted = Path(dst.name).read_bytes()
            if converted:
                return converted, "recording.wav", "audio/wav"
    except Exception as exc:
        logger.warning("ffmpeg browser audio conversion failed (falling back to original bytes): %s", exc)
    return audio_bytes, filename, mime_type
