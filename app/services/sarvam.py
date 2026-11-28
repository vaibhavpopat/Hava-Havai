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
from typing import Any, Dict, List, Optional, Tuple

from sarvamai import SarvamAI

from app.config import Settings
from app.engine.crowdfunding import build_crowdfunding_fallback_draft
from app.engine.guardrails import (
    LANGUAGE_SCRIPT_INSTRUCTIONS,
    SYSTEM_GUARDRAIL,
    detect_medical_advice_request,
)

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
]

# Native medical/conversational Bulbul v4 Flash voices per target language
SPEAKERS_BY_LANG: Dict[str, str] = {
    "hi-IN": "ritu_hi_medical",
    "kn-IN": "chaitra_kn_conversation",
    "gu-IN": "pooja_gu_conversational",
    "mr-IN": "ishita_mr_conversational",
    "en-IN": "ritu_en_medical",
}

VISION_EXTRACTION_PROMPT = """You are reading an Indian medical prescription, diagnostic lab report, discharge summary, or hospital cost quotation photo.
Extract ONLY facts explicitly visible in the image. Do not guess or invent numbers.
Return ONLY valid JSON with these exact keys:
{
  "readable": true,
  "document_type": "prescription | quotation | lab_report | discharge_summary | other",
  "diagnosis_or_procedure": "short plain English procedure/diagnosis name or null",
  "procedures": ["list of procedures/surgeries mentioned, empty if none"],
  "quoted_amount_inr": 280000,
  "medicines": ["list of medicine brand or salt names written"],
  "hospital_or_city": "hospital name and/or city if visible, else null",
  "patient_age": 72,
  "raw_summary_en": "1-2 sentence neutral factual summary of what the document says"
}
If the image is unreadable or not a medical document, set "readable": false and explain briefly in "raw_summary_en".
Use integer for quoted_amount_inr and patient_age when present, or null when absent."""

SLOT_EXTRACT_PROMPT = """Extract any patient profile details explicitly mentioned in the user message below.
Return ONLY valid JSON with keys (use null if not mentioned):
{
  "patient_age": integer_or_null,
  "state": "Karnataka | Maharashtra | Gujarat | Other Indian State name or null",
  "district": "city or district name or null",
  "has_ration_card": true_or_false_or_null,
  "has_ayushman_card": true_or_false_or_null,
  "asking_about_unknown_or_new_policy": true_or_false
}"""


def _get_client(settings: Settings) -> SarvamAI:
    if not settings.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is not configured in .env")
    return SarvamAI(api_subscription_key=settings.sarvam_api_key)


def _safe_json_loads(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    # Fallback: extract outermost JSON object if model wrapped it with text
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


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


# ---------- 2. Vision: gemma4 via Sarvam Token Factory (/v2/chat/completions) ----------


def sarvam_vision_extract(
    img_bytes: bytes,
    mime_type: str,
    settings: Settings,
) -> Dict[str, Any]:
    """Fast synchronous extraction from prescription/quotation photo via Token Factory gemma4."""
    client = _get_client(settings)
    encoded = base64.b64encode(img_bytes).decode("utf-8")
    clean_mime = mime_type or "image/jpeg"

    resp = client.chat.completions_v2(
        model=settings.sarvam_vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_EXTRACTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{clean_mime};base64,{encoded}"},
                    },
                ],
            }
        ],
        temperature=0.1,
        max_tokens=700,
        response_format={"type": "json_object"},
    )
    content = (resp.choices[0].message.content or "").strip()
    return _safe_json_loads(content)


# ---------- 3. Reasoning & Guardrail: sarvam-105b-conversations ----------


def sarvam_extract_slots(user_query: str, settings: Settings) -> Dict[str, Any]:
    """Extracts patient age, state/district, and card status from multilingual user speech."""
    if not user_query or len(user_query.strip()) < 3:
        return {}
    try:
        client = _get_client(settings)
        resp = client.chat.completions(
            model=settings.sarvam_chat_model,
            messages=[
                {"role": "system", "content": SLOT_EXTRACT_PROMPT},
                {"role": "user", "content": user_query},
            ],
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        return _safe_json_loads(resp.choices[0].message.content or "{}")
    except Exception as exc:
        logger.warning("Sarvam slot extraction failed, relying on deterministic heuristics: %s", exc)
        return {}


def sarvam_generate_grounded_reply(
    *,
    user_query: str,
    lang_code: str,
    doc_data: Optional[Dict[str, Any]],
    audit_result: Dict[str, Any],
    eligibility_result: Dict[str, Any],
    history: List[Dict[str, str]],
    live_gov_notes: Optional[Dict[str, Any]],
    crowdfunding_kit: Optional[Dict[str, Any]],
    settings: Settings,
) -> Dict[str, str]:
    """Generates strictly grounded spoken_reply (<500 chars native script) and whatsapp_text."""
    client = _get_client(settings)
    is_med_advice = detect_medical_advice_request(user_query)
    lang_instruction = LANGUAGE_SCRIPT_INSTRUCTIONS.get(
        lang_code, LANGUAGE_SCRIPT_INSTRUCTIONS["hi-IN"]
    )

    verified_facts = {
        "uploaded_document": doc_data,
        "deterministic_cost_audit": audit_result,
        "deterministic_scheme_eligibility": eligibility_result,
        "crowdfunding_kit_generated": bool(crowdfunding_kit),
        "live_gov_search_notes": live_gov_notes,
        "medical_advice_warning_triggered": is_med_advice,
    }

    user_prompt = f"""Target Language Code: {lang_code}
Target Script Rule: {lang_instruction}

Recent Conversation Turns:
{json.dumps(history[-4:], ensure_ascii=False)}

Current User Message:
{user_query}

VERIFIED_FACTS (GROUND TRUTH — NEVER INVENT NUMBERS OR SCHEMES OUTSIDE THIS JSON):
{json.dumps(verified_facts, ensure_ascii=False)}

Instructions:
- If medical_advice_warning_triggered is true, clearly state first that you cannot give medical/dosage advice and only a qualified doctor can decide treatment, then help with plain-language explanation, cost benchmarks, schemes, and doctor questions.
- If uploaded_document has readable=false, politely ask for a clearer, well-lit photo of the prescription or hospital estimate.
- Mention exact verified PM-JAY package ranges or Jan Aushadhi generic prices ONLY when matched in VERIFIED_FACTS.
- If Ayushman Vay Vandana (70+) is matched, highlight warmly that ALL 70+ citizens qualify for ₹5 lakh free cashless cover regardless of income (only Aadhaar eKYC needed).
- Mention 1-2 nearby empanelled hospitals if present in VERIFIED_FACTS.
- Follow the MANDATORY TERMINOLOGY GLOSSARY strictly (especially "ನಗದು ರಹಿತ" for cashless in Kannada — NEVER "ನಗದು" alone).
- Keep "spoken_reply" CONCISE: TARGET 330-380 CHARACTERS (STRICT MAX 400 CHARACTERS), natural to speak aloud (no markdown, no asterisks, no URLs), in the user's native script so the WhatsApp voice note stays well under 512 KB.
- Make "whatsapp_text" crisp and structured with 2-3 specific anti-scam questions to ask the doctor/billing desk and official links (under 1100 characters, in the user's native script).
- Return ONLY valid JSON with keys "spoken_reply" and "whatsapp_text"."""

    resp = client.chat.completions(
        model=settings.sarvam_chat_model,
        messages=[
            {"role": "system", "content": SYSTEM_GUARDRAIL},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.25,
        max_tokens=900,
        response_format={"type": "json_object"},
    )
    raw = (resp.choices[0].message.content or "").strip()

    try:
        parsed = _safe_json_loads(raw)
        spoken = _clean_spoken_for_tts(parsed.get("spoken_reply") or "", max_chars=400)
        wa_text = (parsed.get("whatsapp_text") or spoken).strip()
        if not spoken:
            spoken = _clean_spoken_for_tts(wa_text, max_chars=400)
        return {"spoken_reply": spoken, "whatsapp_text": wa_text}
    except Exception:
        logger.warning("sarvam-105b-conversations returned non-JSON; applying clean fallback split.")
        spoken = _clean_spoken_for_tts(raw, max_chars=400)
        return {"spoken_reply": spoken, "whatsapp_text": raw}


def _clean_spoken_for_tts(text: str, max_chars: int = 400) -> str:
    """Strips markdown/URLs and enforces crisp <500 char voice playback without cutting mid-sentence."""
    cleaned = re.sub(r"https?://\S+", "", text or "")
    cleaned = re.sub(r"[*_`#•]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars]
    # Try ending on a sentence boundary (., ?, !, or Devanagari danda ।)
    for sep in ("।", ".", "?", "!"):
        idx = clipped.rfind(sep)
        if idx >= max_chars // 2:
            return clipped[: idx + 1].strip()
    return clipped.rsplit(" ", 1)[0].strip()


def sarvam_generate_crowdfunding_kit(
    *,
    user_story: str,
    doc_data: Optional[Dict[str, Any]],
    slots: Dict[str, Any],
    audit_result: Dict[str, Any],
    settings: Settings,
) -> Dict[str, Any]:
    """Generates a verified-facts English Milaap/Ketto fundraiser kit via sarvam-105b-conversations."""
    fallback = build_crowdfunding_fallback_draft(doc_data, slots, audit_result)
    try:
        client = _get_client(settings)
        prompt = f"""Turn this Indian family's spoken medical situation and verified document details into a compassionate, transparent, factual English crowdfunding draft ready for Milaap, Ketto, or ImpactGuru.
Do NOT invent patient names or fake facts—use placeholders like [Patient Name] where unknown.
Return ONLY valid JSON:
{{
  "campaign_title": "Compelling 8-12 word English headline",
  "english_story": "Empathetic 120-160 word English fundraiser story clearly stating the diagnosis/procedure, estimated cost, hospital/city, and why public support is needed.",
  "whatsapp_share_text": "Short, heartfelt WhatsApp forward message (< 350 chars) with [Campaign Link] placeholder."
}}

Family's Spoken Context: {user_story}
Document Data: {json.dumps(doc_data, ensure_ascii=False)}
Profile Slots: {json.dumps(slots, ensure_ascii=False)}
Cost Audit: {json.dumps({"procedure": (audit_result.get("matched_procedure") or {}).get("name"), "quoted_amount_inr": audit_result.get("quoted_amount_inr")}, ensure_ascii=False)}"""

        resp = client.chat.completions(
            model=settings.sarvam_chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.35,
            max_tokens=500,
            response_format={"type": "json_object"},
        )
        parsed = _safe_json_loads(resp.choices[0].message.content or "{}")
        return {
            **fallback,
            "campaign_title": parsed.get("campaign_title") or fallback["campaign_title"],
            "english_story": parsed.get("english_story") or fallback["english_story"],
            "whatsapp_share_text": parsed.get("whatsapp_share_text") or fallback["whatsapp_share_text"],
        }
    except Exception as exc:
        logger.warning("Sarvam crowdfunding draft failed; using deterministic template: %s", exc)
        return fallback


# ---------- 4. TTS: bulbul:v4-flash (16000 Hz Opus for WhatsApp voice notes) ----------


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
    speaker = (
        speaker_override
        or settings.sarvam_tts_speaker
        or SPEAKERS_BY_LANG.get(target_lang, "ritu_hi_medical")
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
