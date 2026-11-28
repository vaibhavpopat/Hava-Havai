from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import BASE_DIR, STATIC_DIR, TEMPLATES_DIR, get_settings
from app.pipeline import run_turn
from app.services.sarvam import detect_script_language, sarvam_stt, sarvam_tts
from app.services.whatsapp import (
    wa_download_media,
    wa_mark_read,
    wa_send_interactive_buttons,
    wa_send_text,
    wa_send_voice_note,
)
from app.storage.card_codec import decode_card_token
from app.storage.sessions import SessionStore

LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / "server.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("havai")

settings = get_settings()
store = SessionStore(settings.sqlite_db_path)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(title="Raahat — Hybrid Sarvam Voice + Gemini Healthcare Navigator")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/health")
def health() -> Dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "brand": "Raahat",
        "stack": "hybrid-sarvam-voice-gemini-llm",
        "sarvam_configured": bool(s.sarvam_api_key),
        "gemini_configured": bool(s.gemini_api_key),
        "whatsapp_configured": bool(s.wa_access_token and s.wa_phone_number_id),
        "tts_enabled": s.enable_tts,
        "models": {
            "stt": s.sarvam_stt_model,
            "tts": s.sarvam_tts_model,
            "parser": s.gemini_parser_model,
            "vision_and_chat": s.gemini_model,
            "fallback": s.gemini_fallback_model,
        },
    }


@app.get("/card/{token:path}", response_class=HTMLResponse)
def view_audit_card(token: str, request: Request) -> HTMLResponse:
    card = decode_card_token(token)
    if card is None:
        card = store.get_audit_card(token)
    if not card:
        raise HTTPException(status_code=404, detail="Audit card not found or invalid link")

    s = get_settings()
    base_url = s.public_base_url or str(request.base_url).rstrip("/")
    og_image_url = f"{base_url}/static/raahat_whatsapp_dp_blue_green.jpg"

    return templates.TemplateResponse(
        request=request,
        name="audit_card.html",
        context={
            "card": card,
            "og_image_url": og_image_url,
            "card_url": f"{base_url}/card/{token}",
        },
    )


@app.get("/webhook")
def verify_webhook(
    mode: str = Query(alias="hub.mode"),
    token: str = Query(alias="hub.verify_token"),
    challenge: str = Query(alias="hub.challenge"),
) -> PlainTextResponse:
    s = get_settings()
    if mode == "subscribe" and token == s.wa_verify_token:
        logger.info("Meta webhook verified successfully.")
        return PlainTextResponse(challenge)
    raise HTTPException(status_code=403, detail="Invalid verify token")


ACK_IMAGE_BY_LANG = {
    "hi-IN": "📄 आपका दस्तावेज़ मिल गया है! हम विवरण पढ़कर जाँच रहे हैं (लगभग 8 सेकंड)...",
    "kn-IN": "📄 ನಿಮ್ಮ ದಾಖಲೆ ಸಿಕ್ಕಿದೆ! ವಿವರಗಳನ್ನು ಓದಿ ಪರಿಶೀಲಿಸುತ್ತಿದ್ದೇವೆ (ಸುಮಾರು 8 ಸೆಕೆಂಡ್)...",
    "gu-IN": "📄 તમારો દસ્તાવેજ મળી ગયો છે! વિગતો વાંચીને તપાસી રહ્યા છીએ (આશરે 8 સેકન્ડ)...",
    "mr-IN": "📄 तुमचे कागदपत्र मिळाले आहे! तपशील वाचून तपासत आहोत (सुमारे 8 सेकंद)...",
    "en-IN": "📄 Got your document! Reading the details (~8 seconds)...",
}

ACK_AUDIO_BY_LANG = {
    "hi-IN": "🎙️ आपका वॉइस नोट सुन रहे हैं (लगभग 8 सेकंड)...",
    "kn-IN": "🎙️ ನಿಮ್ಮ ಧ್ವನಿ ಸಂದೇಶವನ್ನು ಕೇಳುತ್ತಿದ್ದೇವೆ (ಸುಮಾರು 8 ಸೆಕೆಂಡ್)...",
    "gu-IN": "🎙️ તમારો વોઇસ નોટ સાંભળી રહ્યા છીએ (આશરે 8 સેકન્ડ)...",
    "mr-IN": "🎙️ तुमचा व्हॉइस नोट ऐकत आहोत (सुमारे 8 सेकंद)...",
    "en-IN": "🎙️ Listening to your voice note (~8 seconds)...",
}


async def _send_reply_bundle(
    sender: str,
    result: Dict[str, Any],
    *,
    include_voice: bool,
    settings_obj,
) -> None:
    """Delivers optional TTS voice note, main WhatsApp text, and optional Interactive MCQ buttons."""
    if include_voice and result.get("spoken_reply"):
        voice_bytes = await sarvam_tts(result["spoken_reply"], result["lang_code"], settings_obj)
        if voice_bytes:
            await wa_send_voice_note(sender, voice_bytes, settings_obj)

    await wa_send_text(sender, result["whatsapp_text"], settings_obj)

    mcq = result.get("interactive_mcq")
    if mcq and mcq.get("buttons"):
        await wa_send_interactive_buttons(
            sender,
            mcq["prompt"],
            mcq["buttons"],
            settings_obj,
        )


async def process_whatsapp_message(msg: Dict[str, Any]) -> None:
    s = get_settings()
    sender = msg.get("from", "")
    msg_id = msg.get("id", "")
    msg_type = msg.get("type", "")
    logger.info("Processing incoming WhatsApp %s message from %s", msg_type, sender)

    await wa_mark_read(msg_id, s)
    session_lang = store.get_session(sender).get("lang_code", "en-IN")

    try:
        if msg_type == "image":
            caption = (msg["image"].get("caption") or "").strip()
            ack_lang = detect_script_language(caption)
            if ack_lang not in ACK_IMAGE_BY_LANG:
                ack_lang = session_lang
            await wa_send_text(
                sender,
                ACK_IMAGE_BY_LANG.get(ack_lang, ACK_IMAGE_BY_LANG["en-IN"]),
                s,
            )
            img_bytes, mime = await wa_download_media(msg["image"]["id"], s)
            result = run_turn(
                phone=sender,
                user_query=caption,
                lang_code=None,
                store=store,
                settings=s,
                image_bytes=img_bytes,
                image_mime=mime,
            )
            await _send_reply_bundle(sender, result, include_voice=True, settings_obj=s)
            return

        if msg_type == "audio":
            await wa_send_text(
                sender,
                ACK_AUDIO_BY_LANG.get(session_lang, ACK_AUDIO_BY_LANG["en-IN"]),
                s,
            )
            audio_bytes, _ = await wa_download_media(msg["audio"]["id"], s)
            transcript, detected_lang = await sarvam_stt(audio_bytes, s)
            logger.info("Transcribed (%s): %s", detected_lang, transcript[:140])
            if not transcript:
                await wa_send_text(
                    sender,
                    "I couldn't hear that clearly. Please try recording a short voice note again in a quieter place (under 30 seconds).",
                    s,
                )
                return

            result = run_turn(
                phone=sender,
                user_query=transcript,
                lang_code=detected_lang,
                store=store,
                settings=s,
            )
            await _send_reply_bundle(sender, result, include_voice=True, settings_obj=s)
            return

        if msg_type == "text":
            text = (msg["text"].get("body") or "").strip()
            result = run_turn(
                phone=sender,
                user_query=text,
                lang_code=None,
                store=store,
                settings=s,
            )
            await _send_reply_bundle(sender, result, include_voice=False, settings_obj=s)
            return

        if msg_type == "interactive":
            inter = msg.get("interactive") or {}
            reply_obj = inter.get("button_reply") or inter.get("list_reply") or {}
            btn_id = (reply_obj.get("id") or "").strip()
            btn_title = (reply_obj.get("title") or btn_id).strip()
            result = run_turn(
                phone=sender,
                user_query=btn_title,
                lang_code=None,
                store=store,
                settings=s,
                button_id=btn_id,
            )
            await _send_reply_bundle(sender, result, include_voice=False, settings_obj=s)
            return

        await wa_send_text(
            sender,
            "Please send a photo of a prescription or hospital bill, a short voice note (under 30 seconds), or a text question.",
            s,
        )

    except Exception as exc:
        logger.exception("Failed handling WhatsApp message from %s: %s", sender, exc)
        try:
            await wa_send_text(
                sender,
                "Sorry, I hit a temporary snag processing your message. Please try sending it again in a moment.",
                s,
            )
        except Exception:
            logger.exception("Also failed sending plain retry message to %s", sender)


@app.post("/webhook")
async def receive_webhook(request: Request, bg: BackgroundTasks) -> Dict[str, str]:
    body = await request.json()
    for entry in body.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                msg_id = msg.get("id", "")
                if store.mark_message_processed(msg_id):
                    bg.add_task(process_whatsapp_message, msg)
                else:
                    logger.info("Duplicate webhook message_id ignored: %s", msg_id)
    return {"status": "ok"}


@app.post("/api/simulate")
async def simulate_turn(
    phone: str = Form("demo_user_1"),
    text: str = Form(""),
    lang_code: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
) -> JSONResponse:
    """Local simulation endpoint supporting photo + audio/text without hitting WhatsApp Cloud API."""
    s = get_settings()
    img_bytes = await image.read() if image else None
    img_mime = (image.content_type or "image/jpeg") if image else "image/jpeg"

    query = text
    resolved_lang = lang_code
    if audio:
        audio_bytes = await audio.read()
        transcript, detected_lang = await sarvam_stt(
            audio_bytes,
            s,
            filename=audio.filename or "voice.ogg",
            mime_type=audio.content_type or "audio/ogg",
        )
        query = transcript
        resolved_lang = detected_lang

    result = run_turn(
        phone=phone,
        user_query=query,
        lang_code=resolved_lang,
        store=store,
        settings=s,
        image_bytes=img_bytes,
        image_mime=img_mime,
    )
    return JSONResponse(result)
