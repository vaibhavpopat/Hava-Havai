from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.templating import Jinja2Templates

from app.config import BASE_DIR, TEMPLATES_DIR, get_settings
from app.pipeline import run_turn
from app.services.sarvam import sarvam_stt, sarvam_tts
from app.services.whatsapp import wa_download_media, wa_mark_read, wa_send_text, wa_send_voice_note
from app.storage.sessions import SessionStore

LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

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

app = FastAPI(title="Swasthya Saathi (Havai) — All-Sarvam WhatsApp Healthcare Navigator")


@app.get("/health")
def health() -> Dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "stack": "all-sarvam",
        "sarvam_configured": bool(s.sarvam_api_key),
        "whatsapp_configured": bool(s.wa_access_token and s.wa_phone_number_id),
        "tts_enabled": s.enable_tts,
        "models": {
            "stt": s.sarvam_stt_model,
            "vision": s.sarvam_vision_model,
            "chat": s.sarvam_chat_model,
            "tts": s.sarvam_tts_model,
        },
    }


@app.get("/card/{token}", response_class=HTMLResponse)
def view_audit_card(token: str, request: Request) -> HTMLResponse:
    card = store.get_audit_card(token)
    if not card:
        raise HTTPException(status_code=404, detail="Audit card not found")
    return templates.TemplateResponse(
        request=request,
        name="audit_card.html",
        context={"card": card},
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
    "hi-IN": "📄 आपका दस्तावेज़ मिल गया है! हम विवरण पढ़कर सरकारी दरें और योजनाएँ जाँच रहे हैं (लगभग 8 सेकंड)...",
    "kn-IN": "📄 ನಿಮ್ಮ ದಾಖಲೆ ಸಿಕ್ಕಿದೆ! ವಿವರಗಳನ್ನು ಓದಿ ಸರ್ಕಾರಿ ದರಗಳು ಮತ್ತು ಯೋಜನೆಗಳನ್ನು ಪರಿಶೀಲಿಸುತ್ತಿದ್ದೇವೆ (ಸುಮಾರು 8 ಸೆಕೆಂಡ್)...",
    "gu-IN": "📄 તમારો દસ્તાવેજ મળી ગયો છે! વિગતો વાંચીને સરકારી દરો અને યોજનાઓ તપાસી રહ્યા છીએ (આશરે 8 સેકન્ડ)...",
    "mr-IN": "📄 तुमचे कागदपत्र मिळाले आहे! तपशील वाचून सरकारी दर आणि योजना तपासत आहोत (सुमारे 8 सेकंद)...",
    "en-IN": "📄 Got your document! Reading the details and checking government rates & schemes (~8 seconds)...",
}

ACK_AUDIO_BY_LANG = {
    "hi-IN": "🎙️ आपका वॉइस नोट सुनकर सरकारी दरें और योजनाएँ जाँच रहे हैं (लगभग 8 सेकंड)...",
    "kn-IN": "🎙️ ನಿಮ್ಮ ಧ್ವನಿ ಸಂದೇಶವನ್ನು ಕೇಳಿ ಸರ್ಕಾರಿ ದರಗಳು ಮತ್ತು ಯೋಜನೆಗಳನ್ನು ಪರಿಶೀಲಿಸುತ್ತಿದ್ದೇವೆ (ಸುಮಾರು 8 ಸೆಕೆಂಡ್)...",
    "gu-IN": "🎙️ તમારો વોઇસ નોટ સાંભળીને સરકારી દરો અને યોજનાઓ તપાસી રહ્યા છીએ (આશરે 8 સેકન્ડ)...",
    "mr-IN": "🎙️ तुमचा व्हॉइस नोट ऐकून सरकारी दर आणि योजना तपासत आहोत (सुमारे 8 सेकंद)...",
    "en-IN": "🎙️ Listening to your voice note and checking verified rates & schemes (~8 seconds)...",
}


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
            await wa_send_text(
                sender,
                ACK_IMAGE_BY_LANG.get(session_lang, ACK_IMAGE_BY_LANG["en-IN"]),
                s,
            )
            img_bytes, mime = await wa_download_media(msg["image"]["id"], s)
            caption = (msg["image"].get("caption") or "").strip()
            result = run_turn(
                phone=sender,
                user_query=caption,
                lang_code=None,
                store=store,
                settings=s,
                image_bytes=img_bytes,
                image_mime=mime,
            )
            voice_bytes = await sarvam_tts(result["spoken_reply"], result["lang_code"], s)
            if voice_bytes:
                await wa_send_voice_note(sender, voice_bytes, s)
            await wa_send_text(sender, result["whatsapp_text"], s)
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
                    "I couldn't clearly hear that voice note. Please try recording again in a quieter place (under 30 seconds).",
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
            voice_bytes = await sarvam_tts(result["spoken_reply"], result["lang_code"], s)
            if voice_bytes:
                await wa_send_voice_note(sender, voice_bytes, s)
            await wa_send_text(sender, result["whatsapp_text"], s)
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
            await wa_send_text(sender, result["whatsapp_text"], s)
            return

        await wa_send_text(
            sender,
            "Please send a photo of a prescription/hospital quote, a voice note (under 30 seconds), or a text question in Hindi, Kannada, Gujarati, Marathi, or English.",
            s,
        )

    except Exception as exc:
        logger.exception("Failed handling WhatsApp message from %s: %s", sender, exc)
        try:
            await wa_send_text(
                sender,
                "Sorry, I ran into a temporary issue processing that. Please try sending a clearer photo or a shorter voice note (under 30 seconds).",
                s,
            )
        except Exception:
            logger.exception("Also failed sending error fallback to %s", sender)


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
