from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import BASE_DIR, STATIC_DIR, TEMPLATES_DIR, get_settings
from app.engine.ui_copy import get_fallback_text
from app.pipeline import run_turn
from app.services.sarvam import sarvam_stt, sarvam_tts
from app.services.whatsapp import (
    wa_download_media,
    wa_mark_read_and_typing,
    wa_send_interactive_buttons,
    wa_send_text,
    wa_send_voice_note,
)
from app.storage.card_codec import (
    build_share_wa_url,
    decode_card_token,
    enrich_card_for_display,
)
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


def _session_lang_or_default(sender: str, fallback: str = "en-IN") -> str:
    try:
        sess = store.get_session(sender)
        return sess.get("lang") or sess.get("lang_code") or fallback
    except Exception:
        return fallback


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

    card = enrich_card_for_display(card)
    s = get_settings()
    base_url = s.public_base_url or str(request.base_url).rstrip("/")
    og_image_url = f"{base_url}/static/raahat_whatsapp_dp_blue_green.jpg"
    full_card_url = f"{base_url}/card/{token}"
    share_wa_url = build_share_wa_url(card, full_card_url)

    return templates.TemplateResponse(
        request=request,
        name="audit_card.html",
        context={
            "card": card,
            "card_token": token,
            "og_image_url": og_image_url,
            "card_url": full_card_url,
            "share_wa_url": share_wa_url,
        },
    )


@app.post("/feedback")
async def submit_feedback(request: Request) -> JSONResponse:
    """Stores user reports of outdated hospital empanelment, rates, or scheme rules in SQLite."""
    content_type = (request.headers.get("content-type") or "").lower()
    data: Dict[str, Any] = {}
    if "application/json" in content_type:
        try:
            body = await request.json()
            if isinstance(body, dict):
                data = body
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON feedback payload")
    else:
        form = await request.form()
        data = dict(form)

    category = str(data.get("category") or "outdated_info").strip()
    card_token = str(data.get("card_token") or "").strip() or None
    entity_name = str(data.get("entity_name") or "").strip() or None
    details = str(data.get("details") or "").strip() or None

    feedback_id = store.save_feedback(
        category=category,
        card_token=card_token,
        entity_name=entity_name,
        details=details,
    )
    logger.info("Saved user feedback id=%s category=%s entity=%s", feedback_id, category, entity_name)
    return JSONResponse(
        {
            "status": "ok",
            "id": feedback_id,
            "message": "Thank you! Your report has been saved for verification.",
        }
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


async def _send_reply_bundle(
    sender: str,
    result: Dict[str, Any],
    *,
    settings_obj,
) -> None:
    """Delivers Bulbul voice note on EVERY turn + crisp WhatsApp text / Interactive MCQ buttons."""
    voice_text = result.get("voice_script") or result.get("spoken_reply") or ""
    if voice_text:
        try:
            voice_bytes = await sarvam_tts(voice_text, result["lang_code"], settings_obj)
            if voice_bytes:
                await wa_send_voice_note(sender, voice_bytes, settings_obj)
            else:
                logger.error(
                    "Voice note was NOT sent for %s (stage=%s lang=%s): sarvam_tts returned None",
                    sender,
                    result.get("stage"),
                    result.get("lang_code"),
                )
        except Exception as exc:
            logger.exception(
                "Voice note synthesis/upload FAILED for %s (stage=%s lang=%s): %s",
                sender,
                result.get("stage"),
                result.get("lang_code"),
                exc,
            )

    mcq = result.get("interactive_mcq")
    wa_text = result["whatsapp_text"]

    # During INTAKE (no card URL, short question), send a single clean interactive bubble with buttons
    if mcq and mcq.get("buttons") and mcq.get("embed_body") and len(wa_text) <= 950:
        await wa_send_interactive_buttons(
            sender,
            wa_text,
            mcq["buttons"],
            settings_obj,
        )
        return

    await wa_send_text(sender, wa_text, settings_obj)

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

    # Language-neutral native blue ticks + 'typing...' indicator (no interim status text)
    if msg_id:
        await wa_mark_read_and_typing(msg_id, s)

    try:
        if msg_type == "image":
            caption = (msg["image"].get("caption") or "").strip()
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
            await _send_reply_bundle(sender, result, settings_obj=s)
            return

        if msg_type == "audio":
            audio_bytes, _ = await wa_download_media(msg["audio"]["id"], s)
            transcript, detected_lang = await sarvam_stt(audio_bytes, s)
            logger.info("Transcribed (%s): %s", detected_lang, transcript[:140])
            if not transcript:
                fallback_lang = detected_lang or _session_lang_or_default(sender)
                await wa_send_text(
                    sender,
                    get_fallback_text("stt_empty", fallback_lang),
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
            await _send_reply_bundle(sender, result, settings_obj=s)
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
            await _send_reply_bundle(sender, result, settings_obj=s)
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
            await _send_reply_bundle(sender, result, settings_obj=s)
            return

        await wa_send_text(
            sender,
            get_fallback_text("unsupported_media", _session_lang_or_default(sender)),
            s,
        )

    except Exception as exc:
        logger.exception("Failed handling WhatsApp message from %s: %s", sender, exc)
        try:
            await wa_send_text(
                sender,
                get_fallback_text("temporary_error", _session_lang_or_default(sender)),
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
