from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import functools
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import BASE_DIR, STATIC_DIR, TEMPLATES_DIR, get_settings
from app.engine.kb_summary import get_kb_summary, run_offline_audit
from app.engine.ui_copy import get_card_ui, get_fallback_text
from app.pipeline import build_welcome_turn, run_turn
from app.services.llm_gemini import format_whatsapp_reply
from app.services.sarvam import (
    convert_browser_audio_to_16k_mono,
    sarvam_stt,
    sarvam_tts,
)
from app.services.whatsapp import (
    wa_download_media,
    wa_mark_read_and_typing,
    wa_send_cta_url,
    wa_send_interactive_buttons,
    wa_send_location_request,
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
STATIC_DIR.mkdir(parents=True, exist_ok=True)

_log_handlers: List[logging.Handler] = [logging.StreamHandler()]
try:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    _log_handlers.append(logging.FileHandler(LOGS_DIR / "server.log", encoding="utf-8"))
except OSError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=_log_handlers,
)
logger = logging.getLogger("havai")

settings = get_settings()
store = SessionStore(settings.sqlite_db_path)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(title="Raahat — Hybrid Sarvam Voice + Gemini Healthcare Navigator")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

WEB_STUDIO_KEY_MISSING_MSG = (
    "Live multilingual voice & AI require GEMINI_API_KEY and SARVAM_API_KEY in .env "
    "— try the live hosted app on Railway or use the zero-key Offline Auditor below."
)


def _session_lang_or_default(sender: str, fallback: str = "en-IN") -> str:
    try:
        sess = store.get_session(sender)
        return sess.get("lang") or sess.get("lang_code") or fallback
    except Exception:
        return fallback


def _resolve_qr_context(*, allow_generate: bool = True) -> Dict[str, Any]:
    """Resolves QR asset & wa.me link safely with ZERO Meta API calls."""
    from scripts.generate_qr import (
        DEFAULT_PRODUCTION_PHONE,
        DEFAULT_QR_PATH,
        build_whatsapp_qr_url,
        format_display_phone,
        generate_raahat_qr,
        resolve_display_phone,
    )

    s = get_settings()
    phone_digits = resolve_display_phone() if s.wa_display_phone else DEFAULT_PRODUCTION_PHONE

    if allow_generate and not DEFAULT_QR_PATH.exists():
        try:
            generate_raahat_qr(phone_digits=phone_digits, output_path=DEFAULT_QR_PATH)
        except Exception as exc:
            logger.warning("Could not regenerate static/raahat_qr.png (non-fatal): %s", exc)

    qr_exists = DEFAULT_QR_PATH.exists()
    return {
        "qr_image_url": "/static/raahat_qr.png" if qr_exists else "/static/raahat_whatsapp_dp_blue_green.jpg",
        "qr_available": qr_exists,
        "wa_url": build_whatsapp_qr_url(phone_digits),
        "phone_digits": phone_digits,
        "phone_display": format_display_phone(phone_digits),
    }


def _build_dashboard_context(s: Any) -> Dict[str, Any]:
    kb = get_kb_summary()
    qr_ctx = _resolve_qr_context(allow_generate=True)
    gemini_configured = bool(s.gemini_api_key)
    sarvam_configured = bool(s.sarvam_api_key)
    capabilities = {
        "deterministic_kb_ready": True,
        "sqlite_ok": store.health_check(),
        "gemini_configured": gemini_configured,
        "sarvam_configured": sarvam_configured,
        "whatsapp_configured": bool(s.wa_access_token and s.wa_phone_number_id),
        "voice_ai_ready": gemini_configured and sarvam_configured,
    }
    return {
        "capabilities": capabilities,
        "kb_summary": kb,
        "qr_image_url": qr_ctx["qr_image_url"],
        "wa_url": qr_ctx["wa_url"],
        "phone_digits": qr_ctx["phone_digits"],
        "phone_display": qr_ctx["phone_display"],
        "railway_live_url": os.getenv("RAILWAY_LIVE_URL", "").strip() or s.public_base_url,
        "key_missing_banner": WEB_STUDIO_KEY_MISSING_MSG,
    }


@app.get("/", response_class=HTMLResponse)
def view_home(request: Request) -> HTMLResponse:
    """Serves live.html when both Gemini & Sarvam AI keys are configured (Railway),
    and index.html (zero-key Offline Auditor & KB Explorer) when keys are unset (local Docker)."""
    s = get_settings()
    ctx = _build_dashboard_context(s)
    caps = ctx["capabilities"]
    template_name = (
        "live.html"
        if (caps["gemini_configured"] and caps["sarvam_configured"])
        else "index.html"
    )
    return templates.TemplateResponse(request=request, name=template_name, context=ctx)


@app.get("/offline", response_class=HTMLResponse)
def view_offline_auditor(request: Request) -> HTMLResponse:
    """Always serves Raahat's zero-key Offline Auditor, KB Explorer, and WhatsApp QR (index.html)."""
    s = get_settings()
    ctx = _build_dashboard_context(s)
    return templates.TemplateResponse(request=request, name="index.html", context=ctx)


@app.get("/health")
def health() -> Dict[str, Any]:
    s = get_settings()
    kb = get_kb_summary()
    return {
        "status": "ok",
        "brand": "Raahat",
        "stack": "hybrid-sarvam-voice-gemini-llm",
        "deterministic_kb_ready": True,
        "sqlite_ok": store.health_check(),
        "kb_counts": kb["counts"],
        "oldest_verified_date": kb["oldest_verified_date"],
        "sarvam_configured": bool(s.sarvam_api_key),
        "gemini_configured": bool(s.gemini_api_key),
        "whatsapp_configured": bool(s.wa_access_token and s.wa_phone_number_id),
        "public_base_url_configured": bool(s.public_base_url),
        "tts_enabled": s.enable_tts,
        "action_card_enabled": s.enable_action_card,
        "models": {
            "stt": s.sarvam_stt_model,
            "tts": s.sarvam_tts_model,
            "parser": s.gemini_parser_model,
            "vision_and_chat": s.gemini_model,
            "fallback": s.gemini_fallback_model,
        },
    }


@app.get("/api/kb-summary")
def api_kb_summary() -> JSONResponse:
    """Zero-key Knowledge Base explorer endpoint across all 6 data/*.json files."""
    return JSONResponse(get_kb_summary())


@app.post("/api/offline-audit")
async def api_offline_audit(request: Request) -> JSONResponse:
    """Zero-key deterministic Cost Audit, Scheme Eligibility, Refusal Playbook & Mobile Action Card API."""
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    s = get_settings()
    result = run_offline_audit(body, public_base_url=s.public_base_url)
    return JSONResponse(result)


@app.get("/qr", response_class=HTMLResponse)
def view_whatsapp_qr(request: Request) -> HTMLResponse:
    """Serves a clean mobile & projector-friendly QR page to start chatting with Raahat on WhatsApp."""
    qr_ctx = _resolve_qr_context(allow_generate=True)
    return templates.TemplateResponse(
        request=request,
        name="qr.html",
        context={
            "qr_image_url": qr_ctx["qr_image_url"],
            "wa_url": qr_ctx["wa_url"],
            "phone_digits": qr_ctx["phone_digits"],
            "phone_display": qr_ctx["phone_display"],
        },
    )


@app.get("/card/{token:path}", response_class=HTMLResponse)
def view_audit_card(token: str, request: Request) -> HTMLResponse:
    card = decode_card_token(token)
    if card is None:
        card = store.get_audit_card(token)
    if not card:
        raise HTTPException(status_code=404, detail="Audit card not found or invalid link")

    card = enrich_card_for_display(card)
    card_lang = card.get("lang_code") or "en-IN"
    ui = get_card_ui(card_lang)
    s = get_settings()
    base_url = s.public_base_url or str(request.base_url).rstrip("/")
    og_image_url = f"{base_url}/static/raahat_whatsapp_dp_blue_green.jpg"
    full_card_url = f"{base_url}/card/{token}"
    share_wa_url = build_share_wa_url(card, full_card_url, lang_code=card_lang)

    return templates.TemplateResponse(
        request=request,
        name="audit_card.html",
        context={
            "card": card,
            "ui": ui,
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
    """Delivers replies Audio-First on WhatsApp: synthesizes and sends the Bulbul voice note
    first so it always appears above the written text + interactive buttons. If TTS is disabled
    or unavailable, falls through immediately to text + buttons."""
    voice_text = result.get("voice_script") or result.get("spoken_reply") or ""

    async def _deliver_voice() -> None:
        if not voice_text:
            return
        try:
            voice_bytes = await sarvam_tts(voice_text, result["lang_code"], settings_obj)
            if voice_bytes:
                await wa_send_voice_note(sender, voice_bytes, settings_obj)
            else:
                logger.warning(
                    "Voice note skipped/unavailable for %s (stage=%s lang=%s); delivering text + buttons cleanly.",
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

    async def _deliver_text_and_controls() -> None:
        loc_req = result.get("location_request")
        if loc_req and loc_req.get("body"):
            await wa_send_location_request(sender, loc_req["body"], settings_obj)
            return

        mcq = result.get("interactive_mcq")
        raw_wa = result["whatsapp_text"]
        card_url = result.get("card_url") or ""
        has_public_card = isinstance(card_url, str) and card_url.startswith("http")

        if has_public_card:
            import re as _re
            raw_wa = _re.sub(r"\n*📊[^\n]*\n+https?://\S+/card/\S+", "", raw_wa, flags=_re.IGNORECASE)
            raw_wa = _re.sub(r"\n*https?://\S+/card/\S+", "", raw_wa, flags=_re.IGNORECASE).strip()

        wa_text = format_whatsapp_reply(raw_wa)

        # During INTAKE (no card URL, short question), send a single clean interactive bubble with buttons
        if mcq and mcq.get("buttons") and mcq.get("embed_body") and len(wa_text) <= 950:
            await wa_send_interactive_buttons(
                sender,
                wa_text,
                mcq["buttons"],
                settings_obj,
            )
            return

        cta_labels = {
            "hi-IN": "एक्शन कार्ड खोलें",
            "mr-IN": "ॲक्शन कार्ड उघडा",
            "kn-IN": "ಆಕ್ಷನ್ ಕಾರ್ಡ್",
            "gu-IN": "ઍક્શન કાર્ડ ખોલો",
        }
        cta_label = cta_labels.get(result.get("lang_code") or "", "Open Action Card")

        # When there's an Action Card URL, attach it as a native tappable WhatsApp CTA URL button (no raw URL wall!)
        if has_public_card and not (mcq and mcq.get("buttons")) and len(wa_text) <= 950:
            await wa_send_cta_url(sender, wa_text, cta_label, card_url, settings_obj)
            return

        await wa_send_text(sender, wa_text, settings_obj)

        if has_public_card:
            await wa_send_cta_url(
                sender,
                "📊 Tap below to open your full cost audit & shareable Action Card:",
                cta_label,
                card_url,
                settings_obj,
            )

        if mcq and mcq.get("buttons"):
            await wa_send_interactive_buttons(
                sender,
                mcq["prompt"],
                mcq["buttons"],
                settings_obj,
            )

    await _deliver_voice()
    await _deliver_text_and_controls()


WEBHOOK_MAX_AGE_SECONDS = 120
USER_LOCKS: Dict[str, asyncio.Lock] = {}
_USER_LOCKS_LOOP: Optional[asyncio.AbstractEventLoop] = None
_WORKER_EXECUTOR = ThreadPoolExecutor(max_workers=48, thread_name_prefix="raahat_worker")


async def _run_in_worker(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Runs blocking I/O-bound pipeline turns on a dedicated 48-thread pool so 30+ users don't queue."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_WORKER_EXECUTOR, functools.partial(fn, *args, **kwargs))


def _get_user_lock(sender: str) -> asyncio.Lock:
    """Returns a per-sender asyncio.Lock so messages from the same phone execute strictly sequentially."""
    global _USER_LOCKS_LOOP
    loop = asyncio.get_running_loop()
    if _USER_LOCKS_LOOP is not loop:
        USER_LOCKS.clear()
        _USER_LOCKS_LOOP = loop
    key = sender or "__unknown__"
    lock = USER_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        USER_LOCKS[key] = lock
    return lock


async def _process_whatsapp_message_locked(msg: Dict[str, Any]) -> None:
    s = get_settings()
    sender = msg.get("from", "")
    msg_id = msg.get("id", "")
    msg_type = msg.get("type", "")
    logger.info("Processing incoming WhatsApp %s message from %s (wamid=%s)", msg_type, sender, msg_id)

    # Language-neutral native blue ticks + 'typing...' indicator (fire-and-forget so it never blocks STT/OCR/LLM)
    if msg_id:
        asyncio.create_task(wa_mark_read_and_typing(msg_id, s))

    try:
        if msg_type == "request_welcome":
            sess = store.get_session(sender)
            has_prior = bool(sess.get("history") or sess.get("doc") or sess.get("audit_result"))
            welcome_lang = sess.get("lang") if has_prior else "en-IN"
            result = await _run_in_worker(
                build_welcome_turn,
                phone=sender,
                lang_code=welcome_lang,
                store=store,
                settings=s,
                trigger_text="request_welcome",
            )
            await _send_reply_bundle(sender, result, settings_obj=s)
            return

        if msg_type == "image":
            caption = (msg["image"].get("caption") or "").strip()
            img_bytes, mime = await wa_download_media(msg["image"]["id"], s)
            result = await _run_in_worker(
                run_turn,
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
            audio_bytes, audio_mime = await wa_download_media(msg["audio"]["id"], s)
            transcript, detected_lang = await sarvam_stt(
                audio_bytes,
                s,
                mime_type=audio_mime or "audio/ogg",
            )
            logger.info("Transcribed (%s): %s", detected_lang, transcript[:140])
            if not transcript:
                fallback_lang = detected_lang or _session_lang_or_default(sender)
                await wa_send_text(
                    sender,
                    get_fallback_text("stt_empty", fallback_lang),
                    s,
                )
                return

            result = await _run_in_worker(
                run_turn,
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
            result = await _run_in_worker(
                run_turn,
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
            result = await _run_in_worker(
                run_turn,
                phone=sender,
                user_query=btn_title,
                lang_code=None,
                store=store,
                settings=s,
                button_id=btn_id,
            )
            await _send_reply_bundle(sender, result, settings_obj=s)
            return

        if msg_type == "location":
            loc_obj = msg.get("location") or {}
            raw_lat = loc_obj.get("latitude")
            raw_lng = loc_obj.get("longitude")
            if raw_lat is None or raw_lng is None:
                await wa_send_text(
                    sender,
                    get_fallback_text("unsupported_media", _session_lang_or_default(sender)),
                    s,
                )
                return
            loc_label = ", ".join(
                p
                for p in [
                    str(loc_obj.get("name") or "").strip(),
                    str(loc_obj.get("address") or "").strip(),
                ]
                if p
            )
            result = await _run_in_worker(
                run_turn,
                phone=sender,
                user_query=loc_label,
                lang_code=None,
                store=store,
                settings=s,
                lat=float(raw_lat),
                lng=float(raw_lng),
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


async def process_whatsapp_message(msg: Dict[str, Any]) -> None:
    """Serializes message handling per sender via USER_LOCKS[sender] so turns never interleave."""
    sender = str(msg.get("from") or "")
    async with _get_user_lock(sender):
        await _process_whatsapp_message_locked(msg)


@app.post("/webhook")
async def receive_webhook(request: Request, bg: BackgroundTasks) -> Dict[str, str]:
    """Validates webhook payload, deduplicates wamid in SQLite, drops stale (>120s) retries,
    enqueues async background processing, and returns HTTP 200 OK in <100ms.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON webhook payload")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Webhook payload must be a JSON object")

    now_ts = int(time.time())
    for entry in body.get("entry") or []:
        if not isinstance(entry, dict):
            continue
        for change in entry.get("changes") or []:
            if not isinstance(change, dict):
                continue
            value = change.get("value") or {}
            if not isinstance(value, dict):
                continue
            for msg in value.get("messages") or []:
                if not isinstance(msg, dict):
                    continue
                msg_id = str(msg.get("id") or "").strip()

                # 1. Persistent SQLite wamid deduplication (survives uvicorn restarts & redeploys)
                if msg_id and not store.mark_message_processed(msg_id, received_at=now_ts):
                    logger.info("Duplicate wamid skipped: %s", msg_id)
                    continue

                # 2. Drop stale retried webhooks older than WEBHOOK_MAX_AGE_SECONDS (120s)
                msg_ts = 0
                try:
                    msg_ts = int(msg.get("timestamp", 0) or 0)
                except (TypeError, ValueError):
                    msg_ts = 0
                if msg_ts > 0:
                    age_sec = now_ts - msg_ts
                    if age_sec > WEBHOOK_MAX_AGE_SECONDS:
                        logger.warning(
                            "Stale webhook dropped (age=%ds, wamid=%s, from=%s)",
                            age_sec,
                            msg_id,
                            msg.get("from", ""),
                        )
                        continue

                # 3. Enqueue background task and return 200 OK immediately
                bg.add_task(process_whatsapp_message, msg)
    return {"status": "ok"}


@app.post("/api/simulate")
async def simulate_turn(
    phone: str = Form("demo_user_1"),
    text: str = Form(""),
    lang_code: Optional[str] = Form(None),
    button_id: Optional[str] = Form(None),
    lat: Optional[float] = Form(None),
    lng: Optional[float] = Form(None),
    image: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
) -> JSONResponse:
    """Local simulation endpoint supporting photo + audio/text/location without hitting WhatsApp Cloud API."""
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

    async with _get_user_lock(phone or "demo_user_1"):
        result = await _run_in_worker(
            run_turn,
            phone=phone,
            user_query=query,
            lang_code=resolved_lang,
            store=store,
            settings=s,
            image_bytes=img_bytes,
            image_mime=img_mime,
            button_id=button_id,
            lat=lat,
            lng=lng,
        )
    return JSONResponse(result)


@app.post("/api/web-turn")
async def web_studio_turn(
    phone: str = Form("web_studio_user"),
    text: str = Form(""),
    lang_code: Optional[str] = Form(None),
    button_id: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
) -> JSONResponse:
    """Browser Voice, Photo & Chat Studio endpoint.

    - Converts browser MediaRecorder audio (webm/mp4/ogg) to 16 kHz mono via ffmpeg before Sarvam STT.
    - Returns HTTP 200 `{key_missing: true, message: ...}` instead of 500 when GEMINI_API_KEY or
      SARVAM_API_KEY is unset so zero-key evaluators never hit an error.
    """
    s = get_settings()
    missing_keys: List[str] = []
    if not s.gemini_api_key:
        missing_keys.append("GEMINI_API_KEY")
    if not s.sarvam_api_key:
        missing_keys.append("SARVAM_API_KEY")

    if missing_keys:
        return JSONResponse(
            {
                "ok": False,
                "key_missing": True,
                "missing_keys": missing_keys,
                "message": WEB_STUDIO_KEY_MISSING_MSG,
            }
        )

    img_bytes = await image.read() if image else None
    img_mime = (image.content_type or "image/jpeg") if image else "image/jpeg"
    if img_bytes is not None and len(img_bytes) == 0:
        img_bytes = None

    raw_audio = await audio.read() if audio else None
    if raw_audio is not None and len(raw_audio) == 0:
        raw_audio = None

    query = (text or "").strip()
    resolved_lang = (lang_code or "").strip() or None
    transcript = ""
    detected_lang: Optional[str] = resolved_lang

    try:
        if raw_audio:
            conv_bytes, conv_name, conv_mime = await asyncio.to_thread(
                convert_browser_audio_to_16k_mono,
                raw_audio,
                (audio.filename or "recording.webm") if audio else "recording.webm",
                (audio.content_type or "audio/webm") if audio else "audio/webm",
            )
            transcript, stt_lang = await sarvam_stt(
                conv_bytes,
                s,
                filename=conv_name,
                mime_type=conv_mime,
            )
            transcript = (transcript or "").strip()
            detected_lang = stt_lang or resolved_lang
            if transcript:
                query = f"{query} {transcript}".strip() if query else transcript
                resolved_lang = detected_lang
            elif not query and not img_bytes and not button_id:
                return JSONResponse(
                    {
                        "ok": False,
                        "key_missing": False,
                        "transcript": "",
                        "detected_lang": detected_lang or "en-IN",
                        "message": get_fallback_text("stt_empty", detected_lang or "en-IN"),
                    }
                )

        if not query and not img_bytes and not button_id:
            return JSONResponse(
                {
                    "ok": False,
                    "key_missing": False,
                    "message": "Record a voice note, upload a bill/prescription photo, or type a question to begin.",
                }
            )

        sender_key = phone or "web_studio_user"
        async with _get_user_lock(sender_key):
            result = await _run_in_worker(
                run_turn,
                phone=sender_key,
                user_query=query,
                lang_code=resolved_lang,
                store=store,
                settings=s,
                image_bytes=img_bytes,
                image_mime=img_mime,
                button_id=(button_id or "").strip() or None,
            )

        final_lang = result.get("lang_code") or detected_lang or "en-IN"
        voice_script = result.get("voice_script") or result.get("spoken_reply") or ""
        audio_b64: Optional[str] = None
        audio_mime: Optional[str] = None
        if voice_script:
            try:
                tts_bytes = await sarvam_tts(voice_script, final_lang, s)
                if tts_bytes:
                    audio_b64 = base64.b64encode(tts_bytes).decode("ascii")
                    audio_mime = "audio/ogg" if tts_bytes[:4] == b"OggS" else "audio/mpeg"
            except Exception as exc:
                logger.warning("Web studio TTS skipped (non-fatal): %s", exc)

        card_token = result.get("card_token")
        card_path = f"/card/{card_token}" if card_token else None
        card_url = result.get("card_url") or card_path

        return JSONResponse(
            {
                "ok": True,
                "key_missing": False,
                "transcript": transcript,
                "detected_lang": final_lang,
                "stage": result.get("stage"),
                "response_mode": result.get("response_mode"),
                "whatsapp_text": format_whatsapp_reply(result.get("whatsapp_text") or ""),
                "voice_script": voice_script,
                "interactive_mcq": result.get("interactive_mcq"),
                "location_request": result.get("location_request"),
                "card_token": card_token,
                "card_path": card_path,
                "card_url": card_url,
                "audio_base64": audio_b64,
                "audio_mime": audio_mime,
            }
        )
    except Exception as exc:
        logger.exception("Web studio turn failed for %s: %s", phone, exc)
        return JSONResponse(
            {
                "ok": False,
                "key_missing": False,
                "message": "Raahat hit a temporary AI/voice service error. You can retry or use the zero-key Offline Auditor below.",
            }
        )

@app.get("/live", response_class=HTMLResponse)
def view_live_portal(request: Request) -> HTMLResponse:
    """Serves the live demo portal with a WhatsApp-style web chat and WhatsApp QR."""
    s = get_settings()
    qr_ctx = _resolve_qr_context(allow_generate=True)
    capabilities = {
        "gemini_configured": bool(s.gemini_api_key),
        "sarvam_configured": bool(s.sarvam_api_key),
        "voice_ai_ready": bool(s.gemini_api_key and s.sarvam_api_key),
    }
    return templates.TemplateResponse(
        request=request,
        name="live.html",
        context={
            "capabilities": capabilities,
            "qr_image_url": qr_ctx["qr_image_url"],
            "wa_url": qr_ctx["wa_url"],
            "phone_digits": qr_ctx["phone_digits"],
            "phone_display": qr_ctx["phone_display"],
        },
    )
