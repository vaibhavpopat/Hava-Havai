from __future__ import annotations

import asyncio
import logging
from typing import Dict, List, Optional, Tuple

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_WA_CLIENT: Optional[httpx.AsyncClient] = None
_WA_CLIENT_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _get_wa_client() -> httpx.AsyncClient:
    """Returns a loop-bound pooled httpx.AsyncClient for Meta Graph API (reuses warm TLS connections)."""
    global _WA_CLIENT, _WA_CLIENT_LOOP
    loop = asyncio.get_running_loop()
    if _WA_CLIENT is None or _WA_CLIENT.is_closed or _WA_CLIENT_LOOP is not loop:
        _WA_CLIENT = httpx.AsyncClient(
            timeout=30.0,
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=60),
        )
        _WA_CLIENT_LOOP = loop
    return _WA_CLIENT


def _auth_headers(settings: Settings) -> dict:
    if not settings.wa_access_token:
        raise RuntimeError("WA_ACCESS_TOKEN is not configured in .env")
    return {"Authorization": f"Bearer {settings.wa_access_token}"}


async def wa_mark_read_and_typing(
    message_id: str,
    settings: Optional[Settings] = None,
) -> bool:
    """Marks inbound WhatsApp message as read (blue ticks) and triggers native 'typing...' indicator.

    Uses a short 3s timeout and never raises so transient errors never block the main reply pipeline.
    """
    s = settings or get_settings()
    if not message_id or not s.wa_access_token or not s.wa_phone_number_id:
        return False
    try:
        client = _get_wa_client()
        resp = await client.post(
            f"{s.wa_graph_base}/{s.wa_phone_number_id}/messages",
            headers=_auth_headers(s),
            timeout=3.0,
            json={
                "messaging_product": "whatsapp",
                "status": "read",
                "message_id": message_id,
                "typing_indicator": {
                    "type": "text",
                },
            },
        )
        if resp.status_code >= 400:
            logger.warning(
                "wa_mark_read_and_typing returned HTTP %s for %s: %s",
                resp.status_code,
                message_id,
                resp.text[:250],
            )
            return False
        logger.info(
            "Sent read receipt + typing indicator for %s (HTTP %s)",
            message_id,
            resp.status_code,
        )
        return True
    except Exception as exc:
        logger.warning("wa_mark_read_and_typing failed for %s (non-fatal): %s", message_id, exc)
        return False


async def wa_download_media(media_id: str, settings: Settings) -> Tuple[bytes, str]:
    """Downloads WhatsApp media immediately (temporary Graph URLs expire in 5 minutes)."""
    headers = _auth_headers(settings)
    client = _get_wa_client()
    meta = await client.get(f"{settings.wa_graph_base}/{media_id}", headers=headers)
    meta.raise_for_status()
    info = meta.json()
    media = await client.get(info["url"], headers=headers)
    media.raise_for_status()
    return media.content, info.get("mime_type", "application/octet-stream")


async def wa_send_text(to: str, body: str, settings: Settings) -> None:
    """Sends a WhatsApp text message."""
    headers = _auth_headers(settings)
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "text",
        "text": {"preview_url": True, "body": body[:4000]},
    }
    client = _get_wa_client()
    resp = await client.post(
        f"{settings.wa_graph_base}/{settings.wa_phone_number_id}/messages",
        headers=headers,
        json=payload,
    )
    if resp.status_code >= 400:
        logger.error("WhatsApp send_text error %s: %s", resp.status_code, resp.text[:400])
        resp.raise_for_status()


async def wa_send_interactive_buttons(
    to: str,
    body_text: str,
    buttons: List[Dict[str, str]],
    settings: Settings,
) -> None:
    """Sends WhatsApp Interactive MCQ quick-reply buttons (max 3 buttons, <=20 char titles)."""
    if not buttons:
        return
    headers = _auth_headers(settings)
    formatted_buttons = [
        {
            "type": "reply",
            "reply": {
                "id": str(btn["id"])[:200],
                "title": str(btn["title"])[:20],
            },
        }
        for btn in buttons[:3]
    ]
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "interactive",
        "interactive": {
            "type": "button",
            "body": {"text": body_text[:1024]},
            "action": {"buttons": formatted_buttons},
        },
    }
    client = _get_wa_client()
    resp = await client.post(
        f"{settings.wa_graph_base}/{settings.wa_phone_number_id}/messages",
        headers=headers,
        json=payload,
    )
    if resp.status_code >= 400:
        logger.warning(
            "WhatsApp interactive buttons failed (%s): %s",
            resp.status_code,
            resp.text[:300],
        )


async def wa_send_cta_url(
    to: str,
    body_text: str,
    display_text: str,
    url: str,
    settings: Optional[Settings] = None,
) -> bool:
    """Sends a native WhatsApp Call-to-Action URL button (hides raw URL behind a clean tappable button).
    Falls back to plain text with the short URL if Meta rejects the cta_url payload."""
    s = settings or get_settings()
    headers = _auth_headers(s)
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "interactive",
        "interactive": {
            "type": "cta_url",
            "body": {"text": body_text[:1024]},
            "action": {
                "name": "cta_url",
                "parameters": {
                    "display_text": (display_text or "Open Action Card")[:20],
                    "url": url,
                },
            },
        },
    }
    client = _get_wa_client()
    try:
        resp = await client.post(
            f"{s.wa_graph_base}/{s.wa_phone_number_id}/messages",
            headers=headers,
            json=payload,
        )
        if resp.status_code < 400:
            return True
        logger.warning(
            "WhatsApp cta_url failed (%s): %s — falling back to short URL text",
            resp.status_code,
            resp.text[:300],
        )
    except Exception as exc:
        logger.warning("WhatsApp cta_url exception: %s — falling back to short URL text", exc)
    await wa_send_text(to, f"{body_text}\n\n{url}", s)
    return False


async def wa_send_location_request(
    to: str,
    body_text: str,
    settings: Optional[Settings] = None,
) -> None:
    """Sends Meta's native WhatsApp location_request_message so the user can tap 'Send Location' in 1 tap."""
    s = settings or get_settings()
    headers = _auth_headers(s)
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "interactive",
        "interactive": {
            "type": "location_request_message",
            "body": {"text": body_text[:1024]},
            "action": {"name": "send_location"},
        },
    }
    client = _get_wa_client()
    resp = await client.post(
        f"{s.wa_graph_base}/{s.wa_phone_number_id}/messages",
        headers=headers,
        json=payload,
    )
    if resp.status_code >= 400:
        logger.warning(
            "WhatsApp location_request_message failed (%s): %s",
            resp.status_code,
            resp.text[:300],
        )


async def wa_send_voice_note(to: str, ogg_bytes: bytes, settings: Settings) -> None:
    """Uploads mono OGG/Opus audio and sends it as an inline playable WhatsApp voice note."""
    headers = _auth_headers(settings)
    client = _get_wa_client()
    upload = await client.post(
        f"{settings.wa_graph_base}/{settings.wa_phone_number_id}/media",
        headers=headers,
        data={"messaging_product": "whatsapp", "type": "audio/ogg"},
        files={"file": ("reply.ogg", ogg_bytes, "audio/ogg")},
    )
    if upload.status_code >= 400:
        logger.error("WhatsApp media upload error %s: %s", upload.status_code, upload.text[:400])
        upload.raise_for_status()
    media_id = upload.json()["id"]

    is_inline_voice = len(ogg_bytes) <= 512 * 1024
    if not is_inline_voice:
        logger.warning(
            "Audio size %d bytes exceeds 512 KB WhatsApp inline voice cap; sending as standard audio attachment.",
            len(ogg_bytes),
        )
    audio_obj = {"id": media_id, "voice": True} if is_inline_voice else {"id": media_id}

    send = await client.post(
        f"{settings.wa_graph_base}/{settings.wa_phone_number_id}/messages",
        headers=headers,
        json={
            "messaging_product": "whatsapp",
            "to": to,
            "type": "audio",
            "audio": audio_obj,
        },
    )
    if send.status_code >= 400:
        logger.error("WhatsApp send_voice error %s: %s", send.status_code, send.text[:400])
        send.raise_for_status()
