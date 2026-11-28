from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


def _auth_headers(settings: Settings) -> dict:
    if not settings.wa_access_token:
        raise RuntimeError("WA_ACCESS_TOKEN is not configured in .env")
    return {"Authorization": f"Bearer {settings.wa_access_token}"}


async def wa_mark_read(message_id: str, settings: Settings) -> None:
    """Marks an incoming WhatsApp message as read (blue ticks) so the user knows we received it."""
    if not message_id or not settings.wa_access_token or not settings.wa_phone_number_id:
        return
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(
                f"{settings.wa_graph_base}/{settings.wa_phone_number_id}/messages",
                headers=_auth_headers(settings),
                json={
                    "messaging_product": "whatsapp",
                    "status": "read",
                    "message_id": message_id,
                },
            )
    except Exception as exc:
        logger.debug("Mark-read failed (non-fatal): %s", exc)


async def wa_download_media(media_id: str, settings: Settings) -> Tuple[bytes, str]:
    """Downloads WhatsApp media immediately (temporary Graph URLs expire in 5 minutes)."""
    headers = _auth_headers(settings)
    async with httpx.AsyncClient(timeout=30.0) as client:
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
    async with httpx.AsyncClient(timeout=30.0) as client:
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
    async with httpx.AsyncClient(timeout=30.0) as client:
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


async def wa_send_voice_note(to: str, ogg_bytes: bytes, settings: Settings) -> None:
    """Uploads mono OGG/Opus audio and sends it as an inline playable WhatsApp voice note."""
    headers = _auth_headers(settings)
    async with httpx.AsyncClient(timeout=30.0) as client:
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
