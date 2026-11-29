"""Generates a high-resolution, slide/poster-ready branded WhatsApp QR code for Raahat.

Encodes: https://wa.me/{WA_DISPLAY_PHONE}?text=Hi%20Raahat
Uses ERROR_CORRECT_H (30% fault tolerance) with static/raahat_whatsapp_dp_blue_green.jpg
centered cleanly so it scans reliably off a projector, laptop screen, or printed poster.

Output: static/raahat_qr.png
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
import qrcode
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import STATIC_DIR, get_settings

DEFAULT_SANDBOX_PHONE = "15551406161"
DEFAULT_QR_PATH = STATIC_DIR / "raahat_qr.png"
DEFAULT_LOGO_PATH = STATIC_DIR / "raahat_whatsapp_dp_blue_green.jpg"
DEFAULT_PREFILL_TEXT = "Hi%20Raahat"


def _digits_only(raw: Optional[str]) -> str:
    return re.sub(r"[^0-9]", "", raw or "")


def resolve_display_phone(phone_override: Optional[str] = None) -> str:
    """Resolves WhatsApp display phone digits:
    1. Explicit override argument
    2. WA_DISPLAY_PHONE in .env
    3. Live Meta Graph API lookup of WA_PHONE_NUMBER_ID (display_phone_number)
    4. Fallback sandbox number (15551406161)
    """
    if phone_override:
        digits = _digits_only(phone_override)
        if digits:
            return digits

    settings = get_settings()
    env_digits = _digits_only(settings.wa_display_phone)
    if env_digits:
        return env_digits

    if settings.wa_access_token and settings.wa_phone_number_id:
        try:
            resp = httpx.get(
                f"{settings.wa_graph_base}/{settings.wa_phone_number_id}",
                params={"fields": "display_phone_number"},
                headers={"Authorization": f"Bearer {settings.wa_access_token}"},
                timeout=4.0,
            )
            if resp.status_code == 200:
                meta_digits = _digits_only(resp.json().get("display_phone_number"))
                if meta_digits:
                    return meta_digits
        except Exception:
            pass

    return DEFAULT_SANDBOX_PHONE


def build_whatsapp_qr_url(phone_digits: str) -> str:
    clean = _digits_only(phone_digits) or DEFAULT_SANDBOX_PHONE
    return f"https://wa.me/{clean}?text={DEFAULT_PREFILL_TEXT}"


def generate_raahat_qr(
    *,
    phone_digits: Optional[str] = None,
    output_path: Path = DEFAULT_QR_PATH,
    logo_path: Path = DEFAULT_LOGO_PATH,
) -> Dict[str, Any]:
    """Generates static/raahat_qr.png with Raahat Navy modules and centered brand mark."""
    digits = resolve_display_phone(phone_digits)
    wa_url = build_whatsapp_qr_url(digits)

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=14,
        border=4,
    )
    qr.add_data(wa_url)
    qr.make(fit=True)

    qr_img = qr.make_image(fill_color="#013766", back_color="#FFFFFF").convert("RGBA")
    qr_w, qr_h = qr_img.size

    if logo_path.exists():
        logo = Image.open(logo_path).convert("RGBA")
        # Keep logo ~21% of QR width (well within 30% ERROR_CORRECT_H recovery budget)
        logo_size = int(qr_w * 0.21)
        logo = logo.resize((logo_size, logo_size), Image.LANCZOS)

        pad = max(10, int(logo_size * 0.14))
        badge_size = logo_size + pad * 2
        badge = Image.new("RGBA", (badge_size, badge_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(badge)
        radius = int(badge_size * 0.22)
        draw.rounded_rectangle(
            [(0, 0), (badge_size - 1, badge_size - 1)],
            radius=radius,
            fill=(255, 255, 255, 255),
            outline=(1, 55, 102, 255),
            width=4,
        )

        # Round-clip the logo itself neatly inside the white badge
        mask = Image.new("L", (logo_size, logo_size), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            [(0, 0), (logo_size - 1, logo_size - 1)],
            radius=max(6, int(logo_size * 0.18)),
            fill=255,
        )
        badge.paste(logo, (pad, pad), mask)

        pos = ((qr_w - badge_size) // 2, (qr_h - badge_size) // 2)
        qr_img.alpha_composite(badge, dest=pos)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    qr_img.convert("RGB").save(output_path, format="PNG", optimize=True)
    return {
        "phone_digits": digits,
        "wa_url": wa_url,
        "output_path": str(output_path),
        "width": qr_w,
        "height": qr_h,
    }


if __name__ == "__main__":
    cli_phone = sys.argv[1] if len(sys.argv) > 1 else None
    info = generate_raahat_qr(phone_digits=cli_phone)
    print(
        f"[OK] Generated Raahat WhatsApp QR -> {info['output_path']} "
        f"({info['width']}x{info['height']}px) encoding {info['wa_url']}"
    )
