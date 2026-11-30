"""Generates a high-resolution, slide/poster-ready branded WhatsApp QR code for Raahat.

Encodes: https://wa.me/919730641996?text=<UTF-8 percent-encoded message>
Uses ERROR_CORRECT_H (30% fault tolerance) with static/raahat_whatsapp_dp_blue_green.jpg
centered inside a white rounded-square badge so it scans reliably off a projector,
laptop screen, or printed poster.

Output: static/raahat_qr.png
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote

import qrcode
from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import STATIC_DIR, get_settings

DEFAULT_PRODUCTION_PHONE = "919730641996"
# Backward-compatible alias for any callers referencing the old constant name
DEFAULT_SANDBOX_PHONE = DEFAULT_PRODUCTION_PHONE

DEFAULT_QR_PATH = STATIC_DIR / "raahat_qr.png"
DEFAULT_LOGO_PATH = STATIC_DIR / "raahat_whatsapp_dp_blue_green.jpg"
DEFAULT_PREFILL_MESSAGE = "Namaste Raahat, तुम मेरी कैसे मदद कर सकते हो?"
DEFAULT_PREFILL_TEXT = quote(DEFAULT_PREFILL_MESSAGE, safe="")

QR_NAVY_HEX = "#003366"
QR_NAVY_RGBA = (0, 51, 102, 255)


def _digits_only(raw: Optional[str]) -> str:
    return re.sub(r"[^0-9]", "", raw or "")


def format_display_phone(phone_digits: str) -> str:
    """Formats digits cleanly for UI buttons (e.g. 919730641996 -> +91 97306 41996)."""
    clean = _digits_only(phone_digits) or DEFAULT_PRODUCTION_PHONE
    if len(clean) == 12 and clean.startswith("91"):
        return f"+91 {clean[2:7]} {clean[7:]}"
    return f"+{clean}"


def resolve_display_phone(phone_override: Optional[str] = None) -> str:
    """Resolves WhatsApp display phone digits:
    1. Explicit override argument
    2. WA_DISPLAY_PHONE in .env
    3. Production Raahat WhatsApp number (919730641996)
    """
    if phone_override:
        digits = _digits_only(phone_override)
        if digits:
            return digits

    settings = get_settings()
    env_digits = _digits_only(settings.wa_display_phone)
    if env_digits:
        return env_digits

    return DEFAULT_PRODUCTION_PHONE


def build_whatsapp_qr_url(
    phone_digits: str = DEFAULT_PRODUCTION_PHONE,
    message: str = DEFAULT_PREFILL_MESSAGE,
) -> str:
    clean = _digits_only(phone_digits) or DEFAULT_PRODUCTION_PHONE
    encoded = quote(message, safe="")
    return f"https://wa.me/{clean}?text={encoded}"


def _trim_white_margin(img: Image.Image, threshold: int = 245) -> Image.Image:
    """Trims pure/near-white outer margins so the visible icon fills the target badge ratio cleanly."""
    rgb = img.convert("RGB")
    bg = Image.new("RGB", rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg).convert("L")
    mask = diff.point(lambda p: 255 if p > (255 - threshold) else 0)
    bbox = mask.getbbox()
    if not bbox:
        return img
    # Keep a square crop centered on the icon content so aspect ratio never distorts
    left, top, right, bottom = bbox
    w, h = right - left, bottom - top
    side = max(w, h)
    cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
    sq_left = max(0, int(round(cx - side / 2.0)))
    sq_top = max(0, int(round(cy - side / 2.0)))
    sq_right = min(img.width, sq_left + side)
    sq_bottom = min(img.height, sq_top + side)
    return img.crop((sq_left, sq_top, sq_right, sq_bottom))


def generate_raahat_qr(
    *,
    phone_digits: Optional[str] = None,
    message: str = DEFAULT_PREFILL_MESSAGE,
    output_path: Path = DEFAULT_QR_PATH,
    logo_path: Path = DEFAULT_LOGO_PATH,
) -> Dict[str, Any]:
    """Generates static/raahat_qr.png with #003366 modules and centered white-badged brand mark."""
    digits = resolve_display_phone(phone_digits)
    wa_url = build_whatsapp_qr_url(digits, message=message)

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=14,
        border=4,
    )
    qr.add_data(wa_url)
    qr.make(fit=True)

    qr_img = qr.make_image(fill_color=QR_NAVY_HEX, back_color="#FFFFFF").convert("RGBA")
    qr_w, qr_h = qr_img.size

    if logo_path.exists():
        # Centered white rounded-square badge (~27% of QR width) with thin #003366 border
        badge_size = int(round(qr_w * 0.27))
        badge = Image.new("RGBA", (badge_size, badge_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(badge)
        badge_radius = int(round(badge_size * 0.22))
        border_w = max(3, int(round(badge_size * 0.018)))
        draw.rounded_rectangle(
            [(0, 0), (badge_size - 1, badge_size - 1)],
            radius=badge_radius,
            fill=(255, 255, 255, 255),
            outline=QR_NAVY_RGBA,
            width=border_w,
        )

        # Center the Raahat brand mark inside the badge (~62% of badge width) with rounded corners
        raw_logo = Image.open(logo_path).convert("RGBA")
        trimmed_logo = _trim_white_margin(raw_logo)
        logo_size = int(round(badge_size * 0.62))
        logo = trimmed_logo.resize((logo_size, logo_size), Image.LANCZOS)

        mask = Image.new("L", (logo_size, logo_size), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            [(0, 0), (logo_size - 1, logo_size - 1)],
            radius=max(6, int(round(logo_size * 0.20))),
            fill=255,
        )
        logo_offset = (badge_size - logo_size) // 2
        badge.paste(logo, (logo_offset, logo_offset), mask)

        pos = ((qr_w - badge_size) // 2, (qr_h - badge_size) // 2)
        qr_img.alpha_composite(badge, dest=pos)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    qr_img.convert("RGB").save(output_path, format="PNG", optimize=True)
    return {
        "phone_digits": digits,
        "phone_display": format_display_phone(digits),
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
        f"({info['width']}x{info['height']}px)"
    )
    print(f"Encoded URL: {info['wa_url']}")
