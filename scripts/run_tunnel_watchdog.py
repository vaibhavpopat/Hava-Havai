"""Auto-reconnecting SSH HTTPS tunnel watchdog for local WhatsApp webhook development.

Keeps a serveo.net reverse tunnel alive to localhost:8000. Whenever a free tunnel
expires and reconnects with a new HTTPS URL, this script automatically:
  1. Updates PUBLIC_BASE_URL in .env
  2. Updates the Meta WABA webhook override_callback_uri via Graph API
  3. Logs everything to logs/tunnel.log
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import BASE_DIR, get_settings

ENV_PATH = BASE_DIR / ".env"
LOG_PATH = BASE_DIR / "logs" / "tunnel.log"
URL_RE = re.compile(r"Forwarding HTTP traffic from (https://[a-zA-Z0-9.-]+\.(?:serveousercontent\.com|lhr\.life))")


def log(msg: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def update_env_public_url(url: str) -> None:
    if not ENV_PATH.exists():
        return
    content = ENV_PATH.read_text(encoding="utf-8")
    if re.search(r"^PUBLIC_BASE_URL=.*$", content, flags=re.MULTILINE):
        content = re.sub(
            r"^PUBLIC_BASE_URL=.*$",
            f"PUBLIC_BASE_URL={url}",
            content,
            flags=re.MULTILINE,
        )
    else:
        content += f"\nPUBLIC_BASE_URL={url}\n"
    ENV_PATH.write_text(content, encoding="utf-8")


def register_meta_webhook(url: str) -> None:
    s = get_settings()
    if not s.wa_access_token or not s.wa_waba_id:
        log("WA_ACCESS_TOKEN or WA_WABA_ID not set in .env; skipping Meta webhook auto-registration.")
        return
    cb = f"{url}/webhook"
    try:
        resp = httpx.post(
            f"{s.wa_graph_base}/{s.wa_waba_id}/subscribed_apps",
            headers={"Authorization": f"Bearer {s.wa_access_token}"},
            json={"override_callback_uri": cb, "verify_token": s.wa_verify_token},
            timeout=20.0,
        )
        log(f"Meta webhook updated -> {cb} (HTTP {resp.status_code}: {resp.text[:160]})")
    except Exception as exc:
        log(f"Failed updating Meta webhook: {exc}")


def main() -> None:
    log("Starting auto-reconnecting serveo.net tunnel watchdog -> 127.0.0.1:8000")
    while True:
        proc = subprocess.Popen(
            [
                "ssh",
                "-T",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "ServerAliveInterval=25",
                "-o",
                "ServerAliveCountMax=3",
                "-o",
                "ExitOnForwardFailure=yes",
                "-R",
                "80:127.0.0.1:8000",
                "serveo.net",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        current_url = None
        for line in proc.stdout:
            clean = line.strip()
            if clean:
                log(f"ssh: {clean}")
            if "expired" in clean.lower():
                log("Detected tunnel expiry notice — immediately recycling SSH tunnel (avoiding 2-min dead window)...")
                proc.terminate()
                break
            match = URL_RE.search(clean)
            if match:
                url = match.group(1).rstrip("/")
                if url != current_url:
                    current_url = url
                    update_env_public_url(url)
                    time.sleep(1.0)
                    register_meta_webhook(url)
        rc = proc.wait()
        log(f"Tunnel exited (code={rc}); reconnecting in 1s...")
        time.sleep(1.0)


if __name__ == "__main__":
    main()
