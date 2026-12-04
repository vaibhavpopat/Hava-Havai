from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

def _dotenv_disabled() -> bool:
    return os.getenv("DOTENV_DISABLED", "").strip().lower() in {"1", "true", "yes", "on"}


def _maybe_load_dotenv(*, override: bool = False) -> None:
    if _dotenv_disabled():
        return
    env_file = BASE_DIR / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=override)


_maybe_load_dotenv(override=False)


def _env_bool(key: str, default: bool = True) -> bool:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_public_base_url() -> str:
    explicit = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    railway_domain = os.getenv("RAILWAY_PUBLIC_DOMAIN", "").strip().strip("/")
    if railway_domain:
        if railway_domain.startswith(("http://", "https://")):
            return railway_domain.rstrip("/")
        return f"https://{railway_domain}"
    return ""


@dataclass(frozen=True)
class Settings:
    wa_verify_token: str = "havai_hackathon_verify_2026"
    wa_access_token: str = ""
    wa_phone_number_id: str = ""
    wa_waba_id: str = ""
    wa_display_phone: str = ""
    wa_graph_host: str = "graph.facebook.com"
    wa_api_version: str = "v21.0"

    # Hybrid Architecture — Sarvam strictly for Indic STT & TTS
    sarvam_api_key: str = ""
    sarvam_host: str = "api.sarvam.ai"
    sarvam_stt_model: str = "saaras:v4"
    sarvam_tts_model: str = "bulbul:v4-flash"
    sarvam_tts_speaker: str = ""

    # Hybrid Architecture — Gemini for First-Pass Parser, Vision OCR & Grounded Replies
    gemini_api_key: str = ""
    gemini_parser_model: str = "gemini-3.5-flash-lite"
    gemini_model: str = "gemini-4-hydrogen"
    gemini_fallback_model: str = "gemini-3.5-flash-lite"

    enable_tts: bool = True
    enable_action_card: bool = True
    public_base_url: str = ""
    sqlite_db_path: str = str(BASE_DIR / "havai_state.db")
    
    kb_review_token: str = ""

    @property
    def wa_graph_base(self) -> str:
        return f"https://{self.wa_graph_host}/{self.wa_api_version}"

    @property
    def sarvam_base(self) -> str:
        return f"https://{self.sarvam_host}"


def get_settings() -> Settings:
    _maybe_load_dotenv(override=True)
    return Settings(
        wa_verify_token=os.getenv("WA_VERIFY_TOKEN") or "havai_hackathon_verify_2026",
        wa_access_token=os.getenv("WA_ACCESS_TOKEN", "").strip(),
        wa_phone_number_id=os.getenv("WA_PHONE_NUMBER_ID", "").strip(),
        wa_waba_id=os.getenv("WA_WABA_ID", "").strip(),
        wa_display_phone=os.getenv("WA_DISPLAY_PHONE", "").strip(),
        wa_graph_host=os.getenv("WA_GRAPH_HOST") or "graph.facebook.com",
        wa_api_version=os.getenv("WA_API_VERSION") or "v21.0",
        sarvam_api_key=os.getenv("SARVAM_API_KEY", "").strip(),
        sarvam_host=os.getenv("SARVAM_HOST") or "api.sarvam.ai",
        sarvam_stt_model=os.getenv("SARVAM_STT_MODEL") or "saaras:v4",
        sarvam_tts_model=os.getenv("SARVAM_TTS_MODEL") or "bulbul:v4-flash",
        sarvam_tts_speaker=os.getenv("SARVAM_TTS_SPEAKER", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_parser_model=os.getenv("GEMINI_PARSER_MODEL") or "gemini-3.5-flash-lite",
        gemini_model=os.getenv("GEMINI_MODEL") or "gemini-4-hydrogen",
        gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL") or "gemini-3.5-flash-lite",
        enable_tts=_env_bool("ENABLE_TTS", True),
        enable_action_card=_env_bool("ENABLE_ACTION_CARD", True),
        public_base_url=_resolve_public_base_url(),
        sqlite_db_path=os.getenv("SQLITE_DB_PATH") or str(BASE_DIR / "havai_state.db"),
        kb_review_token=os.getenv("KB_REVIEW_TOKEN", "").strip(),
    )
