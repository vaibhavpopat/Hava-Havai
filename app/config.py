from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
TEMPLATES_DIR = BASE_DIR / "templates"

load_dotenv(BASE_DIR / ".env")


def _env_bool(key: str, default: bool = True) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    wa_verify_token: str = os.getenv("WA_VERIFY_TOKEN", "havai_hackathon_verify_2026")
    wa_access_token: str = os.getenv("WA_ACCESS_TOKEN", "")
    wa_phone_number_id: str = os.getenv("WA_PHONE_NUMBER_ID", "")
    wa_graph_host: str = os.getenv("WA_GRAPH_HOST", "graph.facebook.com")
    wa_api_version: str = os.getenv("WA_API_VERSION", "v21.0")

    # Primary All-Sarvam AI Stack
    sarvam_api_key: str = os.getenv("SARVAM_API_KEY", "")
    sarvam_host: str = os.getenv("SARVAM_HOST", "api.sarvam.ai")
    sarvam_stt_model: str = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
    sarvam_vision_model: str = os.getenv("SARVAM_VISION_MODEL", "gemma4")
    sarvam_chat_model: str = os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b-conversations")
    sarvam_tts_model: str = os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash")
    # Leave empty to automatically pick the best native medical/conversational speaker per language
    sarvam_tts_speaker: str = os.getenv("SARVAM_TTS_SPEAKER", "")

    # Optional Gemini key (only needed if enabling live .gov.in Google Search grounding)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    enable_tts: bool = _env_bool("ENABLE_TTS", True)
    public_base_url: str = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
    sqlite_db_path: str = os.getenv("SQLITE_DB_PATH", str(BASE_DIR / "havai_state.db"))

    @property
    def wa_graph_base(self) -> str:
        return f"https://{self.wa_graph_host}/{self.wa_api_version}"

    @property
    def sarvam_base(self) -> str:
        return f"https://{self.sarvam_host}"


def get_settings() -> Settings:
    load_dotenv(BASE_DIR / ".env", override=True)
    return Settings(
        wa_verify_token=os.getenv("WA_VERIFY_TOKEN", "havai_hackathon_verify_2026"),
        wa_access_token=os.getenv("WA_ACCESS_TOKEN", ""),
        wa_phone_number_id=os.getenv("WA_PHONE_NUMBER_ID", ""),
        wa_graph_host=os.getenv("WA_GRAPH_HOST", "graph.facebook.com"),
        wa_api_version=os.getenv("WA_API_VERSION", "v21.0"),
        sarvam_api_key=os.getenv("SARVAM_API_KEY", ""),
        sarvam_host=os.getenv("SARVAM_HOST", "api.sarvam.ai"),
        sarvam_stt_model=os.getenv("SARVAM_STT_MODEL", "saaras:v4"),
        sarvam_vision_model=os.getenv("SARVAM_VISION_MODEL", "gemma4"),
        sarvam_chat_model=os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b-conversations"),
        sarvam_tts_model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash"),
        sarvam_tts_speaker=os.getenv("SARVAM_TTS_SPEAKER", ""),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        enable_tts=_env_bool("ENABLE_TTS", True),
        public_base_url=os.getenv("PUBLIC_BASE_URL", "").rstrip("/"),
        sqlite_db_path=os.getenv("SQLITE_DB_PATH", str(BASE_DIR / "havai_state.db")),
    )
