"""Application settings, read from environment variables (and a local .env file).

Every tunable knob lives here so the rest of the code never calls os.getenv directly.
That makes the app easy to configure in Docker and easy to override in tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- Speech-to-text (faster-whisper) ---
    whisper_model: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "small"))
    # A separate model for Marathi (see scripts/get_marathi_model.py). Empty or missing = use whisper_model.
    whisper_marathi_model: str = field(
        default_factory=lambda: os.getenv("WHISPER_MARATHI_MODEL", "models/whisper-small-marathi-ct2")
    )
    whisper_device: str = field(default_factory=lambda: os.getenv("WHISPER_DEVICE", "cpu"))
    # int8 = 8-bit quantised weights: ~4x smaller and much faster on CPU than float32.
    whisper_compute_type: str = field(default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "int8"))
    # Whisper knows ~99 languages; we only accept these. See stt.constrain_language_probs.
    allowed_languages: list[str] = field(
        default_factory=lambda: _env_list("ALLOWED_LANGUAGES", "en,hi,mr,ta,te,bn,gu,kn")
    )
    # If the top-2 allowed languages are closer than this, decode with both and keep the better one.
    ambiguity_margin: float = field(default_factory=lambda: float(os.getenv("AMBIGUITY_MARGIN", "0.25")))
    dual_decode_on_ambiguity: bool = field(default_factory=lambda: _env_bool("DUAL_DECODE_ON_AMBIGUITY", False))
    preload_model: bool = field(default_factory=lambda: _env_bool("PRELOAD_MODEL", False))

    # --- LLM (Groq, OpenAI-compatible API) ---
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    # llama-3.3-70b-versatile was shut down by Groq on 16 Aug 2026; gpt-oss-120b is Groq's recommended replacement.
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    # gpt-oss models "think" before answering. "low" keeps dictation fast. Leave empty for non-reasoning models.
    groq_reasoning_effort: str = field(default_factory=lambda: os.getenv("GROQ_REASONING_EFFORT", "low"))
    # Takes over while the main model is rate-limited. Leave empty to turn this off.
    groq_fallback_model: str = field(default_factory=lambda: os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b"))
    groq_base_url: str = field(
        default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    )
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "30")))

    # --- Optional RAG backend (e.g. Enterprise-Agentic-RAG) for Voice Agent mode ---
    rag_api_url: str = field(default_factory=lambda: os.getenv("RAG_API_URL", ""))
    rag_query_field: str = field(default_factory=lambda: os.getenv("RAG_QUERY_FIELD", "question"))
    # Dotted path into the JSON response, e.g. "answer" or "data.answer".
    rag_answer_field: str = field(default_factory=lambda: os.getenv("RAG_ANSWER_FIELD", "answer"))
    rag_timeout_s: float = field(default_factory=lambda: float(os.getenv("RAG_TIMEOUT_S", "30")))

    # --- Text-to-speech (edge-tts) ---
    tts_enabled: bool = field(default_factory=lambda: _env_bool("TTS_ENABLED", True))

    # --- Dataset recorder ---
    eval_dir: str = field(default_factory=lambda: os.getenv("EVAL_DIR", "eval"))


@lru_cache
def get_settings() -> Settings:
    return Settings()
