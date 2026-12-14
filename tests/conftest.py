"""Shared fakes. Every test runs offline: no Whisper model, no Groq, no edge-tts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.llm import LLMError  # noqa: E402
from app.pipeline import Services  # noqa: E402
from app.stt import Transcription  # noqa: E402


class FakeSTT:
    """Returns a preset transcription, whatever audio it receives."""

    def __init__(self, text: str = "hello world", language: str = "en", probability: float = 0.95):
        self.text, self.language, self.probability = text, language, probability
        self.calls: list[str | None] = []

    def transcribe(self, audio_bytes: bytes, language_hint: str | None = None) -> Transcription:
        self.calls.append(language_hint)
        lang = language_hint or self.language
        return Transcription(
            text=self.text,
            language=lang,
            language_probability=self.probability,
            candidates=[(lang, self.probability)],
            raw_top_language=lang,
            duration_s=1.5,
        )


class FakeLLM:
    """Replies with queued responses in order, and records every prompt it received."""

    def __init__(self, *responses: str, fail: bool = False, rate_limited: bool = False):
        self.responses = list(responses)
        self.rate_limited = rate_limited
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    async def complete(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
        self.calls.append((system, user))
        if self.fail:
            raise LLMError("boom", rate_limited=self.rate_limited)
        return self.responses.pop(0) if self.responses else user


class FakeTTS:
    mime_type = "audio/mpeg"

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def synthesize(self, text: str, language_label: str) -> bytes:
        self.calls.append((text, language_label))
        return b"ID3-fake-mp3"


@pytest.fixture
def make_services(tmp_path):
    def _make(stt=None, llm=None, tts=None, **settings_overrides) -> Services:
        settings = Settings(groq_api_key="", rag_api_url="", eval_dir=str(tmp_path), **settings_overrides)
        return Services(settings=settings, stt=stt or FakeSTT(), llm=llm, tts=tts)

    return _make
