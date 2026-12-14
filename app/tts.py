"""Text-to-speech with edge-tts (Microsoft Edge's neural voices, free, no API key).

The trade-off: it needs internet and is a cloud dependency. For production you would
self-host a TTS model or pay for a low-latency provider; for a portfolio demo it gives
natural Indian-language voices at zero cost.
"""

from __future__ import annotations

from typing import Protocol

VOICES: dict[str, str] = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
    "hinglish": "hi-IN-SwaraNeural",  # Hindi voices read Devanagari + English words well
    "mr": "mr-IN-AarohiNeural",
    "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural",
    "bn": "bn-IN-TanishaaNeural",
    "gu": "gu-IN-DhwaniNeural",
    "kn": "kn-IN-SapnaNeural",
}


class TTSEngine(Protocol):
    async def synthesize(self, text: str, language_label: str) -> bytes: ...


class EdgeTTS:
    mime_type = "audio/mpeg"

    async def synthesize(self, text: str, language_label: str) -> bytes:
        import edge_tts  # lazy import: tests and dictation mode don't need it

        voice = VOICES.get(language_label, VOICES["en"])
        audio = bytearray()
        # stream() yields audio chunks as they are generated, plus word-boundary metadata we skip.
        async for chunk in edge_tts.Communicate(text, voice).stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
        return bytes(audio)
