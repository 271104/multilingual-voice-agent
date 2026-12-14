"""Speech-to-text with faster-whisper, plus constrained language detection.

Whisper decodes a language token first (e.g. <|hi|>), and it assigns a probability to all
~99 languages it knows. For an Indian app that is a liability: short or noisy Marathi clips
get labelled as Hindi, Nepali or even Sanskrit. We fix that in two steps:

1. Constrain: keep only the languages the app supports, then renormalise the probabilities.
2. Disambiguate: if the top two allowed languages are close (e.g. hi 0.48 vs mr 0.41),
   transcribe with BOTH and keep the transcript the model is more confident in
   (higher average log-probability per token). Off by default: it did not help on my recordings.

Marathi has its own model. Whisper small got 98% of Marathi words wrong on my clips; the same-size
model fine-tuned on Marathi got 50%. The general model detects the language, then Marathi audio is
transcribed by the Marathi model.
"""

from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.config import Settings

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000  # Whisper is trained on 16 kHz mono audio.
MIN_AUDIO_SECONDS = 0.3


class EmptyAudioError(ValueError):
    """Raised when the recording is too short or has no speech."""


class ModelLoadError(RuntimeError):
    """Raised when the Whisper model cannot be downloaded or loaded."""


@dataclass
class Transcription:
    text: str
    language: str  # the Whisper language code we decoded with
    language_probability: float  # renormalised over the allowed languages
    candidates: list[tuple[str, float]] = field(default_factory=list)  # top allowed languages
    raw_top_language: str = ""  # Whisper's unconstrained top guess, kept for evaluation
    dual_decoded: bool = False
    avg_logprob: float = 0.0
    duration_s: float = 0.0
    model: str = ""  # which model wrote the text


class SpeechToTextEngine(Protocol):
    def transcribe(self, audio_bytes: bytes, language_hint: str | None = None) -> Transcription: ...


def constrain_language_probs(
    all_probs: list[tuple[str, float]], allowed: list[str]
) -> list[tuple[str, float]]:
    """Keep only allowed languages and renormalise so they sum to 1. Sorted high to low."""
    kept = [(lang, prob) for lang, prob in all_probs if lang in allowed]
    total = sum(prob for _, prob in kept)
    if not kept or total <= 0:
        # Nothing allowed scored at all; fall back to the first allowed language.
        return [(allowed[0], 1.0)]
    return sorted(((lang, prob / total) for lang, prob in kept), key=lambda x: x[1], reverse=True)


class WhisperSTT:
    """Thin wrapper around faster_whisper.WhisperModel. The model loads lazily on first use."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        allowed_languages: list[str] | None = None,
        ambiguity_margin: float = 0.25,
        dual_decode_on_ambiguity: bool = True,
        language_models: dict[str, str] | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.allowed_languages = allowed_languages or ["en", "hi", "mr"]
        self.ambiguity_margin = ambiguity_margin
        self.dual_decode_on_ambiguity = dual_decode_on_ambiguity
        self.language_models = language_models or {}  # language -> model folder, e.g. {"mr": "models/..."}
        self._model = None
        self._loaded_language_models: dict[str, object] = {}
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            with self._lock:  # two concurrent first requests must not load the model twice
                if self._model is None:
                    self._model = self._load(self.model_size)
        return self._model

    def _load(self, name: str):
        from faster_whisper import WhisperModel  # imported lazily so tests don't need it

        logger.info("Loading Whisper '%s' on %s (%s)", name, self.device, self.compute_type)
        try:
            return WhisperModel(name, device=self.device, compute_type=self.compute_type)
        except Exception as exc:  # network errors, bad model name, unsupported compute type...
            raise ModelLoadError(
                f"Could not load Whisper '{name}'. The first run downloads it from "
                f"Hugging Face, so check your internet connection. Details: {exc}"
            ) from exc

    def _model_for(self, language: str):
        """The language's own model if it has one, otherwise the general model."""
        path = self.language_models.get(language)
        if path is None:
            return self.model
        with self._lock:
            if language not in self._loaded_language_models:
                self._loaded_language_models[language] = self._load(path)
        return self._loaded_language_models[language]

    def _model_name(self, language: str) -> str:
        path = self.language_models.get(language)
        return Path(path).name if path else self.model_size

    def preload(self) -> None:
        """Load every model now, so the first recording is not slow."""
        _ = self.model
        for language in self.language_models:
            self._model_for(language)

    def _decode_audio(self, audio_bytes: bytes):
        from faster_whisper import decode_audio  # uses PyAV, which bundles ffmpeg: no install needed

        return decode_audio(io.BytesIO(audio_bytes), sampling_rate=SAMPLE_RATE)

    def _detect(self, audio) -> list[tuple[str, float]]:
        _, _, all_probs = self.model.detect_language(audio=audio, vad_filter=True)
        return all_probs

    def _decode(self, audio, language: str) -> tuple[str, float]:
        segments, _ = self._model_for(language).transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=5,
            vad_filter=True,  # Silero VAD drops silence, which stops Whisper "hallucinating" text
            condition_on_previous_text=False,  # avoids repetition loops on short clips
        )
        segments = list(segments)  # transcribe() is lazy; the real work happens here
        if not segments:
            return "", float("-inf")
        text = " ".join(seg.text.strip() for seg in segments).strip()
        avg_logprob = sum(seg.avg_logprob for seg in segments) / len(segments)
        return text, avg_logprob

    def transcribe(self, audio_bytes: bytes, language_hint: str | None = None) -> Transcription:
        audio = self._decode_audio(audio_bytes)
        duration = len(audio) / SAMPLE_RATE
        if duration < MIN_AUDIO_SECONDS:
            raise EmptyAudioError("Recording is too short.")

        if language_hint and language_hint in self.allowed_languages:
            text, logprob = self._decode(audio, language_hint)
            if not text:
                raise EmptyAudioError("No speech detected.")
            return Transcription(
                text=text,
                language=language_hint,
                language_probability=1.0,
                candidates=[(language_hint, 1.0)],
                raw_top_language=language_hint,
                avg_logprob=logprob,
                duration_s=duration,
                model=self._model_name(language_hint),
            )

        all_probs = self._detect(audio)
        raw_top = all_probs[0][0] if all_probs else ""
        candidates = constrain_language_probs(all_probs, self.allowed_languages)
        best_lang, best_prob = candidates[0]

        text, logprob = self._decode(audio, best_lang)
        dual = False

        if (
            self.dual_decode_on_ambiguity
            and len(candidates) > 1
            and best_prob - candidates[1][1] < self.ambiguity_margin
        ):
            second_lang, second_prob = candidates[1]
            alt_text, alt_logprob = self._decode(audio, second_lang)
            dual = True
            if alt_text and alt_logprob > logprob:
                logger.info("Dual decode chose %s over %s", second_lang, best_lang)
                text, logprob, best_lang, best_prob = alt_text, alt_logprob, second_lang, second_prob

        if not text:
            raise EmptyAudioError("No speech detected.")

        return Transcription(
            text=text,
            language=best_lang,
            language_probability=round(best_prob, 4),
            candidates=[(lang, round(prob, 4)) for lang, prob in candidates[:3]],
            raw_top_language=raw_top,
            dual_decoded=dual,
            avg_logprob=round(logprob, 4),
            duration_s=round(duration, 2),
            model=self._model_name(best_lang),
        )


def create_stt(settings: Settings, model_size: str | None = None, use_marathi_model: bool = True) -> WhisperSTT:
    """Build the engine from settings. Shared by the app and the evaluator, so both measure the same thing."""
    language_models = {}
    if use_marathi_model and settings.whisper_marathi_model:
        folder = Path(__file__).resolve().parent.parent / settings.whisper_marathi_model
        if (folder / "model.bin").exists():
            language_models["mr"] = str(folder)
        else:
            logger.warning("Marathi model not found at %s: using the general model. "
                           "Run scripts/get_marathi_model.py to get it.", folder)
    return WhisperSTT(
        model_size=model_size or settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        allowed_languages=settings.allowed_languages,
        ambiguity_margin=settings.ambiguity_margin,
        dual_decode_on_ambiguity=settings.dual_decode_on_ambiguity,
        language_models=language_models,
    )
