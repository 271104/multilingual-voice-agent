"""Tests WhisperSTT's decision logic with a stub in place of the real Whisper model."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.stt import EmptyAudioError, WhisperSTT, create_stt


class StubWhisperModel:
    def __init__(self, language_probs, outputs):
        self.language_probs = language_probs  # what detect_language returns
        self.outputs = outputs  # language -> (text, avg_logprob)
        self.decoded_with: list[str] = []

    def detect_language(self, audio, vad_filter=False):
        return self.language_probs[0][0], self.language_probs[0][1], self.language_probs

    def transcribe(self, audio, language=None, **kwargs):
        self.decoded_with.append(language)
        text, logprob = self.outputs.get(language, ("", -5.0))
        segments = [SimpleNamespace(text=text, avg_logprob=logprob)] if text else []
        return iter(segments), SimpleNamespace(language=language)


def make_stt(model, seconds=2.0, **kwargs) -> WhisperSTT:
    stt = WhisperSTT(allowed_languages=["en", "hi", "mr"], **kwargs)
    stt._model = model
    stt._decode_audio = lambda _: np.zeros(int(16_000 * seconds), dtype=np.float32)
    return stt


def test_unsupported_top_language_is_constrained_away():
    model = StubWhisperModel(
        [("ne", 0.7), ("mr", 0.25), ("hi", 0.05)],
        {"mr": ("मला उद्या ऑफिसला जायचं आहे", -0.3)},
    )
    result = make_stt(model).transcribe(b"x")
    assert result.raw_top_language == "ne"  # Whisper's raw guess was Nepali
    assert result.language == "mr"
    assert result.language_probability == pytest.approx(0.8333, abs=1e-3)
    assert model.decoded_with == ["mr"]  # confident enough: no dual decode


def test_close_call_decodes_both_and_keeps_the_more_confident_transcript():
    model = StubWhisperModel(
        [("hi", 0.50), ("mr", 0.45), ("en", 0.05)],
        {"hi": ("मला उद्या ऑफिसला जायचे है", -0.9), "mr": ("मला उद्या ऑफिसला जायचं आहे", -0.25)},
    )
    result = make_stt(model).transcribe(b"x")
    assert model.decoded_with == ["hi", "mr"]
    assert result.dual_decoded and result.language == "mr"


def test_language_hint_skips_detection():
    model = StubWhisperModel([("en", 1.0)], {"hi": ("कल मीटिंग है", -0.2)})
    result = make_stt(model).transcribe(b"x", language_hint="hi")
    assert result.language == "hi" and model.decoded_with == ["hi"]


def test_too_short_or_silent_audio_is_rejected():
    model = StubWhisperModel([("en", 1.0)], {})
    with pytest.raises(EmptyAudioError):
        make_stt(model, seconds=0.1).transcribe(b"x")
    with pytest.raises(EmptyAudioError):
        make_stt(model).transcribe(b"x")  # VAD removed everything: no segments


def make_stt_with_marathi_model(general, marathi) -> WhisperSTT:
    stt = make_stt(general, language_models={"mr": "models/marathi"})
    stt._loaded_language_models["mr"] = marathi
    return stt


def test_marathi_is_transcribed_by_the_marathi_model():
    general = StubWhisperModel([("mr", 0.9), ("hi", 0.1)], {"mr": ("wrong", -0.9)})
    marathi = StubWhisperModel([], {"mr": ("मला उद्या ऑफिसला जायचं आहे", -0.2)})
    for hint in (None, "mr"):  # detected, or chosen in the dropdown
        result = make_stt_with_marathi_model(general, marathi).transcribe(b"x", hint)
        assert result.text == "मला उद्या ऑफिसला जायचं आहे" and result.model == "marathi"
    assert general.decoded_with == []


def test_other_languages_keep_the_general_model():
    general = StubWhisperModel([("hi", 0.9), ("mr", 0.1)], {"hi": ("कल मीटिंग है", -0.2)})
    marathi = StubWhisperModel([], {})
    result = make_stt_with_marathi_model(general, marathi).transcribe(b"x")
    assert result.model == "small" and marathi.decoded_with == []


def test_missing_marathi_model_falls_back_to_the_general_one(tmp_path):
    assert create_stt(Settings(whisper_marathi_model=str(tmp_path / "nothing"))).language_models == {}
    (tmp_path / "model.bin").write_bytes(b"")
    assert create_stt(Settings(whisper_marathi_model=str(tmp_path))).language_models == {"mr": str(tmp_path)}
    assert create_stt(Settings(whisper_marathi_model=str(tmp_path)), use_marathi_model=False).language_models == {}
