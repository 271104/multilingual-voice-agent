import pytest

from app.language import classify_code_mix, resolve_target_script, script_consistency, script_profile
from app.stt import constrain_language_probs


def test_constrain_drops_unsupported_languages_and_renormalises():
    # Raw Whisper output for a Marathi clip that it thinks is probably Nepali.
    raw = [("ne", 0.40), ("hi", 0.30), ("mr", 0.20), ("sa", 0.10)]
    result = constrain_language_probs(raw, ["en", "hi", "mr"])
    assert [lang for lang, _ in result] == ["hi", "mr"]
    assert sum(p for _, p in result) == pytest.approx(1.0)
    assert result[0][1] == pytest.approx(0.6)


def test_constrain_falls_back_when_nothing_allowed_scored():
    assert constrain_language_probs([("fr", 1.0)], ["en", "hi"]) == [("en", 1.0)]


def test_script_profile_ignores_punctuation_and_counts_matras():
    profile = script_profile("कल meeting है।")
    assert profile["latin"] == 7
    assert profile["devanagari"] == 4  # क ल ह ै  (the danda । is punctuation)


@pytest.mark.parametrize(
    "text, whisper_lang, expected",
    [
        ("kal meeting hai, please sab time pe aa jana", "en", "hinglish"),
        ("Please send the report to Priya by Friday", "en", "en"),
        ("कल meeting है please confirm करो", "hi", "hinglish"),
        ("मुझे कल तक रिपोर्ट भेज दो", "hi", "hi"),
        ("मला उद्या ऑफिसला जायचं आहे", "mr", "mr"),
    ],
)
def test_classify_code_mix(text, whisper_lang, expected):
    assert classify_code_mix(text, whisper_lang) == expected


def test_script_consistency():
    assert script_consistency("kal meeting hai", "latin") == 1.0
    assert script_consistency("कल meeting है", "latin") == pytest.approx(7 / 11)
    assert script_consistency("4500", "devanagari") == 1.0  # digits only: nothing to be inconsistent


@pytest.mark.parametrize(
    "target, label, expected",
    [("auto", "hinglish", "latin"), ("auto", "mr", "devanagari"), ("native", "hinglish", "devanagari"),
     ("native", "en", "latin"), ("latin", "hi", "latin"), ("auto", "ta", "tamil")],
)
def test_resolve_target_script(target, label, expected):
    assert resolve_target_script(target, label) == expected
