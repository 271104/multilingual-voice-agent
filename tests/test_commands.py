import asyncio

import pytest

from app.commands import apply_command, detect_command, split_trailing_command
from tests.conftest import FakeLLM


@pytest.mark.parametrize(
    "utterance, intent",
    [
        ("make this more formal", "formal"),
        ("isko formal bana do", "formal"),
        ("make it shorter", "shorter"),
        ("isko English mein translate karo", "translate_en"),
        ("delete the last sentence", "delete_last"),
        ("Undo that.", "delete_last"),
        # What Whisper small really wrote for spoken Hindi/Hinglish commands:
        ("इसको फोमल बनादो.", "formal"),
        ("इसको चोटा करदो.", "shorter"),
        ("इसको इंगलिश में करदो", "translate_en"),
        ("पिछला सेंटिन्स हता दो", "delete_last"),
        # Standard spellings and mixed script:
        ("इसको फ़ॉर्मल बना दो।", "formal"),
        ("इसको थोड़ा छोटा कर दो", "shorter"),
        ("इसको English में ट्रांसलेट करो", "translate_en"),
        ("इसको formal बना दो", "formal"),
        ("ग्रामर ठीक करो", "fix_grammar"),
    ],
)
def test_detects_commands(utterance, intent):
    match = detect_command(utterance)
    assert match.is_command and match.intent == intent


@pytest.mark.parametrize(
    "utterance",
    [
        "Make sure you send this file to the client.",
        "This is a formal invitation for the annual meeting.",
        "Please remove my name from the mailing list.",
        "kal meeting hai please sab log time pe aa jana",
        "make this more formal because the client is very senior and expects a proper email",
        "ये छोटा सा काम कर दो प्लीज",
        "राहुल को रिपोर्ट भेज दो और काम खत्म कर दो",
        "मुझसे हिंदी में बात करो",
        "फॉर्मल ड्रेस का इंतजाम कर दो",
        "मेरा नाम लिस्ट से हटा दो",
        "कल मीटिंग 4 बजे है, नहीं नहीं 5 बजे",
    ],
)
def test_ordinary_dictation_is_not_a_command(utterance):
    assert not detect_command(utterance).is_command


@pytest.mark.parametrize(
    "utterance, dictated, intent",
    [
        ("गल मिटिंग चार बची है, नहीं नहीं पाच बची, इसको फोरमल बनादो.", "गल मिटिंग चार बची है, नहीं नहीं पाच बची", "formal"),
        ("kal meeting 5 baje hai isko formal bana do", "kal meeting 5 baje hai", "formal"),
        ("रिपोर्ट रेडी है। इसको इंग्लिश में कर दो", "रिपोर्ट रेडी है।", "translate_en"),
    ],
)
def test_command_at_the_end_of_a_dictation(utterance, dictated, intent):
    assert split_trailing_command(utterance) == (dictated, intent)


@pytest.mark.parametrize(
    "utterance",
    [
        "रिपोर्ट रेडी है, इसको राहुल को भेज दो",
        "इसको फॉर्मल बना दो, फिर राहुल को भेज दो",  # the command is not last
        "कल मीटिंग है, राहुल आएगा, इसको हटा दो",  # never delete what was just said
        "The report is long, make it shorter.",
    ],
)
def test_no_trailing_command(utterance):
    assert split_trailing_command(utterance) == (utterance, None)


def test_delete_last_sentence_needs_no_llm():
    text = "Hi team. The report is ready. Ignore this line."
    assert asyncio.run(apply_command("delete_last", text, None)) == "Hi team. The report is ready."


def test_edit_command_uses_llm_and_protects_facts():
    llm = FakeLLM("Dear team, the report will be ready by Friday.")
    out = asyncio.run(apply_command("formal", "report friday tak ready hoga", llm))
    assert out == "Dear team, the report will be ready by Friday."
    assert "Keep every number" in llm.calls[0][0]


def test_edits_keep_the_language_unless_asked_to_translate():
    llm = FakeLLM("a", "b")
    asyncio.run(apply_command("formal", "kal meeting hai", llm))
    asyncio.run(apply_command("translate_en", "kal meeting hai", llm))
    assert "Do not translate" in llm.calls[0][0]
    assert "Do not translate" not in llm.calls[1][0]
