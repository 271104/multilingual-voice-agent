import pytest

from app.entities import extract_entities, facts_to_check, find_corrections, find_missing_entities, retractable_entities


def test_extracts_numbers_times_days_and_emails():
    text = "Pay 4,500 to rahul@example.com by Friday at 4:30. Ref ९९."
    assert extract_entities(text) == {"4500", "rahul@example.com", "friday", "4:30", "99"}


def test_ambiguous_months_need_capital_letter():
    assert "may" not in extract_entities("you may go")
    assert "may" in extract_entities("due in May")


def test_detects_dropped_fact():
    raw = "please pay 4500 rupees by Friday"
    polished = "Please pay the amount by the end of the week."
    assert find_missing_entities(raw, polished) == ["4500", "friday"]


def test_formatting_changes_are_not_flagged():
    assert find_missing_entities("transfer 12500 rupees", "Transfer ₹12,500.") == []


def test_self_correction_allows_retracted_value_to_disappear():
    raw = "let's meet at 4, no wait, at 5 pm"
    assert retractable_entities(raw) == {"4"}
    assert find_missing_entities(raw, "Let's meet at 5 pm.") == []
    assert find_missing_entities(raw, "Let's meet at 4 pm.") == ["5"]


def test_devanagari_self_correction_from_a_real_recording():
    # Whisper's real output. The LLM correctly dropped the 4, but the guard called it a lost fact.
    raw = "कल मीटिंग 4 बजे है, नहीं नहीं पाज बजे"
    assert retractable_entities(raw) == {"4"}
    assert find_missing_entities(raw, "Kal meeting 5 baje hai.") == []


@pytest.mark.parametrize(
    "raw",
    [
        "उद्या मीटिंग 4 वाजता आहे, नाही नाही, 5 वाजता",  # Marathi
        "कल 4 बजे, नहीं, नहीं। 5 बजे",  # comma inside the phrase, danda right after it
        "meet at 4. No, wait, at 5",
    ],
)
def test_correction_markers_across_languages_and_punctuation(raw):
    assert find_missing_entities(raw, "5") == []
    assert find_missing_entities(raw, "4") == ["5"]


def test_spoken_number_words_are_checked():
    raw = "गल मिटिंग चार बची है, नहीं नहीं पाच बची"  # real recording: no digits at all
    assert facts_to_check(raw) == ["5"]
    for kept in ("Kal meeting 5 baje hai.", "Kal meeting paanch baje hai.", "कल मीटिंग पाँच बजे है।", "Meeting at 5:00."):
        assert find_missing_entities(raw, kept) == []
    assert find_missing_entities(raw, "Kal meeting aaj baje hai.") == ["5"]
    assert find_missing_entities(raw, "Kal meeting 5:30 baje hai.") == ["5"]


@pytest.mark.parametrize(
    "text, facts",
    [
        ("राहुल को रिपोर्ट भेज दो", []),  # दो = "give", not 2
        ("एक बात बोलनी थी", []),  # एक = "a", not 1
        ("दो बजे मिलते हैं", ["2"]),
        ("पांच सौ रुपये भेज दो", []),  # 500, not 5
        ("साढ़े चार बजे आना", []),  # 4:30, not 4
        ("विचार अच्छा है", []),  # चार inside another word
    ],
)
def test_ambiguous_number_words(text, facts):
    assert facts_to_check(text) == facts


@pytest.mark.parametrize(
    "text, pairs",
    [
        ("गल मिटिंग चार बची है, नहीं नहीं पाच बची", [("4", "5")]),
        ("meeting Monday ko hai, nahi nahi, Tuesday ko", [("monday", "tuesday")]),
        ("Friday ko 4 baje, nahi nahi, 5 baje", [("4", "5")]),  # Friday is not corrected
        ("दो बजे, नहीं नहीं, तीन बजे", [("2", "3")]),
        ("चार रुपये, नहीं नहीं, पांच सौ रुपये", []),  # 500 is not understood, so claim nothing
        ("actually 5 kilo chawal lana", []),
    ],
)
def test_find_corrections(text, pairs):
    assert find_corrections(text) == pairs


def test_single_negation_is_not_a_correction():
    # "The meeting is not at 4, it is at 5" style sentences must keep both facts.
    assert find_missing_entities("मीटिंग 4 बजे नहीं है, 5 बजे है", "Meeting 5 baje hai.") == ["4"]


def test_numbers_must_match_exactly_but_names_may_have_suffixes():
    assert find_missing_entities("call at 4", "Call at 45.") == ["4"]
    assert find_missing_entities("", "राहुलला सांग", must_keep=["राहुल"]) == []
