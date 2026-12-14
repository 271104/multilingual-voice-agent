import pytest

from app.numbers import _HINDI_13_TO_99, _MARATHI_13_TO_99, find_invented_numbers


def test_invented_number_from_a_real_recording():
    raw = "कल मिٹिंग है प्लीज सब लोग ताईन पे आजाना"  # the speaker said "time pe"
    assert find_invented_numbers(raw, "Kal meeting hai please sab log 10 pe aajana") == ["10"]


@pytest.mark.parametrize(
    "raw, polished",
    [
        ("प्रिया को बोलो की कलाईंट कोल पाछ भजे है", "Client call 5 baje hai"),  # real misspelling of पाच
        ("तीं किलो चावल लाना अच्छूली पाच किलो", "3 kilo, 5 kilo"),  # real misspelling of तीन
        ("The meeting has been moved to 4.30", "The meeting has been moved to 4:30."),
        ("पांच बजे आना", "5:00 baje aana"),
        ("साढ़े चार बजे आना", "4:30 baje aana"),
        ("पांच सौ रुपये", "500 rupees"),
        ("पच्चीस किलो", "25 kilo"),
        ("पंचवीस किलो", "25 kilo"),
        ("order twenty five units", "Order 25 units."),
        ("my code is nine eight seven six", "My code is 9876."),
        ("transfer 12500 rupees", "Transfer ₹12,500."),
        ("फाइव बजे", "5 baje"),
    ],
)
def test_good_number_repairs_are_allowed(raw, polished):
    assert find_invented_numbers(raw, polished) == []


@pytest.mark.parametrize(
    "raw, polished, invented",
    [
        ("पांच बजे आना", "6 baje aana", ["6"]),
        ("come there in time", "Come at 3.", ["3"]),  # Roman near-misses do not count
        ("बस कल आना", "Kal 10 baje aana", ["10"]),  # बस is one letter from दस, but starts differently
    ],
)
def test_unsupported_numbers_are_flagged(raw, polished, invented):
    assert find_invented_numbers(raw, polished) == invented


def test_number_tables_are_complete():
    for table in (_HINDI_13_TO_99, _MARATHI_13_TO_99):
        assert len(table) == 87 == len(set(table))
