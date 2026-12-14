"""Entity preservation: make sure the LLM "polish" step never silently changes facts.

The most dangerous bug in AI dictation is not a typo. It is the polish step rewriting
"pay 4,500 by Friday" as "pay the amount by the end of the week". The text looks fluent,
so the user sends it without noticing that the facts are gone.

We extract "hard" entities (numbers, times, weekdays, months, emails, URLs) from the raw
transcript and check that every one of them survives into the polished text.

One exception: self-corrections. In "meet at 4, no wait, at 5" the 4 SHOULD disappear.
Entities just before a correction marker are treated as retractable.
"""

from __future__ import annotations

import re
import unicodedata

from app.language import WORD_END, WORD_START

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = [
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
]
# "may" and "march" are also ordinary English words, so they only count when capitalised.
_AMBIGUOUS_MONTHS = {"may", "march"}

_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WORD_RE = re.compile(r"[A-Za-z]+")

# Phrases people use to correct themselves mid-sentence (English, Hinglish, Hindi, Marathi).
# Whisper writes Hinglish speech in Devanagari, so the Devanagari spellings matter even for Hinglish.
CORRECTION_MARKERS = [
    "no wait", "no no", "nahi nahi", "nahin nahin", "i mean", "sorry", "actually",
    "matlab", "wait", "rather", "correction",
    "नहीं नहीं", "नही नही", "नहि नहि", "नाही नाही", "नाहीं नाहीं", "नो नो", "सॉरी", "मतलब",
]


def _marker_pattern(marker: str) -> str:
    # Whisper often puts a comma inside the phrase: "no, wait", "नहीं, नहीं".
    return r"[\s,]+".join(re.escape(word) for word in marker.split())


_CORRECTION_RE = re.compile(
    WORD_START
    + "(" + "|".join(_marker_pattern(m) for m in sorted(CORRECTION_MARKERS, key=len, reverse=True)) + ")"
    + WORD_END,
    re.IGNORECASE,
)
RETRACT_WINDOW_WORDS = 6


# Whisper usually writes spoken numbers as words ("चार बजे"), which a digits-only guard cannot see.
# First the Devanagari spellings (including Whisper's misspellings), then the Roman/English ones.
NUMBER_WORDS: dict[str, tuple[str, str]] = {
    "1": ("एक", "ek one"),
    "2": ("दो दोन", "do don two"),
    "3": ("तीन", "teen tin three"),
    "4": ("चार", "char chaar four"),
    "5": ("पांच पाँच पाच पाज पंच", "paanch panch paach pach five"),
    "6": ("छह छः छे सहा", "chhah chhe chah che chha saha six"),
    "7": ("सात", "saat sat seven"),
    "8": ("आठ", "aath ath eight"),
    "9": ("नौ नऊ", "nau nauu nine"),
    "10": ("दस दहा", "das daha ten"),
    "11": ("ग्यारह अकरा", "gyarah gyaarah akra eleven"),
    "12": ("बारह बारा", "barah baarah bara twelve"),
}
_DEVANAGARI_NUMBERS = {word: digit for digit, (deva, _) in NUMBER_WORDS.items() for word in deva.split()}
# "एक" is also "a" and "दो" is also "give" ("भेज दो"), so they only count right before a unit.
_AMBIGUOUS_NUMBERS = {"एक", "दो"}
_UNITS = r"(?:बजे|बजकर|वाजता|वाजले|किलो|रुपये|रुपए|रुपया|लोग|दिन|दिवस|घंटे|घंटा|तास|मिनट|मिनिटे|पीस)"
# "पांच सौ" is 500 and "साढ़े चार" is 4:30, not 5 and 4. Skip these rather than check the wrong value.
_MULTIPLIERS = r"(?:सौ|सो|शे|हज़?ार|लाख|करोड़?)"
_FRACTIONS = r"(?:साढ़?े|सवा|पौने|पावणे|डेढ़?|ढाई)"
_NUMBER_WORD_RE = re.compile(
    rf"(?P<fraction>{WORD_START}{_FRACTIONS}\s+)?{WORD_START}"
    + "(?P<word>" + "|".join(sorted(_DEVANAGARI_NUMBERS, key=len, reverse=True)) + ")"
    + rf"{WORD_END}(?P<multiplier>\s*{_MULTIPLIERS}{WORD_END})?(?P<unit>(?=\s+{_UNITS}{WORD_END}))?"
)


def normalize_digits(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS)


def _spoken_numbers(text: str) -> set[str]:
    found = set()
    for match in _NUMBER_WORD_RE.finditer(unicodedata.normalize("NFC", text)):
        if match["fraction"] or match["multiplier"]:
            continue
        if match["word"] in _AMBIGUOUS_NUMBERS and match["unit"] is None:
            continue
        found.add(_DEVANAGARI_NUMBERS[match["word"]])
    return found


def _number_is_written_differently(number: str, text: str) -> bool:
    """True if `number` appears as a word ("paanch", "पाँच") or as a full hour ("5:00")."""
    spellings = " ".join(NUMBER_WORDS.get(number, ())).split()
    pattern = "|".join([rf"0?{re.escape(number)}:00", *map(re.escape, spellings)])
    return re.search(rf"{WORD_START}(?:{pattern}){WORD_END}", text, re.IGNORECASE) is not None


def extract_entities(text: str) -> set[str]:
    """Return normalised hard entities, e.g. {"4500", "4:30", "friday", "a@b.com"}."""
    text = normalize_digits(text)
    found: set[str] = set()

    for match in _EMAIL_RE.findall(text):
        found.add(match.lower().rstrip("."))
    for match in _URL_RE.findall(text):
        found.add(match.lower().rstrip(".,"))
    # Remove emails/URLs so their digits are not counted again as numbers.
    stripped = _URL_RE.sub(" ", _EMAIL_RE.sub(" ", text))

    for match in _TIME_RE.findall(stripped):
        found.add(match)
    stripped = _TIME_RE.sub(" ", stripped)

    for match in _NUMBER_RE.findall(stripped):
        number = match.replace(",", "").rstrip(".")
        if number:
            found.add(number)

    found |= _spoken_numbers(stripped)

    for word in _WORD_RE.findall(stripped):
        lower = word.lower()
        if lower in WEEKDAYS:
            found.add(lower)
        elif lower in MONTHS and (lower not in _AMBIGUOUS_MONTHS or word[0].isupper()):
            found.add(lower)
    return found


def retractable_entities(text: str) -> set[str]:
    """Entities that appear in the few words right before a self-correction marker."""
    text = normalize_digits(text)
    retractable: set[str] = set()
    for match in _CORRECTION_RE.finditer(text):
        before_words = text[: match.start()].split()[-RETRACT_WINDOW_WORDS:]
        retractable |= extract_entities(" ".join(before_words))
    return retractable


def _nearest_entity(words: list[str], from_end: bool, numeric: bool | None = None) -> str | None:
    """The entity closest to the marker, searching outwards one word at a time."""
    in_context = extract_entities(" ".join(words))  # rejects partial reads such as the 5 in "पांच सौ"
    for size in range(1, len(words) + 1):
        part = words[-size:] if from_end else words[:size]
        for entity in sorted(extract_entities(" ".join(part)) & in_context):
            if numeric is None or entity[0].isdigit() == numeric:
                return entity
    return None


def find_corrections(text: str) -> list[tuple[str, str]]:
    """(wrong, right) pairs from self-corrections: "4 baje, nahi nahi, 5 baje" gives [("4", "5")]."""
    text = normalize_digits(text)
    pairs = []
    for match in _CORRECTION_RE.finditer(text):
        after = text[match.end() :].split()[:RETRACT_WINDOW_WORDS]
        before = text[: match.start()].split()[-RETRACT_WINDOW_WORDS:]
        right = _nearest_entity(after, from_end=False)
        if right is None:
            continue
        wrong = _nearest_entity(before, from_end=True, numeric=right[0].isdigit())
        if wrong and wrong != right:
            pairs.append((wrong, right))
    return pairs


def contains_number(text: str, number: str) -> bool:
    """True if `number` is in the text as digits, as a word ("paanch") or as a full hour ("5:00")."""
    return number in extract_entities(text) or _number_is_written_differently(number, normalize_digits(text))


def facts_to_check(raw: str) -> list[str]:
    """The facts the guard will insist on. Empty means there was nothing it could check."""
    return sorted(extract_entities(raw) - retractable_entities(raw))


def find_missing_entities(raw: str, polished: str, must_keep: list[str] | None = None) -> list[str]:
    """Entities from the raw transcript (plus any explicit must_keep items) absent in the polished text."""
    required = set(facts_to_check(raw)) | {
        normalize_digits(item).replace(",", "").lower() for item in (must_keep or []) if item.strip()
    }
    polished_entities = extract_entities(polished)
    polished_lower = normalize_digits(polished).replace(",", "").lower()
    missing = []
    for entity in required:
        if entity in polished_entities:
            continue
        # Words (names like "राहुल") may appear with a suffix ("राहुलला"), so allow a substring
        # match. Numbers must match exactly: "4" must not be "found" inside "45".
        if _NUMBER_RE.fullmatch(entity):
            if _number_is_written_differently(entity, polished_lower):
                continue
        elif entity in polished_lower:
            continue
        missing.append(entity)
    return sorted(missing)
