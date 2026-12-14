"""Invented-number check: did the LLM write a number that Whisper never heard?

app/entities.py catches facts that go MISSING. This catches the opposite. Found in a real recording:
the speaker said "time pe", Whisper heard "ताईन पे", and the LLM wrote "10 pe".

The hard part is not flagging good repairs. Whisper misspells numbers ("पाछ" for पाच, "तीं" for तीन),
and the LLM is right to turn those into 5 and 3. So a number counts as heard if the transcript has:
  * the same digits, also when split up ("4.30" supports "4:30");
  * a number word for it, in Hindi, Marathi, English or Roman script;
  * a near-miss of such a word: same first letter and at most one letter different.
When the transcript has a word we cannot calculate with ("पांच सौ", "साढ़े चार"), the check lets the
number through: a false alarm would throw away a correct sentence.
"""

from __future__ import annotations

import re
import unicodedata

from app.entities import NUMBER_WORDS, extract_entities, normalize_digits

# 13 to 99, in order. Hindi and Marathi have a separate word for each one.
_HINDI_13_TO_99 = """
तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस
बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस
तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस
चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास
पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ
साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर
सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी
अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी
नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे
""".split()
_MARATHI_13_TO_99 = """
तेरा चौदा पंधरा सोळा सतरा अठरा एकोणीस
वीस एकवीस बावीस तेवीस चोवीस पंचवीस सव्वीस सत्तावीस अठ्ठावीस एकोणतीस
तीस एकतीस बत्तीस तेहतीस चौतीस पस्तीस छत्तीस सदतीस अडतीस एकोणचाळीस
चाळीस एक्केचाळीस बेचाळीस त्रेचाळीस चव्वेचाळीस पंचेचाळीस सेहेचाळीस सत्तेचाळीस अठ्ठेचाळीस एकोणपन्नास
पन्नास एक्कावन्न बावन्न त्रेपन्न चोपन्न पंचावन्न छप्पन्न सत्तावन्न अठ्ठावन्न एकोणसाठ
साठ एकसष्ट बासष्ट त्रेसष्ट चौसष्ट पासष्ट सहासष्ट सदुसष्ट अडुसष्ट एकोणसत्तर
सत्तर एक्काहत्तर बाहत्तर त्र्याहत्तर चौऱ्याहत्तर पंच्याहत्तर शहात्तर सत्त्याहत्तर अठ्ठ्याहत्तर एकोणऐंशी
ऐंशी एक्याऐंशी ब्याऐंशी त्र्याऐंशी चौऱ्याऐंशी पंच्याऐंशी शहाऐंशी सत्त्याऐंशी अठ्ठ्याऐंशी एकोणनव्वद
नव्वद एक्क्याण्णव ब्याण्णव त्र्याण्णव चौऱ्याण्णव पंच्याण्णव शहाण्णव सत्त्याण्णव अठ्ठ्याण्णव नव्व्याण्णव
""".split()
# English numbers as Whisper writes them inside Hindi ("फाइव बजे").
_ENGLISH_IN_DEVANAGARI = {
    "1": "वन", "2": "टू", "3": "थ्री", "4": "फोर", "5": "फाइव फीव", "6": "सिक्स", "7": "सेवन",
    "8": "एट", "9": "नाइन", "10": "टेन", "11": "इलेवन", "12": "ट्वेल्व", "20": "ट्वेंटी", "30": "थर्टी",
}
_LATIN_OVER_12 = {
    "13": "thirteen", "14": "fourteen", "15": "fifteen pandrah", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen", "20": "twenty bees", "25": "pachees", "30": "thirty tees",
    "40": "forty chalis", "50": "fifty pachas", "60": "sixty", "70": "seventy", "80": "eighty", "90": "ninety",
}
_MULTIPLIER_WORDS = set(
    "सौ सो शे हज़ार हजार लाख करोड़ करोड हंड्रेड थाउज़ेंड थाउजेंड sau hazaar hazar hundred thousand lakh lakhs crore crores k".split()
)
_FRACTION_WORDS = set(
    "साढ़े साढे साडे सवा सव्वा पौने पावणे डेढ़ डेढ दीड ढाई अडीच आधा अर्धा half quarter saade sadhe sava paune dedh dhai".split()
)


def _build_word_table() -> dict[str, set[str]]:
    table: dict[str, set[str]] = {}

    def add(words: str, number: str) -> None:
        for word in unicodedata.normalize("NFC", words).split():
            table.setdefault(word, set()).add(number)

    for number, (devanagari, latin) in NUMBER_WORDS.items():
        add(f"{devanagari} {latin}", number)
    for words in (_HINDI_13_TO_99, _MARATHI_13_TO_99):
        for number, word in enumerate(words, start=13):
            add(word, str(number))
    for extra in (_ENGLISH_IN_DEVANAGARI, _LATIN_OVER_12):
        for number, words in extra.items():
            add(words, number)
    return table


_WORD_TABLE = _build_word_table()
_TENS = {"20", "30", "40", "50", "60", "70", "80", "90"}
_TOKEN_RE = re.compile(r"\d[\d,]*|(?:[^\W\d_]|[\u0900-\u0963])+")


def _within_one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1 :] == b[i + 1 :] or a[i:] == b[i + 1 :] or a[i + 1 :] == b[i:]


def _numbers_for_word(word: str) -> set[str]:
    if word in _WORD_TABLE:
        return _WORD_TABLE[word]
    if word.isascii():
        return set()  # Roman near-misses hit ordinary words ("time"/"tin", "there"/"three")
    return {
        number
        for spelling, numbers in _WORD_TABLE.items()
        if spelling[0] == word[0] and _within_one_edit(spelling, word)
        for number in numbers
    }


def _digits(number: str) -> str:
    return re.sub(r"\D", "", number)


def find_invented_numbers(raw: str, polished: str) -> list[str]:
    """Numbers in `polished` that nothing in the transcript `raw` supports."""
    written = sorted(entity for entity in extract_entities(polished) if re.fullmatch(r"\d[\d.:]*", entity))
    if not written:
        return []

    tokens = _TOKEN_RE.findall(unicodedata.normalize("NFC", normalize_digits(raw)).lower())
    has_multiplier = any(token in _MULTIPLIER_WORDS for token in tokens)
    has_fraction = any(token in _FRACTION_WORDS for token in tokens)
    heard = [{_digits(t)} if t[0].isdigit() else _numbers_for_word(t) for t in tokens]
    heard = [numbers for numbers in heard if numbers]

    supported = set().union(*heard)
    joined = {""}  # digits spoken or written in pieces: "4.30", "nine eight seven"
    for numbers in heard:
        joined = {""} | {prefix + number for prefix in joined for number in numbers}
        supported |= joined
    for tens, units in zip(heard, heard[1:]):  # "twenty five"
        supported |= {str(int(t) + int(u)) for t in tens for u in units if t in _TENS and len(u) == 1}

    def is_heard(number: str) -> bool:
        if _digits(number) in supported or (number.endswith(":00") and _digits(number[:-3]).lstrip("0") in supported):
            return True
        if has_multiplier and float(number.replace(":", ".")) >= 100:
            return True
        return has_fraction and re.search(r"(?:^|[:.])(?:30|15|45|5|25|75)$", number) is not None

    return [number for number in written if not is_heard(number)]
