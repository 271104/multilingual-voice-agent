"""Command vs. dictation routing.

In voice typing, "isko formal bana do" ("make this formal") must be EXECUTED on the
previous text, not typed into the message. Getting this wrong in either direction is bad:
  * a missed command types "make this more formal" into your email;
  * a false positive rewrites your text when you were just dictating
    "make sure you send this to the client".

We use transparent rules rather than an LLM call, because routing happens on every
utterance and must be fast and predictable. A command needs ALL of:
  1. at most MAX_COMMAND_WORDS words (commands are short);
  2. an edit verb at the start (make/rewrite/translate...) OR a Hinglish edit verb
     anywhere (bana do / karo / likho...);
  3. a known intent keyword (formal, shorter, translate, delete...).

Whisper writes spoken Hinglish in Devanagari ("इसको फॉर्मल बना दो"), often misspelt, so those
commands have their own patterns. They are stricter: the keyword must sit right next to the verb,
so "छोटा कर दो" is a command but "छोटा सा काम कर दो" (do a small task) is not.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.language import WORD_END, WORD_START
from app.llm import LLMClient, LLMError

MAX_COMMAND_WORDS = 10

_EDIT_VERB_START = re.compile(
    r"^(please\s+)?(make|rewrite|rephrase|shorten|translate|convert|change|fix|delete|remove|undo|summari[sz]e|turn|correct)\b",
    re.IGNORECASE,
)
_HINGLISH_EDIT_VERB = re.compile(
    r"\b(bana\s*do|banao|bana\s*de|kar\s*do|kardo|karo|kar\s*de|likho|likh\s*do|badlo|badal\s*do|hata\s*do|hatao)\b",
    re.IGNORECASE,
)

# Order matters: the first matching intent wins.
INTENT_KEYWORDS: list[tuple[str, re.Pattern[str]]] = [
    (
        "delete_last",
        re.compile(
            r"\bundo\b|\b(delete|remove|hata\s*do|hatao)\b.*\b(last|previous|pichla|pichhla|sentence|line|that|it|this|isko|ye|yeh)\b",
            re.IGNORECASE,
        ),
    ),
    ("translate_en", re.compile(r"\b(english|angrezi)\b", re.IGNORECASE)),
    ("translate_hi", re.compile(r"\b(hindi)\b", re.IGNORECASE)),
    ("formal", re.compile(r"\b(formal|professional|polite)\b", re.IGNORECASE)),
    ("casual", re.compile(r"\b(casual|friendly|informal)\b", re.IGNORECASE)),
    ("shorter", re.compile(r"\b(short|shorter|shorten|chhota|concise|summari[sz]e)\b", re.IGNORECASE)),
    ("longer", re.compile(r"\b(longer|detailed|expand|bada)\b", re.IGNORECASE)),
    ("fix_grammar", re.compile(r"\b(grammar|spelling|correct)\b", re.IGNORECASE)),
]

# --- Devanagari commands. Spellings are loose because Whisper's are: real outputs include
# "फोमल बनादो" (formal bana do), "चोटा करदो" (chhota kar do) and "हता दो" (hata do).
_GIVE = r"(?:दो|दे|दीजिए|दीजिये)"
_DEVA_EDIT_VERB = rf"(?:(?:बना|कर|बदल|लिख)\s*{_GIVE}|बनाओ|करो|बदलो|लिखो)"
_DEVA_DELETE_VERB = rf"(?:ह[टत]ा\s*{_GIVE}|ह[टत]ाओ|ड[िी]ल[िी]ट\s*(?:कर\s*{_GIVE}|करो))"
# Words allowed between keyword and verb: "इंग्लिश में ट्रांसलेट करो", "ग्रामर ठीक करो".
_DEVA_LINK = r"(?:\s+(?:में|मे|ट्रा[ंन]्?सलेट|translate|अनुवाद|कन्वर्ट|convert|ठीक|सही))*"

_DEVA_KEYWORDS: list[tuple[str, str]] = [
    ("translate_en", r"इ[ंन]्?ग्?ल[िी]श|अंग्रेज़?ी|english"),
    ("translate_hi", r"ह[िी](?:ं|न्)दी|hindi"),
    ("formal", r"फ़?[ॉाोौ]?(?:र्?)?मल|प्रोफ़?ेशनल|formal|professional"),
    ("casual", r"कैज़?ु?अल|फ्र[ेै]ंडली|casual|friendly"),
    ("shorter", r"[छच]ोट[ाीे]|शॉर्ट|short"),
    ("longer", r"बड़?[ाीे]|ल(?:ं|म्)ब[ाीे]|longer"),
    ("fix_grammar", r"ग्र[ाै]मर|स्पेलिंग|grammar|spelling"),
]
DEVANAGARI_COMMANDS: list[tuple[str, re.Pattern[str]]] = [
    (
        "delete_last",
        re.compile(
            rf"{WORD_START}(?:(?:पिछल[ाीे]|आख़?िरी|लास्ट|last)(?:\s+\S+)?|इसको|इसे)\s+{_DEVA_DELETE_VERB}{WORD_END}",
            re.IGNORECASE,
        ),
    ),
    *(
        (intent, re.compile(rf"{WORD_START}(?:{words}){_DEVA_LINK}\s*{_DEVA_EDIT_VERB}{WORD_END}", re.IGNORECASE))
        for intent, words in _DEVA_KEYWORDS
    ),
]

EDIT_INSTRUCTIONS = {
    "translate_en": "Translate the text into natural English.",
    "translate_hi": "Translate the text into natural Hindi in Devanagari script.",
    "formal": "Rewrite the text in a formal, professional tone.",
    "casual": "Rewrite the text in a casual, friendly tone.",
    "shorter": "Make the text shorter and more concise.",
    "longer": "Expand the text slightly with more detail, without inventing facts.",
    "fix_grammar": "Fix grammar and spelling only.",
}


@dataclass
class CommandMatch:
    is_command: bool
    intent: str | None = None


def detect_command(utterance: str) -> CommandMatch:
    # NFC gives letters such as "फ़" and "ड़" one spelling (base letter + nukta) for the patterns above.
    text = unicodedata.normalize("NFC", utterance).strip().strip(".?!।").strip()
    if not text or len(text.split()) > MAX_COMMAND_WORDS:
        return CommandMatch(False)
    for intent, pattern in DEVANAGARI_COMMANDS:
        if pattern.search(text):
            return CommandMatch(True, intent)
    if not (_EDIT_VERB_START.search(text) or _HINGLISH_EDIT_VERB.search(text)):
        return CommandMatch(False)
    for intent, pattern in INTENT_KEYWORDS:
        if pattern.search(text):
            return CommandMatch(True, intent)
    return CommandMatch(False)


# People naturally say the command in the same breath: "kal meeting 5 baje hai, isko formal bana do".
_TRAILING_START_RE = re.compile(rf"{WORD_START}(?:इसको|इसे|isko|ise){WORD_END}", re.IGNORECASE)
MIN_WORDS_BEFORE_COMMAND = 3


def split_trailing_command(utterance: str) -> tuple[str, str | None]:
    """Split "<dictation>, isko <edit>" into (dictation, intent). Returns (utterance, None) if there is none.

    Deliberately narrow, because a false positive rewrites text the user only wanted typed: the command
    must come last and start with "isko"/"इसको", and it can never delete text.
    """
    starts = list(_TRAILING_START_RE.finditer(utterance))
    if not starts:
        return utterance, None
    dictated = utterance[: starts[-1].start()].rstrip(" ,;")
    match = detect_command(utterance[starts[-1].start():])
    if not match.is_command or match.intent == "delete_last" or len(dictated.split()) < MIN_WORDS_BEFORE_COMMAND:
        return utterance, None
    return dictated, match.intent


def _delete_last_sentence(text: str) -> str:
    sentences = re.split(r"(?<=[.?!।])\s+", text.strip())
    return " ".join(sentences[:-1]).strip()


async def apply_command(intent: str, previous_text: str, llm: LLMClient | None) -> str:
    if not previous_text.strip():
        return previous_text
    if intent == "delete_last":
        return _delete_last_sentence(previous_text)
    if llm is None:
        raise LLMError("This command needs the LLM. Set GROQ_API_KEY.")
    # Without this, "isko formal bana do" on Hinglish text comes back in English.
    keep_language = (
        ""
        if intent.startswith("translate_")
        else " Reply in the same language and the same script as the text: Hinglish in Roman script stays"
        " Hinglish in Roman script. Do not translate."
    )
    system = (
        "You edit text for a voice-typing app. "
        + EDIT_INSTRUCTIONS.get(intent, "Improve the text.")
        + keep_language
        + " Keep every number, name, date, time, email and URL unchanged. Output only the edited text."
    )
    return (await llm.complete(system, previous_text)).strip()
