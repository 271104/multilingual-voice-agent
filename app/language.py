"""Language and script utilities.

Three jobs:
1. Tell which writing system (script) a piece of text uses: Latin, Devanagari, Tamil...
2. Detect Hinglish (Hindi-English code-mixing), which Whisper has no label for.
3. Decide which script the final dictated text should be in.
"""

from __future__ import annotations

import re
import unicodedata

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "gu": "Gujarati",
    "kn": "Kannada",
    "hinglish": "Hinglish",
}

# Unicode block for each script we care about.
SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "devanagari": (0x0900, 0x097F),
    "bengali": (0x0980, 0x09FF),
    "gujarati": (0x0A80, 0x0AFF),
    "tamil": (0x0B80, 0x0BFF),
    "telugu": (0x0C00, 0x0C7F),
    "kannada": (0x0C80, 0x0CFF),
}

# The script each language is natively written in. Hinglish's "native" form is Devanagari.
NATIVE_SCRIPT: dict[str, str] = {
    "en": "latin",
    "hi": "devanagari",
    "mr": "devanagari",
    "hinglish": "devanagari",
    "bn": "bengali",
    "gu": "gujarati",
    "ta": "tamil",
    "te": "telugu",
    "kn": "kannada",
}

# Common romanised Hindi words. Chosen to avoid English look-alikes ("do", "main", "to", "me").
ROMAN_HINDI_MARKERS: frozenset[str] = frozenset(
    """
    hai hain tha thi nahi nahin kya kyu kyun kaise kaisa kab kahan mujhe mera meri mere
    tera teri tumhe tumhara aap aapka aapko hum humko hamara karo karna karne kar kardo
    karde kiya kijiye ho hoga hogi raha rahi rahe kal aaj abhi bhi toh ko ka ki ke se mein
    yeh woh wahi yahi haan accha acha theek thik bata batao chahiye bhai yaar wala wali liye
    dena dedo jana jaana aana aaja aao lena lelo bolo bol baje baat kuch sab
    thoda zyada bas pe lana lao wapas gaya gayi diya liya sakta sakte chalo
    """.split()
)

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# Word boundaries that work in Devanagari. Python's \b does not: vowel signs such as the "ं" in
# "नहीं" are not \w, so \b sees no boundary after them. The danda "।" (U+0964) is punctuation, so
# it is left out of the range on purpose.
_WORD_CHAR = r"[\w\u0900-\u0963\u0966-\u097F]"
WORD_START = rf"(?<!{_WORD_CHAR})"
WORD_END = rf"(?!{_WORD_CHAR})"


def _char_script(ch: str) -> str | None:
    if ch.isascii():
        return "latin" if ch.isalpha() else None
    is_letter = unicodedata.category(ch)[0] in {"L", "M"}  # letters and vowel signs (matras)
    if not is_letter:
        return None  # punctuation such as the danda "।", symbols, invisible joiners
    code = ord(ch)
    for script, (lo, hi) in SCRIPT_RANGES.items():
        if lo <= code <= hi:
            return script
    # A letter from any other script. Whisper sometimes leaks Urdu letters such as "ٹ" into Hindi
    # output; counting them as "other" makes script_consistency catch it instead of ignoring it.
    return "other"


def script_profile(text: str) -> dict[str, int]:
    """Count letters per script, e.g. {"latin": 12, "devanagari": 30}."""
    counts: dict[str, int] = {}
    for ch in text:
        script = _char_script(ch)
        if script:
            counts[script] = counts.get(script, 0) + 1
    return counts


def dominant_script(text: str) -> str | None:
    profile = script_profile(text)
    return max(profile, key=profile.get) if profile else None


def script_consistency(text: str, target_script: str) -> float:
    """Fraction of letters written in the target script (1.0 = perfectly consistent).

    Text with no letters (e.g. only digits) counts as consistent.
    """
    profile = script_profile(text)
    total = sum(profile.values())
    if total == 0:
        return 1.0
    return profile.get(target_script, 0) / total


def classify_code_mix(text: str, whisper_language: str) -> str:
    """Return a language label that can also be "hinglish".

    Whisper assigns ONE language per audio window, so Hinglish arrives as either:
      * "hi" with many English words in Latin script mixed into Devanagari, or
      * "en" with romanised Hindi words ("kal meeting hai").
    """
    if whisper_language == "hi":
        profile = script_profile(text)
        total = sum(profile.values())
        if total and profile.get("latin", 0) / total >= 0.25:
            return "hinglish"
        return "hi"

    if whisper_language == "en":
        words = [w.lower() for w in _WORD_RE.findall(text)]
        if words:
            hits = sum(1 for w in words if w in ROMAN_HINDI_MARKERS)
            if hits >= 2 and hits / len(words) >= 0.15:
                return "hinglish"
        return "en"

    return whisper_language


def resolve_target_script(target: str, language_label: str) -> str:
    """Turn the user's choice ("auto" | "latin" | "native") into a concrete script name.

    auto: English and Hinglish -> Latin (how most Indians type Hinglish);
          other Indian languages -> their native script.
    """
    native = NATIVE_SCRIPT.get(language_label, "latin")
    if target == "latin":
        return "latin"
    if target == "native":
        return native
    return "latin" if language_label in {"en", "hinglish"} else native
