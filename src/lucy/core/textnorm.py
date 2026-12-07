"""Strip markdown, emoji and links that a speech engine would read out or mangle."""

import re
import unicodedata

_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_LIST_MARKER = re.compile(r"(?m)^\s*(?:[-*+•]|\d+[.)])\s+")
_HEADING = re.compile(r"(?m)^\s*#{1,6}\s*")
_EMPHASIS = re.compile(r"[*_`~#>|]+")
_SPACE = re.compile(r"\s+")
_EMOJI_GLUE = frozenset({"\u200d", "\ufe0f"})
_REPLACEMENTS = {"&": " and ", "@": " at ", "+": " plus ", "=": " equals "}


def to_speakable(text: str) -> str:
    """``text`` cleaned for speech, or "" if nothing is left to say."""
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _HEADING.sub("", text)
    text = _LIST_MARKER.sub("", text)
    text = _EMPHASIS.sub("", text)
    text = "".join(_speakable_char(ch) for ch in text)
    text = _SPACE.sub(" ", text).strip()
    return text if any(ch.isalnum() for ch in text) else ""


def _speakable_char(ch: str) -> str:
    if ch in _REPLACEMENTS:
        return _REPLACEMENTS[ch]
    category = unicodedata.category(ch)
    # So: emoji. Cs/Co/Cn: surrogates, private use, unassigned. ZWJ/VS16 glue emoji.
    if category in {"So", "Cs", "Co", "Cn"} or ch in _EMOJI_GLUE:
        return " "
    return ch


# On-device requests (knock, volume) may open with filler words and are never questions.
FILLER = r"^(?:(?:hey|hi|ok|okay|so|um+|uh+|lucy|goose)\s+)*"
QUESTION = r"what|why|how|which|who|whose|when|where|is|are|was|were|does|do|did"


def short_request(text: str, max_words: int) -> str:
    """``text`` as plain lower-case words; "" if empty or longer than ``max_words``."""
    # Speech-to-text writes "don\u2019t" for "don't".
    words = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("\u2019", "'")).split()
    return " ".join(words) if len(words) <= max_words else ""
