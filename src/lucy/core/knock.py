"""The knock (tap, tap, hold) plus "enter setup mode" starts setup mode.

Both are required, so a child cannot start it by accident: the words alone go to the
model, and the knock alone is an ordinary turn. Matched after the safety screen.
"""

import re

from lucy.core.textnorm import FILLER, QUESTION, short_request

KNOCK_TAPS = 2
"""Minimum taps just before a squeeze to make it a knock."""

_MAX_WORDS = 10
# A question, or not wanting it: "don't go into setup mode".
_NOT_A_REQUEST = re.compile(rf"{FILLER}(?:{QUESTION})\b|\b(?:don'?t|do not|never|not|no)\b")
_SETUP = r"set ?up"  # "setup", and "set up" or "set-up" once the punctuation is gone
_THE = r"(?: (?:your|the))?"
_ASKS_FOR_SETUP = re.compile(
    rf"\b{_SETUP} mode\b"
    rf"|\b(?:enter|open|launch)(?: (?:in|into|in to))?{_THE} {_SETUP}\b"
    rf"|\b(?:start|begin){_THE} {_SETUP}\b"
    rf"|\bgo (?:in|into|in to|to){_THE} {_SETUP}\b"
)


def asks_for_setup(text: str) -> bool:
    """True if ``text`` asks to start setup mode (acted on only after the knock)."""
    said = short_request(text, _MAX_WORDS)
    return bool(said) and not _NOT_A_REQUEST.search(said) and bool(_ASKS_FOR_SETUP.search(said))
