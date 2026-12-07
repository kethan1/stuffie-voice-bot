"""Spoken volume requests ("louder!", "too loud!"), recognised on the Pi.

Only requests aimed at Lucy count; "which is louder, a lion or a whale?" goes to the
model. The change is a master volume that lasts until restart, when settings apply again.
"""

import math
import re
from dataclasses import dataclass
from enum import StrEnum

from lucy.core.phrases import Phrase
from lucy.core.ports import Speaker
from lucy.core.textnorm import FILLER, QUESTION, short_request
from lucy.core.types import ranged


class VolumeRequest(StrEnum):
    LOUDER = "louder"
    QUIETER = "quieter"
    LOUDEST = "loudest"
    QUIETEST = "quietest"


@dataclass(frozen=True, slots=True)
class VolumeSettings:
    step_db: float = 3.0
    """dB change per request."""
    max_db: float = ranged(9.0, 0, 12)
    """Loudest a child can go, in dB above the usual loudness."""
    min_db: float = ranged(-15.0, -40, 0)
    """Quietest a child can go, in dB relative to the usual loudness."""
    speaker_mixer: bool = True
    """Use the card's ALSA playback volume; without a mixer, volume requests do nothing."""
    speaker_db: float = -9.0
    """ALSA mixer dB (as ``alsamixer`` shows) at usual loudness; reapplied on each open."""
    speaker_max_db: float = -3.0
    """ALSA mixer dB cap: louder, a small USB speaker can overdraw and drop off the bus."""


_MAX_WORDS = 14
_NOT_A_REQUEST = re.compile(rf"{FILLER}(?:{QUESTION}|has|have|would you rather)\b")
_UP_TO_SOMETHING = r"(?:it|that|yourself|you|your (?:voice|volume|sound)|the (?:volume|sound))"
_A_BIT = r"(?:(?:a|little|bit|lot|tiny|way|much|even|more|teeny|wee) )*"
# "Talk louder" must be addressed to Lucy: not "can a whale be louder than a jet?".
_TO_LUCY = (
    r"(?:^(?:(?:hey|hi|ok|okay|lucy|goose|please|just|now|so|and|um+|uh+|"
    r"(?:can|could|would|will) you) )*|"
    r"\byou (?:(?:should|need to|have to|gotta|must|can|could|will|would) )?|\bto )"
)
_SPEAK = rf"{_TO_LUCY}(?:talk|speak|say (?:it|that)|sing|honk|be|get|go|sound)"
_YOU_ARE = r"(?:you'?re|you are|your voice is|it'?s|it is|that'?s|that is)"
_VERY = r"(?:too|so|really|very|way too|super)"

_LOUDEST = re.compile(
    r"\b(?:as loud as (?:you can|possible|you go)|(?:max|maximum|full|loudest|top) volume|"
    r"your loudest|loudest (?:you can|possible))\b"
)
_QUIETEST = re.compile(
    r"\b(?:as (?:quiet|soft)(?:ly)? as (?:you can|possible|you go)|"
    r"(?:min|minimum|lowest|quietest) volume|your quietest|quietest (?:you can|possible))\b"
)
_LOUDER = re.compile(
    rf"\b(?:(?:turn|crank|pump|bump|jack) {_UP_TO_SOMETHING} up|"
    r"(?:turn|crank|pump) up (?:your|the) (?:volume|voice|sound)|volume up|"
    r"(?:increase|raise|boost) (?:your|the) (?:volume|voice|sound)|"
    rf"{_SPEAK} {_A_BIT}(?:louder|more loudly)|speak up|"
    r"make (?:it|yourself|you|your voice) (?:a little |a bit )?louder|"
    r"(?:can'?t|cannot|can not|couldn'?t|could not|barely) hear you|"
    rf"{_YOU_ARE} {_VERY} (?:quiet|soft))\b"
)
_QUIETER = re.compile(
    rf"\b(?:(?:turn|bring) {_UP_TO_SOMETHING} down|"
    r"turn down (?:your|the) (?:volume|voice|sound)|volume down|"
    r"(?:decrease|lower|reduce) (?:your|the) (?:volume|voice|sound)|"
    rf"{_SPEAK} {_A_BIT}(?:quieter|softer|more (?:quietly|softly))|"
    r"make (?:it|yourself|you|your voice) (?:a little |a bit )?(?:quieter|softer)|"
    r"use (?:your |a )?(?:quiet|quieter|soft|softer|indoor|inside) voice|(?:indoor|inside) voice|"
    r"not so loud|"
    rf"{_YOU_ARE} {_VERY} loud)\b"
)
# The whole request in a word or two: "Louder!", "a bit quieter please".
_JUST_LOUDER = re.compile(rf"^{_A_BIT}(?:louder|too quiet|volume up)(?: louder)*$")
_JUST_QUIETER = re.compile(rf"^{_A_BIT}(?:quieter|softer|too loud|volume down)(?: quieter)*$")
_POLITE = re.compile(r"^(?:(?:hey|ok|okay|lucy|goose|please)\s+)+|(?:\s+(?:please|lucy|goose))+$")


def volume_request(text: str) -> VolumeRequest | None:
    said = short_request(text, _MAX_WORDS)
    if not said or _NOT_A_REQUEST.match(said):
        return None
    if _LOUDEST.search(said):
        return VolumeRequest.LOUDEST
    if _QUIETEST.search(said):
        return VolumeRequest.QUIETEST
    core = _POLITE.sub("", said).strip()
    louder = bool(_LOUDER.search(said) or _JUST_LOUDER.match(core))
    quieter = bool(_QUIETER.search(said) or _JUST_QUIETER.match(core))
    if louder == quieter:
        return None  # neither, or both ("not louder, quieter"): leave it to the model
    return VolumeRequest.LOUDER if louder else VolumeRequest.QUIETER


class Volume:
    """Master volume in dB; 0 is the configured loudness."""

    def __init__(self, speaker: Speaker, settings: VolumeSettings) -> None:
        self._speaker = speaker
        self._settings = settings
        self._db = 0.0

    @property
    def db(self) -> float:
        return self._db

    def change(self, request: VolumeRequest) -> Phrase:
        """Apply ``request`` and return the line to say about it."""
        settings = self._settings
        louder = request in (VolumeRequest.LOUDER, VolumeRequest.LOUDEST)
        target = {
            VolumeRequest.LOUDER: min(settings.max_db, self._db + settings.step_db),
            VolumeRequest.QUIETER: max(settings.min_db, self._db - settings.step_db),
            VolumeRequest.LOUDEST: settings.max_db,
            VolumeRequest.QUIETEST: settings.min_db,
        }[request]
        if not math.isclose(target, self._db):
            self._db = target
            self._speaker.set_volume(target)
        if louder:
            return Phrase.LOUDEST if math.isclose(target, settings.max_db) else Phrase.LOUDER
        return Phrase.QUIETEST if math.isclose(target, settings.min_db) else Phrase.QUIETER
