"""Her volume, changed by asking. The chat model works out what a child wants.

The model is given :data:`SET_VOLUME` and asks for it in place of an answer: "I can't hear
you" arrives here as "louder". Talk about loud things ("which is louder, a lion or a jet?")
is answered in words. The change is a master volume that lasts until restart, when settings
apply again.
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from lucy.core.phrases import Phrase
from lucy.core.ports import Speaker
from lucy.core.types import Tool, ranged

log = logging.getLogger(__name__)


class VolumeRequest(StrEnum):
    QUIETEST = "quietest"
    MUCH_QUIETER = "much quieter"
    QUIETER = "quieter"
    NORMAL = "normal"
    LOUDER = "louder"
    MUCH_LOUDER = "much louder"
    LOUDEST = "loudest"


SET_VOLUME = Tool(
    "set_volume",
    "Make your own voice louder or quieter. Use it when the child asks you to ('louder!', "
    "'turn it down', 'volume up', 'use your inside voice'), or tells you they cannot hear "
    "you or that you are too loud. Never use it when they only ask or talk about loud and "
    "quiet things: 'which is louder, a lion or a jet?', 'my brother is so loud', 'why do "
    "geese honk so loud?'. Answer those in words.",
    {
        "type": "object",
        "properties": {
            "change": {
                "type": "string",
                "enum": [request.value for request in VolumeRequest],
                "description": "'louder' or 'quieter' for a step; 'much louder' or 'much "
                "quieter' when they say a lot or way; 'loudest' or 'quietest' for as far "
                "as you go; 'normal' to go back to your usual voice.",
            },
        },
        "required": ["change"],
    },
)
"""How the chat model asks for a volume change. Its wording is a prompt."""

# What the model writes when it leaves the list.
_ALSO = {
    "up": VolumeRequest.LOUDER,
    "down": VolumeRequest.QUIETER,
    "softer": VolumeRequest.QUIETER,
    "max": VolumeRequest.LOUDEST,
    "maximum": VolumeRequest.LOUDEST,
    "min": VolumeRequest.QUIETEST,
    "minimum": VolumeRequest.QUIETEST,
    "whisper": VolumeRequest.QUIETEST,
    "usual": VolumeRequest.NORMAL,
    "default": VolumeRequest.NORMAL,
    "reset": VolumeRequest.NORMAL,
}


def volume_request(arguments: Mapping[str, Any]) -> VolumeRequest | None:
    """What the model asked :data:`SET_VOLUME` for, or None if that cannot be read."""
    change = arguments.get("change")
    if not isinstance(change, str):
        return None
    wanted = " ".join(change.casefold().replace("_", " ").replace("-", " ").split())
    try:
        return VolumeRequest(wanted)
    except ValueError:
        return _ALSO.get(wanted)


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
        steps = _STEPS.get(request, 0)
        target = {
            VolumeRequest.LOUDEST: settings.max_db,
            VolumeRequest.QUIETEST: settings.min_db,
            VolumeRequest.NORMAL: 0.0,
        }.get(request, self._db + steps * settings.step_db)
        target = min(settings.max_db, max(settings.min_db, target))
        if not math.isclose(target, self._db):
            self._db = target
            self._speaker.set_volume(target)
        log.info("asked to be %s: volume now %+.0f dB", request.value, target)
        if request is VolumeRequest.NORMAL:
            return Phrase.USUAL_VOLUME
        if request is VolumeRequest.LOUDEST or steps > 0:
            return Phrase.LOUDEST if math.isclose(target, settings.max_db) else Phrase.LOUDER
        return Phrase.QUIETEST if math.isclose(target, settings.min_db) else Phrase.QUIETER


_STEPS = {
    VolumeRequest.MUCH_QUIETER: -2,
    VolumeRequest.QUIETER: -1,
    VolumeRequest.LOUDER: 1,
    VolumeRequest.MUCH_LOUDER: 2,
}
