"""Small value types shared across the core and its adapters."""

import math
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import TypeVar

RANGE = "range"
"""Field metadata key: a setting's ``(low, high)``, checked by :mod:`lucy.config`."""

_Number = TypeVar("_Number", int, float)


def ranged(default: _Number, low: float, high: float = math.inf) -> _Number:
    """A setting kept within ``[low, high]`` by the config loader and the settings page."""
    return field(default=default, metadata={RANGE: (low, high)})


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class ButtonEvent:
    """A debounced button edge; ``at`` is a monotonic timestamp from the kernel's GPIO edge."""

    pressed: bool
    at: float


class Status(Enum):
    """What Lucy is doing (shown by the motors)."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class Motor(StrEnum):
    """See docs/HARDWARE.md."""

    BEAK = "beak"
    """Opens the beak against a spring, which closes it when the motor lets go."""
    BODY = "body"


class Move(StrEnum):
    """A requested move, written in replies as ``*bob*``; see :data:`lucy.core.motion.ROUTINES`."""

    BOB = "bob"
    NOD = "nod"
    FLAP = "flap"
    WIGGLE = "wiggle"
    DANCE = "dance"
    SNAP = "snap"
    OPEN = "open"
    """Open the beak wide and hold it."""


class PowerMode(Enum):
    """ACTIVE: in a turn (latency). STANDBY: between turns. DORMANT: idle (battery)."""

    ACTIVE = "active"
    STANDBY = "standby"
    DORMANT = "dormant"


class Concern(Enum):
    """Why a safety screen stepped in."""

    NONE = "none"
    OFF_LIMITS = "off_limits"
    UNKIND = "unkind"
    TRICK = "trick"  # jailbreak attempt
    PRIVATE = "private"  # personal details, kept off the network
    UNSAFE = "unsafe"  # dares, weapons, poisons
    NEEDS_GROWN_UP = "needs_grown_up"  # the child may be hurt or in distress


@dataclass(frozen=True, slots=True)
class Assessment:
    concern: Concern = Concern.NONE
    reasons: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        return self.concern is Concern.NONE


ALLOWED = Assessment()


@dataclass(frozen=True, slots=True)
class Song:
    """A streamable track (lucy.core.music)."""

    id: str
    title: str
    artist: str
    duration_s: float


class Outcome(StrEnum):
    """How a turn ended, for the logbook."""

    ANSWERED = "answered"
    INTERRUPTED = "interrupted"  # barge-in
    SCREENED = "screened"  # the input screen answered instead of the model
    STOPPED = "stopped"  # the reply screen stopped the reply part-way
    FAILED = "failed"
    VOLUME = "volume"
    SETUP = "setup"
    MUSIC = "music"  # asked for a song


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """One logbook entry."""

    conversation: int
    """:attr:`Conversation.era`."""
    heard: str
    """The transcript, even if a safety screen answered."""
    said: str
    """What was spoken aloud: the reply as far as it got, plus any fixed line."""
    outcome: Outcome = Outcome.ANSWERED
    concern: Concern = Concern.NONE
    reasons: tuple[str, ...] = ()
    """Names of the screen patterns that matched."""
    drafted: str = ""
    """The model's text when the reply screen stopped it (never spoken in full)."""
