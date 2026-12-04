"""Small value types shared across the core and its adapters."""

from dataclasses import dataclass, field
from enum import Enum, StrEnum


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
    """A debounced change of the push-to-talk button.

    ``at`` is a ``time.monotonic()``-compatible timestamp taken as close to the
    hardware edge as possible (the kernel stamps GPIO edges itself).
    """

    pressed: bool
    at: float


class Status(Enum):
    """What Lucy is doing (her motors show it: lucy.core.motion)."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "error"


class Motor(StrEnum):
    """Lucy's motors (docs/HARDWARE.md)."""

    BEAK = "beak"
    """Pushes the beak open against a spring; the spring closes it when the motor lets go."""
    BODY = "body"
    """Wiggles or flaps Lucy's body, one way or both."""


class Move(StrEnum):
    """A move Lucy makes on purpose, when a child asks for it (:mod:`lucy.core.moves`).

    The value is how the move is written among her words: ``*bob*``. What her motors do
    for each one is in :data:`lucy.core.motion.ROUTINES`.
    """

    BOB = "bob"
    """Bob up and down."""
    NOD = "nod"
    FLAP = "flap"
    WIGGLE = "wiggle"
    DANCE = "dance"
    SNAP = "snap"
    """Snap her beak a few times."""
    OPEN = "open"
    """Open her beak wide, and hold it."""


class PowerMode(Enum):
    """System power profile.

    ACTIVE   a child is talking or Lucy is answering: favour latency.
    STANDBY  between turns of one conversation: stay quick to respond.
    DORMANT  nobody has talked for a while: favour battery life.
    """

    ACTIVE = "active"
    STANDBY = "standby"
    DORMANT = "dormant"


class Concern(Enum):
    """Why a child's message should not go to the language model as-is."""

    NONE = "none"
    OFF_LIMITS = "off_limits"  # a topic Lucy steers away from
    UNKIND = "unkind"  # being mean about someone, or asking Lucy to be
    TRICK = "trick"  # trying to talk Lucy out of her rules
    PRIVATE = "private"  # personal details (address, phone number), kept off the network
    UNSAFE = "unsafe"  # something that could hurt someone: a dare, a weapon, a poison
    NEEDS_GROWN_UP = "needs_grown_up"  # the child may be hurt, unsafe, or in distress


@dataclass(frozen=True, slots=True)
class Assessment:
    concern: Concern = Concern.NONE
    reasons: tuple[str, ...] = field(default=())

    @property
    def allowed(self) -> bool:
        return self.concern is Concern.NONE


ALLOWED = Assessment()


class Outcome(StrEnum):
    """How a turn ended, as Lucy's logbook records it."""

    ANSWERED = "answered"
    INTERRUPTED = "interrupted"  # the wing was squeezed again before she had finished
    SCREENED = "screened"  # a safety screen answered what the child said, not the model
    STOPPED = "stopped"  # a safety screen stopped Lucy's reply part-way
    FAILED = "failed"  # something broke: no network, a rate limit, a sound device
    VOLUME = "volume"  # asked to be louder or quieter
    SETUP = "setup"  # a grown-up asked for setup mode


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """One turn of a conversation, as it is written in Lucy's logbook."""

    conversation: int
    """Which conversation of this run it belongs to (:attr:`Conversation.era`)."""
    heard: str
    """What the child said, as it was transcribed, even if a safety screen then answered."""
    said: str
    """What Lucy said out loud: her reply as far as it got, and any fixed line."""
    outcome: Outcome = Outcome.ANSWERED
    concern: Concern = Concern.NONE
    """Why a safety screen stepped in, if one did."""
    reasons: tuple[str, ...] = ()
    """The names of the patterns that matched."""
    drafted: str = ""
    """What the model had written when a screen stopped it (never said in full)."""
