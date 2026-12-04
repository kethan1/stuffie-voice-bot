"""Moves Lucy makes on purpose: from a word in her reply to her body.

Her body mostly moves by itself, in time with her voice (:mod:`lucy.core.motion`). A child
can also ask for a move ("can you bob up and down?"), and then the move is Lucy's own
choice, made where her words are made: in the model's reply. The model writes it the way a
script does, as a stage direction between stars::

    *bob* Honk! Bobbing is a goose specialty.
    Watch this! *dance* Honk honk!

and the direction travels with her words from there:

* :func:`to_script` cleans a piece of the reply for speech (:mod:`lucy.core.textnorm`) and
  keeps the directions for the moves she knows (:class:`~lucy.core.types.Move`), each
  written the one way her voice reads it: ``*flaps her wings*`` becomes ``*flap*``. A
  direction for anything else (``*spins*``, ``*giggles*``) is dropped, because it is not
  something to say out loud and not something she can do. Lucy remembers the script,
  directions and all, so she knows what she has just done.
* :class:`MovingVoice` gives each direction a pause of its own in her speech, cued as that
  move (:class:`~lucy.core.audio.Cue`). Her :class:`~lucy.core.motion.Puppeteer` makes the
  move when the pause reaches the loudspeaker. So a move happens exactly where it stands
  among her words, also in a line rendered ahead of time, and it stops with her voice when
  a child interrupts.

A move gets a pause to itself because her body already bobs and flaps as she talks: a child
who asks for a bob has to be able to see that the bob was the answer.
"""

import re
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from dataclasses import replace

from lucy.core.audio import Cue, CueKind, Pcm
from lucy.core.motion import ROUTINES
from lucy.core.ports import TextToSpeech
from lucy.core.textnorm import to_speakable
from lucy.core.types import Move

_SETTLE_S = 0.15
"""Stillness after a move, before her next word."""

# One pair of stars around a few plain words: "*bobs up and down*". Doubled stars ("**bold**")
# are formatting, and so is anything with digits or punctuation in it ("5 * 3 * 2").
_DIRECTION = re.compile(r"(?<!\*)\*(?!\*)([^*\n]{1,48})\*(?!\*)")
_WORD = r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*"
_PLAIN_WORDS = re.compile(rf"{_WORD}(?: {_WORD}){{0,5}}")

# The words a model reaches for, whichever way it puts them ("*flapping*", "*shakes her tail*").
_SAID_AS: Mapping[Move, str] = {
    Move.BOB: "bob bobs bobbing bounce bounces bouncing hop hops hopping",
    Move.NOD: "nod nods nodding",
    Move.FLAP: "flap flaps flapping wave waves waving",
    Move.WIGGLE: (
        "wiggle wiggles wiggling shake shakes shaking shimmy shimmies shimmying "
        "waggle waggles waggling sway sways swaying"
    ),
    Move.DANCE: "dance dances dancing boogie boogies groove grooves grooving",
    Move.SNAP: "snap snaps snapping clack clacks clacking chomp chomps chomping",
    Move.OPEN: "open opens opening gape gapes gaping",
}
_MOVE_FOR: Mapping[str, Move] = {
    word: move for move, words in _SAID_AS.items() for word in words.split()
}
# "*opens beak*" is a move; "*opens a book*" is not. Alone, "*open*" is her own word for it.
_OPENED = frozenset({"beak", "bill", "mouth", "wide"})

# What a direction that stands alone comes after: the end of a sentence, another direction,
# or nothing at all (as a string, so that "" is in it too).
_SENTENCE_BREAKS = ".!?\u2026*\"')"

_MARK = re.compile(rf"\*({'|'.join(move.value for move in Move)})\*")


def to_script(text: str) -> str:
    """A piece of the model's reply as a script for Lucy's voice: its words cleaned for
    speech, and the moves she knows marked among them (``*bob*``). "" if nothing is left.

    Only a direction that stands apart from the sentence counts. Stars around a word in the
    middle of one ("I do *not* like ducks") only stress it, and that word is still said.
    """
    pieces: list[str] = []
    position = 0
    for match in _DIRECTION.finditer(text):
        before = text[: match.start()].rstrip()[-1:]
        if before.isalnum() or not _PLAIN_WORDS.fullmatch(match[1]):
            continue  # inside a sentence, or not plain words: a stressed word, or formatting
        move = _named(match[1])
        if move is None and (
            before not in _SENTENCE_BREAKS or text[match.end() :].lstrip()[:1].islower()
        ):
            # "*Geese* are the best" and "the best, *really*": stressed too. A direction for
            # something she cannot do is only dropped where it clearly stands alone.
            continue
        pieces.append(to_speakable(text[position : match.start()]))
        if move is not None:
            pieces.append(f"*{move.value}*")
        position = match.end()
    pieces.append(to_speakable(text[position:]))
    return " ".join(piece for piece in pieces if piece)


def split_script(script: str) -> list[str | Move]:
    """A script (:func:`to_script`) as the words to say and the moves to make, in order."""
    parts: list[str | Move] = []
    position = 0
    for match in _MARK.finditer(script):
        _add_words(parts, script[position : match.start()])
        parts.append(Move(match[1]))
        position = match.end()
    _add_words(parts, script[position:])
    return parts


def words_of(script: str) -> str:
    """What a script says out loud: the script without its moves."""
    # (A Move is a str too, so it is the moves that are picked out, not the words.)
    return " ".join(part for part in split_script(script) if not isinstance(part, Move))


def pause_for(move: Move, sample_rate: int) -> Pcm:
    """Silence for as long as ``move`` takes and a moment more, cued as that move."""
    seconds = ROUTINES[move].seconds
    pause = Pcm.silence(seconds + _SETTLE_S, sample_rate)
    return replace(pause, cues=(Cue(CueKind.MOVE, 0.0, seconds, move),))


class MovingVoice:
    """A voice that makes each move in its script, in a pause of its own, instead of saying it.

    ``moving``: whether Lucy has motors to move with. If she has none, a move is left out
    with no pause, so a script reads the same on a Lucy who keeps still.
    """

    def __init__(self, tts: TextToSpeech, *, moving: bool) -> None:
        self._tts = tts
        self._moving = moving

    @property
    def sample_rate(self) -> int:
        return self._tts.sample_rate

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        for part in split_script(text):
            if isinstance(part, Move):
                if self._moving:
                    yield pause_for(part, self._tts.sample_rate)
                continue
            async with aclosing(self._tts.stream(part)) as parts:
                async for audio in parts:
                    yield audio


def _named(direction: str) -> Move | None:
    """The move a stage direction asks for, or None if it is not one of Lucy's."""
    words = direction.lower().split()
    for word in words:
        move = _MOVE_FOR.get(word)
        if move is Move.OPEN and len(words) > 1 and _OPENED.isdisjoint(words):
            continue
        if move is not None:
            return move
    return None


def _add_words(parts: list[str | Move], words: str) -> None:
    words = words.strip()
    if any(ch.isalnum() for ch in words):
        parts.append(words)
