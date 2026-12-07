"""Deliberate moves, written by the model as stage directions: ``*bob* Honk!``.

* :func:`to_script` cleans reply text for speech and normalises known directions
  (``*flaps her wings*`` -> ``*flap*``); unknown ones (``*giggles*``) are dropped.
* :class:`MovingVoice` turns each direction into a silent pause cued as that move, so the
  :class:`~lucy.core.motion.Puppeteer` moves in sync and stops on interruption.

Moves get their own pause because her body already moves while she talks; a child who
asked for a bob must see it.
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

# Single stars around plain words. "**bold**" and "5 * 3 * 2" are not directions.
_DIRECTION = re.compile(r"(?<!\*)\*(?!\*)([^*\n]{1,48})\*(?!\*)")
_WORD = r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*"
_PLAIN_WORDS = re.compile(rf"{_WORD}(?: {_WORD}){{0,5}}")

# Words a model uses for each move ("*flapping*", "*shakes her tail*").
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
# "*opens beak*" is a move; "*opens a book*" is not. "*open*" alone is.
_OPENED = frozenset({"beak", "bill", "mouth", "wide"})

# What may precede a standalone direction. A string, so "" (start of text) is in it too.
_SENTENCE_BREAKS = ".!?\u2026*\"')"

_MARK = re.compile(rf"\*({'|'.join(move.value for move in Move)})\*")


def to_script(text: str) -> str:
    """Reply text cleaned for speech, with known moves marked (``*bob*``); "" if empty.

    Stars mid-sentence ("I do *not* like ducks") are stress, and the word is kept.
    """
    pieces: list[str] = []
    position = 0
    for match in _DIRECTION.finditer(text):
        before = text[: match.start()].rstrip()[-1:]
        if before.isalnum() or not _PLAIN_WORDS.fullmatch(match[1]):
            continue  # mid-sentence stress, or formatting
        move = _named(match[1])
        if move is None and (
            before not in _SENTENCE_BREAKS or text[match.end() :].lstrip()[:1].islower()
        ):
            # "*Geese* are the best", "the best, *really*": stress. Unknown directions are
            # dropped only when clearly standalone.
            continue
        pieces.append(to_speakable(text[position : match.start()]))
        if move is not None:
            pieces.append(f"*{move.value}*")
        position = match.end()
    pieces.append(to_speakable(text[position:]))
    return " ".join(piece for piece in pieces if piece)


def split_script(script: str) -> list[str | Move]:
    """Split a :func:`to_script` script into words and moves, in order."""
    parts: list[str | Move] = []
    position = 0
    for match in _MARK.finditer(script):
        _add_words(parts, script[position : match.start()])
        parts.append(Move(match[1]))
        position = match.end()
    _add_words(parts, script[position:])
    return parts


def words_of(script: str) -> str:
    """The script without its moves."""
    # Move is a str subclass, so filter out the moves rather than keep the strs.
    return " ".join(part for part in split_script(script) if not isinstance(part, Move))


def pause_for(move: Move, sample_rate: int) -> Pcm:
    """Silence for ``move`` plus a settle, cued as that move."""
    seconds = ROUTINES[move].seconds
    pause = Pcm.silence(seconds + _SETTLE_S, sample_rate)
    return replace(pause, cues=(Cue(CueKind.MOVE, 0.0, seconds, move),))


class MovingVoice:
    """A voice that turns script moves into cued pauses; without motors (``moving`` false),
    moves are dropped with no pause."""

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
    """The move a stage direction names, or None."""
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
