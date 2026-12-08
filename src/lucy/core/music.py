"""Songs on request ("play the song Happy Birthday", "play some music"), recognised on the Pi.

Only requests that name music count: "play a game" or "play twenty questions" goes to the
model, which tells kids how to ask for a song. Squeezing her wing stops the song.
"""

import random
import re
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace

from lucy.core.audio import Cue, CueKind, Pcm, amplify
from lucy.core.ports import MusicLibrary
from lucy.core.textnorm import FILLER, QUESTION, short_request
from lucy.core.types import Move, Song


@dataclass(frozen=True, slots=True)
class SongRequest:
    query: str
    """What to search for; "" for any popular song."""


_MAX_WORDS = 16
_CANDIDATES = 10  # spares for songs too long, or with names she won't say
_NOT_A_REQUEST = re.compile(rf"{FILLER}(?:{QUESTION})\b")
_MUSIC = r"(?:songs?|music|tunes?|tracks?|jams?|beats?)"
_ASK = re.compile(
    r"^(?:(?:hey|hi|ok|okay|so|and|now|please|lucy|goose|um+|uh+)\s+)*"
    r"(?:(?:can|could|would|will) you\s+|(?:can|could|may) (?:i|we)\s+|"
    r"(?:i|we) (?:want|wanna|would like|'d like) to\s+|let'?s\s+|let us\s+)?(?:please\s+)?"
    r"(?:play|put on|turn on|hear|listen to)\s+(?:me\s+|us\s+)?(?P<rest>.+)$"
)
_POLITE_END = re.compile(r"(?:\s+(?:please|lucy|goose|now|right now|again|for (?:me|us)))+$")
_FOR_SOMEONE = re.compile(r"\s+for (?:my|our|the|a|an)\s.*$")
_DETERMINERS = r"(?:(?:a|an|some|any|the|that|this|another|one|my|your)\s+)*"
_ANY = re.compile(
    r"^(?:(?:a|an|some|any|another|one|more|the|your|random|different|new|other|good|cool|"
    rf"fun|nice|favorite|favourite)\s+)*{_MUSIC}$"
)
_NAMED_AFTER = re.compile(
    rf"^{_DETERMINERS}{_MUSIC}\s+(?:(?:called|named|about|by|from|of)\s+)?(?P<query>.+)$"
)
_NAMED_BEFORE = re.compile(
    rf"^{_DETERMINERS}(?P<query>.+?)\s+{_MUSIC}"
    r"(?:\s+(?:called|named|about|by|from)\s+(?P<more>.+))?$"
)
_BY_ARTIST = re.compile(
    r"^(?P<query>.+?)\s+by\s+"
    r"(?P<more>(?!(?:myself|yourself|itself|ourselves|himself|herself|themselves)$).+)$"
)
# "a song you like" names no song; "a music game" is a game.
_VAGUE = re.compile(r"^(?:(?:that|which)\s+)?(?:you|i|we)\b")
_GAMES = re.compile(r"\b(?:games?|quiz|trivia|riddles?|stor(?:y|ies)|questions|pretend|tag)\b")


def song_request(text: str) -> SongRequest | None:
    said = short_request(text, _MAX_WORDS)
    if not said or _NOT_A_REQUEST.match(said):
        return None
    asked = _ASK.match(said)
    if asked is None:
        return None
    rest = _FOR_SOMEONE.sub("", _POLITE_END.sub("", asked["rest"]))
    if _GAMES.search(rest):
        return None
    if _ANY.match(rest):
        return SongRequest("")
    named = _NAMED_AFTER.match(rest) or _NAMED_BEFORE.match(rest) or _BY_ARTIST.match(rest)
    if named is None:
        return None  # "play tag", "hear a joke": not music
    query = " ".join(part for part in named.groupdict().values() if part)
    return SongRequest("" if _VAGUE.match(query) else query)


class Jukebox:
    """Finds songs and plays them near her voice's loudness, with a dance as each starts."""

    def __init__(
        self,
        library: MusicLibrary,
        intros: Sequence[str],
        *,
        volume: float = 0.5,
        max_song_s: float = 480.0,
        rng: random.Random | None = None,
    ) -> None:
        if not intros:
            raise ValueError("the jukebox needs at least one song intro")
        self._library = library
        self._intros = tuple(intros)
        self._volume = volume
        self._max_song_s = max_song_s
        self._rng = rng or random.Random()

    async def find(self, request: SongRequest) -> list[Song]:
        """Songs to try, best first (shuffled when any song will do)."""
        found = await self._library.find(request.query, _CANDIDATES)
        songs = [song for song in found if 0 < song.duration_s <= self._max_song_s]
        if not request.query:
            self._rng.shuffle(songs)
        return songs

    def intro(self, song: Song) -> str:
        """What she says before ``song`` (``{title}`` by ``{artist}``)."""
        return self._rng.choice(self._intros).format(title=song.title, artist=song.artist)

    async def play(self, song: Song, sample_rate: int) -> AsyncGenerator[Pcm, None]:
        dance = Cue(CueKind.MOVE, 0.0, 0.0, Move.DANCE)
        first = True
        async with aclosing(self._library.stream(song, sample_rate)) as parts:
            async for part in parts:
                music = amplify(part, self._volume).cued(CueKind.MUSIC)
                if first:
                    music, first = replace(music, cues=(*music.cues, dance)), False
                yield music
