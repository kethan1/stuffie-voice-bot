"""Songs on request, as short clips. The chat model works out what a child wants to hear.

* The model is given :data:`PLAY_SONG` and asks for it in place of an answer, with what it
  understood: a title, an artist, a kind of music, the last song again, or another one. So
  "put on that Frozen song where she builds the ice castle" arrives as the title "Let It Go".
* The jukebox finds it: the best match for a title, any good match for a kind (and not one
  heard a moment ago), or something popular.
* Every song is levelled to her voice, so none is louder than the last.

Squeezing her wing stops the song.
"""

import asyncio
import random
import re
import unicodedata
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from lucy.core.audio import Cue, CueKind, Pcm, amplify, fade
from lucy.core.levelling import SPEECH_DBFS, SpeechLevel
from lucy.core.ports import MusicLibrary
from lucy.core.types import Move, Song, Tool

PLAY_SONG = Tool(
    "play_song",
    "Play about 30 seconds of a song out loud. Use it only when the child asks you to play or "
    "put on a song, a singer, or music ('play ...', 'put on ...', 'I want to hear ...', "
    "'music please'), or, right after a song, asks for the same one ('again', 'one more "
    "time') or a different one ('another one', 'next', 'skip'). Never use it when they only "
    "talk or ask about music: 'who sings Baby Shark?', 'what is your favorite song?', 'I "
    "like Taylor Swift'. Answer those in words. After a joke, a riddle, a fact, or a story, "
    "'again' and 'another one' mean another of those, in words. Give only what the child "
    "asked for: with nothing given, it plays a popular song.",
    {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "The one song they asked for: its real title if you know it "
                "('the happy birthday song' is 'Happy Birthday'), else their own words for "
                "it. Leave out only if they asked for no one song.",
            },
            "artist": {
                "type": "string",
                "description": "Who performs it, only if the child said so or you are sure.",
            },
            "kind": {
                "type": "string",
                "description": "Any song of a genre, a mood, a topic, a film, or a singer, "
                "when they asked for 'some ...' or 'a ... song'. 'The ... song' is one song: "
                "give it as the title.",
            },
            "again": {
                "type": "boolean",
                "description": "Only right after a song: true to replay that same song.",
            },
            "another": {
                "type": "boolean",
                "description": "Only right after a song: true for a different song, as for "
                "'another one', 'next', or 'skip'.",
            },
        },
    },
)
"""How the chat model asks for a song. Its wording is a prompt: gpt-oss follows it closely."""

_LONGEST = 100  # characters of a title, artist, or kind worth searching for


@dataclass(frozen=True, slots=True)
class SongRequest:
    """All empty: any song."""

    title: str = ""
    """One particular song."""
    artist: str = ""
    """Who performs it; from the model's memory, so it can be wrong, or the film's name."""
    kind: str = ""
    """Any song of a kind: a genre, a mood, a topic, a film, a singer."""
    again: bool = False
    """The song that just played, once more."""
    another: bool = False
    """A different song from the one that just played."""

    @property
    def replay(self) -> bool:
        """Whether it asks for nothing but the last song once more."""
        return self.again and not (self.another or self.title or self.artist or _kind(self))


def song_request(arguments: Mapping[str, Any]) -> SongRequest:
    """What the model asked :data:`PLAY_SONG` for; whatever it wrote wrongly is left out."""

    def text(name: str) -> str:
        value = arguments.get(name)
        return " ".join(value.split())[:_LONGEST] if isinstance(value, str) else ""

    again, another = arguments.get("again") is True, arguments.get("another") is True
    return SongRequest(text("title"), text("artist"), text("kind"), again, another)


# -- The jukebox ------------------------------------------------------------------------------

_CANDIDATES = 10  # per search: a better match may be further down
_POPULAR = 25  # to pick any song from
_VARIETY = 8  # "a song about X" plays any of the best few
_RECENT = 8  # songs not picked again while another would do
_MOST_BOOST_DB = 12.0  # a quieter clip is mostly silence
_FADE_IN_S = 0.3  # clips are cut from mid-song
_FADE_OUT_S = 1.5

# Kinds the model writes when a child wanted nothing in particular ("music, please!").
_NO_KIND = frozenset(
    {"music", "song", "songs", "a song", "any", "any song", "anything", "something", "random"}
    | {"popular", "whatever", "fun", "good", "cool", "favorite"}
)
_ASIDE = re.compile(r"\s*[(\[][^)\]]*[)\]]")
_IGNORED = frozenset({"a", "an", "and", "the", "of"})
_QUOTE = "['\N{RIGHT SINGLE QUOTATION MARK}]"
_POSSESSIVE = re.compile(_QUOTE + r"s\b")
_APOSTROPHE = re.compile(_QUOTE)


class Jukebox:
    """Picks the song a child asked for, and makes its clip ready to play."""

    def __init__(
        self,
        library: MusicLibrary,
        intros: Sequence[str],
        *,
        volume: float = 1.0,
        rng: random.Random | None = None,
    ) -> None:
        if not intros:
            raise ValueError("the jukebox needs at least one song intro")
        self._library = library
        self._intros = tuple(intros)
        self._volume = volume
        self._rng = rng or random.Random()
        self._recent: deque[tuple[str, str]] = deque(maxlen=_RECENT)
        self._last: Song | None = None
        self._asked = SongRequest()  # what the last song was picked for
        self._clip: tuple[Song, Pcm] | None = None  # the last one loaded, for "again"

    async def pick(self, request: SongRequest) -> Song | None:
        """The song to play, or None if the library has none for ``request``."""
        last = self._last
        # "Play Let It Go again" after some other song is a wish for Let It Go.
        if last and request.again and (not request.title or _called(last, request.title)):
            return last
        unlike = last if request.another else None
        if unlike is not None:
            request = self._another(request, unlike)
        song = await self._found(request)
        if unlike is not None and song is not None and _name(song) == _name(unlike):
            song = self._one_of(await self._library.find("", _POPULAR))  # nothing else like it
        if song is not None:
            self._last, self._asked = song, request
            if (name := _name(song)) in self._recent:
                self._recent.remove(name)
            self._recent.append(name)
        return song

    async def _found(self, request: SongRequest) -> Song | None:
        kind = " ".join(part for part in (request.artist, _kind(request)) if part)
        if request.title:
            return await self._titled(request.title, request.artist)
        if kind and (found := await self._library.find(kind, _CANDIDATES)):
            # A singer's name is in other names and titles too: "Prince", Prince Royce.
            credit = _words(request.artist)
            theirs = [song for song in found if credit and credit == _words(song.artist)]
            return self._one_of((theirs or found)[:_VARIETY])
        # Nothing in particular, or a kind the library has nothing for.
        return self._one_of(await self._library.find("", _POPULAR))

    def intro(self, song: Song) -> str:
        """What she says before ``song`` (``{title}`` by ``{artist}``)."""
        line = self._rng.choice(self._intros)
        return line.format(title=_spoken(song.title), artist=_spoken(song.artist))

    async def load(self, song: Song, sample_rate: int) -> Pcm:
        """``song`` ready to play: as loud as her voice, faded at both ends, with a dance."""
        if self._clip is not None:
            loaded, clip = self._clip
            if loaded == song and clip.sample_rate == sample_rate:
                return clip
        raw = await self._library.load(song, sample_rate)
        clip = await asyncio.to_thread(_prepared, raw, self._volume)
        self._clip = (song, clip)
        return clip

    def _another(self, request: SongRequest, last: Song) -> SongRequest:
        """A song other than ``last``: what the child names now, else more of what they had."""
        # The model often repeats the last song's name here; that is not a new wish.
        title = "" if _called(last, request.title) else request.title
        new_artist = _words(request.artist) != _words(_spoken(last.artist))
        kind = _kind(request)
        if title or kind or (request.artist and new_artist):
            return SongRequest(title, request.artist, kind)
        # One song was asked for: more by whoever made it. Else: more of that kind.
        return SongRequest(artist=last.artist) if self._asked.title else self._asked

    async def _titled(self, title: str, artist: str) -> Song | None:
        """The song called ``title``: by ``artist`` if a search has that, else the best match."""
        wanted, credit = _words(title), _words(artist)
        found: list[Song] = []
        # By title alone first: that finds a film's own recording, not covers named after it.
        for search in (title, f"{title} {artist}") if artist else (title,):
            songs = await self._library.find(search, _CANDIDATES)
            for song in songs:
                # The "artist" may be the film: "Let It Go", "Frozen".
                credits = _words(f"{song.artist} {song.album} {song.title}")
                if wanted <= _words(song.title) and credit <= credits:
                    return song
            found += songs
        # No such artist: the model's memory was wrong, so go by the title.
        for song in found:
            if wanted <= _words(f"{song.title} {song.artist} {song.album}"):
                return song
        return found[0] if found else None

    def _one_of(self, songs: Sequence[Song]) -> Song | None:
        """Any of ``songs``, but not one heard lately while another would do."""
        named = {_name(song): song for song in reversed(songs)}  # first of each name wins
        fresh = [song for name, song in named.items() if name not in self._recent]
        if fresh:
            return self._rng.choice(fresh)
        # All heard lately: the one heard longest ago.
        return next((named[name] for name in self._recent if name in named), None)


def _words(text: str) -> frozenset[str]:
    """The words that matter in ``text``, without case, accents, or punctuation."""
    plain = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch))
    plain = _POSSESSIVE.sub("", plain)  # "Moana's" is "Moana"
    plain = _APOSTROPHE.sub("", plain)  # "don't" is "dont"
    return frozenset(re.findall(r"[^\W_]+", plain)) - _IGNORED


def _kind(request: SongRequest) -> str:
    """Its kind, unless that says nothing ("music", "a song")."""
    return "" if request.kind.casefold() in _NO_KIND else request.kind


def _called(song: Song, title: str) -> bool:
    """Whether ``title`` is ``song``'s, as she said it."""
    return _words(title) == _words(_spoken(song.title))


def _name(song: Song) -> tuple[str, str]:
    """What makes two listings the same song to a listener."""
    return song.title.casefold(), song.artist.casefold()


def _spoken(name: str) -> str:
    """A title or artist as she would say it: no "(feat. ...)", no "!" before ", by"."""
    return " ".join(_ASIDE.sub(" ", name).split()).rstrip(" .,;:!?") or name


def _prepared(clip: Pcm, volume: float) -> Pcm:
    """Worker thread: level ``clip`` to her voice times ``volume``, fade it, and cue it."""
    level = SpeechLevel()
    level.hear(clip)
    gain_db = 0.0 if level.dbfs is None else min(SPEECH_DBFS - level.dbfs, _MOST_BOOST_DB)
    music = fade(amplify(clip, volume * 10.0 ** (gain_db / 20.0)), _FADE_IN_S, _FADE_OUT_S)
    dance = Cue(CueKind.MOVE, 0.0, 0.0, Move.DANCE)
    # Cued as music, so her beak follows the tune (lucy.core.motion).
    return replace(music, cues=(Cue(CueKind.MUSIC, 0.0, music.duration), dance))
