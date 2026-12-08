"""Song requests and the jukebox (lucy.core.music)."""

import pytest

from lucy.core.audio import CueKind
from lucy.core.music import Jukebox, SongRequest, song_request
from lucy.core.types import Move, Song
from lucy.persona import LUCY
from tests.fakes import HAPPY_BIRTHDAY, FakeLibrary, jukebox


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Play the song Happy Birthday.", "happy birthday"),
        ("Lucy, can you play the happy birthday song?", "happy birthday"),
        ("Will you please play the song called Firework?", "firework"),
        ("I want to listen to the song Let It Go.", "let it go"),
        ("Can you play music by Taylor Swift?", "taylor swift"),
        ("Play Baby Shark by Pinkfong!", "baby shark pinkfong"),
        ("Play a song about dinosaurs.", "dinosaurs"),
        ("Play some rock music.", "rock"),
        ("Can I hear a happy song about cats?", "happy cats"),
        ("Play a birthday song for my sister.", "birthday"),
        ("Play some music.", ""),
        ("Play me a song!", ""),
        ("Hey Lucy, play another song please.", ""),
        ("Put on some music for me, Lucy.", ""),
        ("Let's play some music!", ""),
        ("Play your favorite song.", ""),
        ("Play a song you like.", ""),
    ],
)
def test_song_requests(text: str, query: str) -> None:
    assert song_request(text) == SongRequest(query)


@pytest.mark.parametrize(
    "text",
    [
        "Let's play a game!",
        "Can we play twenty questions?",
        "Play would you rather.",
        "Play tag with me.",
        "Let's play a music game.",
        "Play Baby Shark.",  # no word for music: the model says how to ask
        "Play the piano.",
        "Play Minecraft by myself.",
        "I want to hear a joke.",
        "Can I hear a story?",
        "Sing me a song.",
        "Do you like music?",
        "What's your favorite song?",
        "I played music all day.",
        "Can you play the song that goes like the one my grandma used to sing to me every night",
    ],
)
def test_not_song_requests(text: str) -> None:
    assert song_request(text) is None


class TestJukebox:
    async def test_finds_songs_short_enough_to_play_best_first(self) -> None:
        epic = Song("e1", "Epic", "Long Band", 3_000.0)
        silent = Song("s0", "Nothing", "Nobody", 0.0)
        library = FakeLibrary(songs=(epic, HAPPY_BIRTHDAY, silent))
        assert await jukebox(library).find(SongRequest("happy")) == [HAPPY_BIRTHDAY]
        assert library.queries == ["happy"]

    async def test_any_song_is_one_of_the_popular_ones(self) -> None:
        songs = tuple(Song(str(n), f"Song {n}", "Band", 60.0) for n in range(8))
        found = await jukebox(FakeLibrary(songs=songs)).find(SongRequest(""))
        assert sorted(found, key=lambda song: song.id) == list(songs)

    def test_every_intro_names_the_song_and_who_made_it(self) -> None:
        for intro in LUCY.song_intros:
            said = intro.format(title="Happy Birthday", artist="Benny Clavis")
            assert "Happy Birthday" in said
            assert "Benny Clavis" in said
        assert "Benny Clavis" in jukebox().intro(HAPPY_BIRTHDAY)

    async def test_plays_at_the_song_volume_and_dances_as_it_starts(self) -> None:
        parts = [part async for part in jukebox(volume=0.5).play(HAPPY_BIRTHDAY, 1_000)]
        assert len(parts) == 3
        assert all(part.samples().max() == 0x1000 // 2 for part in parts)
        assert all(any(cue.kind is CueKind.MUSIC for cue in part.cues) for part in parts)
        moves = [[cue.move for cue in part.cues if cue.kind is CueKind.MOVE] for part in parts]
        assert moves == [[Move.DANCE], [], []]

    def test_needs_something_to_say(self) -> None:
        with pytest.raises(ValueError, match="intro"):
            Jukebox(FakeLibrary(), ())
