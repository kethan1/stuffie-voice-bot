"""Song requests and the jukebox (lucy.core.music)."""

import itertools
import math
import random

import numpy as np
import pytest

from lucy.core.audio import CueKind, Pcm
from lucy.core.levelling import SPEECH_DBFS
from lucy.core.music import PLAY_SONG, Jukebox, SongRequest, song_request
from lucy.core.types import Move, Song
from lucy.persona import LUCY
from tests.fakes import HAPPY_BIRTHDAY, FakeLibrary, jukebox


def song(title: str, artist: str = "Band", album: str = "") -> Song:
    return Song(f"{title}/{artist}/{album}", title, artist, album, "https://a.test/clip")


class TestRequests:
    def test_the_tool_tells_the_model_when_and_how_to_ask(self) -> None:
        assert PLAY_SONG.name == "play_song"
        assert "song" in PLAY_SONG.description
        slots = {"title", "artist", "kind", "again", "another"}
        assert set(PLAY_SONG.parameters["properties"]) == slots
        assert "required" not in PLAY_SONG.parameters  # nothing at all means any song

    @pytest.mark.parametrize(
        ("arguments", "request_"),
        [
            ({}, SongRequest()),
            ({"title": "Let It Go"}, SongRequest("Let It Go")),
            (
                {"title": "Shake It Off", "artist": "Taylor Swift"},
                SongRequest("Shake It Off", "Taylor Swift"),
            ),
            ({"kind": "jazz"}, SongRequest(kind="jazz")),
            ({"artist": "Taylor Swift"}, SongRequest(artist="Taylor Swift")),
            ({"again": True}, SongRequest(again=True)),
            ({"again": False}, SongRequest()),
            ({"another": True}, SongRequest(another=True)),
            ({"another": "true", "again": 1}, SongRequest()),
        ],
    )
    def test_what_the_model_asked_for(
        self, arguments: dict[str, object], request_: SongRequest
    ) -> None:
        assert song_request(arguments) == request_

    @pytest.mark.parametrize(
        ("request_", "replay"),
        [
            (SongRequest(again=True), True),
            (SongRequest(kind="Song", again=True), True),  # a kind that says nothing
            (SongRequest("Let It Go", again=True), False),
            (SongRequest(artist="Queen", again=True), False),
            (SongRequest(kind="jazz", again=True), False),
            (SongRequest(again=True, another=True), False),
            (SongRequest(another=True), False),
            (SongRequest(), False),
        ],
    )
    def test_a_replay_asks_for_nothing_but_the_last_song(
        self, request_: SongRequest, replay: bool
    ) -> None:
        assert request_.replay is replay

    def test_whatever_the_model_wrote_wrongly_is_left_out(self) -> None:
        odd = {"title": "  Let   It\nGo ", "artist": 7, "kind": None, "again": "yes", "mood": "x"}
        assert song_request(odd) == SongRequest("Let It Go")
        assert len(song_request({"title": "la " * 200}).title) == 100


class TestPicking:
    async def test_a_titled_song_is_the_true_match_not_just_the_top_result(self) -> None:
        cover, real = song("Bring Me to Life", "Evanescence"), song("Frozen", "Madonna")
        library = FakeLibrary(songs=(cover, real))
        assert await jukebox(library).pick(SongRequest("Frozen")) == real
        assert library.queries == ["Frozen"]

    async def test_spelling_marks_and_small_words_do_not_matter(self) -> None:
        theme = song("Pokémon Theme", "Pokémon")
        wheels = song("The Wheels on the Bus", "Kids' Band")
        library = FakeLibrary(songs=(song("Other"), theme, wheels))
        box = jukebox(library)
        assert await box.pick(SongRequest("pokemon theme")) == theme
        assert await box.pick(SongRequest("Wheels On The Bus")) == wheels

    async def test_with_no_true_match_the_top_result_plays(self) -> None:
        top = song("Hapy Birthday To You")
        library = FakeLibrary(songs=(top, song("Other")))
        assert await jukebox(library).pick(SongRequest("Happy Birthday")) == top

    async def test_the_named_artist_s_recording_wins_over_others_of_that_title(self) -> None:
        cover = song("Shake It Off", "Kids Cover Band")
        real = song("Shake It Off (Taylor's Version)", "Taylor Swift")
        library = FakeLibrary(answers={"Shake It Off": (cover, real)}, songs=())
        assert await jukebox(library).pick(SongRequest("Shake It Off", "Taylor Swift")) == real
        assert library.queries == ["Shake It Off"]

    async def test_a_common_title_is_searched_again_with_the_artist(self) -> None:
        others = [song("Stay", f"Band {n}") for n in range(10)]
        real = song("STAY", "The Kid LAROI")
        answers = {"Stay": others, "Stay The Kid LAROI": (real,)}
        library = FakeLibrary(answers=answers, songs=())
        assert await jukebox(library).pick(SongRequest("Stay", "The Kid LAROI")) == real
        assert library.queries == ["Stay", "Stay The Kid LAROI"]

    async def test_the_artist_may_be_the_film_it_is_from(self) -> None:
        other = song("Let It Go", "James Bay", "Chaos and the Calm")
        film = song('Let It Go (From "Frozen")', "Idina Menzel", "Frozen (Soundtrack)")
        library = FakeLibrary(answers={"Let It Go": (other, film)}, songs=())
        assert await jukebox(library).pick(SongRequest("Let It Go", "Frozen")) == film

    async def test_an_artist_the_model_got_wrong_does_not_lose_the_song(self) -> None:
        real = song("We Don't Talk About Bruno", "Carolina Gaitán")
        cover = song("We Don't Talk About Bruno (Cover)", "Cover Band")
        library = FakeLibrary(answers={"We Don't Talk About Bruno": (real,)}, songs=(cover,))
        asked = SongRequest("We Don't Talk About Bruno", "Lin-Manuel Miranda")  # who wrote it
        assert await jukebox(library).pick(asked) == real

    async def test_nothing_found_is_no_song(self) -> None:
        library = FakeLibrary(songs=())
        assert await jukebox(library).pick(SongRequest("Zzz", "Qqq")) is None
        assert library.queries == ["Zzz", "Zzz Qqq"]

    async def test_a_kind_of_song_is_any_of_the_best_few_and_not_one_just_heard(self) -> None:
        songs = [song(f"Dino {n}") for n in range(20)]
        library = FakeLibrary(songs=songs)
        box = jukebox(library)
        picked = [await box.pick(SongRequest(kind="dinosaurs")) for _ in range(8)]
        assert sorted(picked, key=songs.index) == songs[:8]  # each once, none from further down
        assert set(library.queries) == {"dinosaurs"}

    async def test_an_artist_alone_is_any_of_their_songs(self) -> None:
        library = FakeLibrary(songs=[song(f"Hit {n}", "Taylor Swift") for n in range(3)])
        picked = await jukebox(library).pick(SongRequest(artist="Taylor Swift"))
        assert picked is not None
        assert picked.artist == "Taylor Swift"
        assert library.queries == ["Taylor Swift"]

    async def test_an_artist_s_own_songs_win_over_others_named_like_them(self) -> None:
        others = [song("Prince", "Band"), song("Rechazame", "Prince Royce")]
        theirs = [song("Kiss", "Prince"), song("Purple Rain", "Prince")]
        library = FakeLibrary(answers={"Prince": [*others, *theirs]}, songs=())
        box = jukebox(library)
        picked = [await box.pick(SongRequest(artist="Prince")) for _ in range(2)]
        assert sorted(picked, key=theirs.index) == theirs

    async def test_an_artist_with_no_songs_of_their_own_found_is_whatever_was(self) -> None:
        found = [song("You're Welcome", "Dwayne Johnson", "Moana")]
        library = FakeLibrary(answers={"Moana": found}, songs=())
        assert await jukebox(library).pick(SongRequest(artist="Moana")) == found[0]

    async def test_an_artist_and_a_kind_are_searched_together(self) -> None:
        library = FakeLibrary()
        await jukebox(library).pick(SongRequest(artist="Mariah Carey", kind="Christmas"))
        assert library.queries == ["Mariah Carey Christmas"]

    @pytest.mark.parametrize("kind", ["", "music", "Song", "anything", "popular"])
    async def test_nothing_in_particular_is_a_popular_song(self, kind: str) -> None:
        library = FakeLibrary()
        assert await jukebox(library).pick(SongRequest(kind=kind)) == HAPPY_BIRTHDAY
        assert library.queries == [""]

    async def test_a_kind_the_library_has_nothing_for_is_a_popular_song_too(self) -> None:
        library = FakeLibrary(answers={"songs to do the dishes to": ()})
        picked = await jukebox(library).pick(SongRequest(kind="songs to do the dishes to"))
        assert picked == HAPPY_BIRTHDAY
        assert library.queries == ["songs to do the dishes to", ""]

    async def test_any_song_is_a_popular_one_never_twice_in_a_row(self) -> None:
        songs = [song(f"Hit {n}") for n in range(3)]
        library = FakeLibrary(songs=songs)
        box = jukebox(library)
        picked = [await box.pick(SongRequest()) for _ in range(9)]
        assert library.queries == [""] * 9
        assert set(picked[:3]) == set(songs)
        assert all(a != b for a, b in itertools.pairwise(picked))

    async def test_two_listings_of_one_song_count_as_one(self) -> None:
        single, album = song("Hit", "Band", "Hit (Single)"), song("Hit", "Band", "Greatest")
        box = jukebox(FakeLibrary(songs=(single, album, song("Other"))))
        first, second = await box.pick(SongRequest()), await box.pick(SongRequest())
        assert {first.title, second.title} == {"Hit", "Other"}  # type: ignore[union-attr]

    async def test_again_is_the_song_picked_last(self) -> None:
        library = FakeLibrary(songs=[song(f"Hit {n}") for n in range(5)])
        box = jukebox(library)
        first = await box.pick(SongRequest())
        assert await box.pick(SongRequest(again=True)) == first
        assert library.queries == [""]

    async def test_again_with_the_last_song_s_name_is_still_a_replay(self) -> None:
        library = FakeLibrary()
        box = jukebox(library)
        await box.pick(SongRequest("Happy Birthday"))
        asked = SongRequest("happy birthday", "Benny Clavis", again=True)
        assert await box.pick(asked) == HAPPY_BIRTHDAY
        assert library.queries == ["Happy Birthday"]

    async def test_again_with_some_other_name_is_that_song(self) -> None:
        other = song("Let It Go", "Idina Menzel")
        library = FakeLibrary(answers={"Let It Go": (other,)})
        box = jukebox(library)
        await box.pick(SongRequest("Happy Birthday"))
        assert await box.pick(SongRequest("Let It Go", again=True)) == other

    async def test_again_before_any_song_is_any_song(self) -> None:
        assert await jukebox().pick(SongRequest(again=True)) == HAPPY_BIRTHDAY

    async def test_again_with_a_title_before_any_song_is_that_song(self) -> None:
        library = FakeLibrary()
        await jukebox(library).pick(SongRequest("Happy Birthday", again=True))
        assert library.queries == ["Happy Birthday"]


class TestAnother:
    SHARK = song("Baby Shark", "Pinkfong")
    MORE = (SHARK, song("Baby Shark (Remix)", "Pinkfong"), song("Monkey Banana", "Pinkfong"))

    def library(self) -> FakeLibrary:
        answers = {"Baby Shark": (self.SHARK,), "Pinkfong": self.MORE}
        return FakeLibrary(answers=answers, songs=[song(f"Hit {n}") for n in range(5)])

    async def test_after_one_named_song_another_is_more_by_who_made_it(self) -> None:
        library = self.library()
        box = jukebox(library)
        assert await box.pick(SongRequest("Baby Shark")) == self.SHARK
        second = await box.pick(SongRequest(another=True))
        third = await box.pick(SongRequest(another=True))
        assert {second, third} == set(self.MORE[1:])  # never the one just heard
        assert library.queries == ["Baby Shark", "Pinkfong", "Pinkfong"]

    async def test_the_last_song_s_name_repeated_by_the_model_is_not_a_new_wish(self) -> None:
        library = self.library()
        box = jukebox(library)
        await box.pick(SongRequest("Baby Shark"))
        echoed = SongRequest("baby shark", "Pinkfong", "song", another=True)
        assert await box.pick(echoed) in self.MORE[1:]
        assert library.queries == ["Baby Shark", "Pinkfong"]

    async def test_a_name_she_shortened_out_loud_is_still_the_last_song(self) -> None:
        film = song('Let It Go (From "Frozen")', "Idina Menzel")
        more = (film, song("Defying Gravity", "Idina Menzel"))
        library = FakeLibrary(answers={"Let It Go": (film,), "Idina Menzel": more}, songs=())
        box = jukebox(library)
        await box.pick(SongRequest("Let It Go"))
        assert await box.pick(SongRequest("Let It Go", another=True)) == more[1]

    async def test_after_a_kind_of_song_another_is_more_of_that_kind(self) -> None:
        songs = [song(f"Jazz {n}") for n in range(6)]
        library = FakeLibrary(answers={"jazz": songs}, songs=())
        box = jukebox(library)
        picked = [await box.pick(SongRequest(kind="jazz"))]
        picked += [await box.pick(SongRequest(another=True)) for _ in range(5)]
        assert sorted(picked, key=songs.index) == songs  # each once
        assert library.queries == ["jazz"] * 6

    async def test_after_any_song_another_is_any_other_song(self) -> None:
        library = FakeLibrary(songs=[song(f"Hit {n}") for n in range(3)])
        box = jukebox(library)
        first = await box.pick(SongRequest())
        assert await box.pick(SongRequest(another=True)) != first
        assert library.queries == ["", ""]

    @pytest.mark.parametrize(
        ("asked", "searched"),
        [
            (SongRequest("Happy Birthday", another=True), "Happy Birthday"),
            (SongRequest(kind="dinosaurs", another=True), "dinosaurs"),
            (SongRequest(artist="Raffi", another=True), "Raffi"),
            (SongRequest(artist="Pinkfong", kind="Christmas", another=True), "Pinkfong Christmas"),
        ],
    )
    async def test_another_that_names_something_new_is_that(
        self, asked: SongRequest, searched: str
    ) -> None:
        library = self.library()
        box = jukebox(library)
        await box.pick(SongRequest("Baby Shark"))
        await box.pick(asked)
        assert library.queries == ["Baby Shark", searched]

    async def test_with_nothing_else_by_them_another_is_a_popular_song(self) -> None:
        only = song("One Hit", "Wonder")
        hits = [song(f"Hit {n}") for n in range(3)]
        library = FakeLibrary(answers={"One Hit": (only,), "Wonder": ()}, songs=hits)
        box = jukebox(library)
        await box.pick(SongRequest("One Hit"))
        assert await box.pick(SongRequest(another=True)) in hits

    async def test_with_only_that_song_by_them_another_is_a_popular_song(self) -> None:
        only = song("One Hit", "Wonder")
        hits = [song(f"Hit {n}") for n in range(3)]
        library = FakeLibrary(answers={"One Hit": (only,), "Wonder": (only,)}, songs=hits)
        box = jukebox(library)
        await box.pick(SongRequest("One Hit"))
        assert await box.pick(SongRequest(another=True)) in hits
        assert library.queries == ["One Hit", "Wonder", ""]

    async def test_another_before_any_song_is_any_song(self) -> None:
        library = FakeLibrary()
        assert await jukebox(library).pick(SongRequest(another=True)) == HAPPY_BIRTHDAY
        assert library.queries == [""]

    async def test_again_after_another_is_the_other_song(self) -> None:
        box = jukebox(self.library())
        await box.pick(SongRequest("Baby Shark"))
        second = await box.pick(SongRequest(another=True))
        assert await box.pick(SongRequest(again=True)) == second


class TestIntro:
    def test_every_intro_names_the_song_and_who_made_it(self) -> None:
        for intro in LUCY.song_intros:
            said = intro.format(title="Happy Birthday", artist="Benny Clavis")
            assert "Happy Birthday" in said
            assert "Benny Clavis" in said
        assert "Benny Clavis" in jukebox().intro(HAPPY_BIRTHDAY)

    def test_asides_in_a_title_are_not_read_out(self) -> None:
        listed = song('Let It Go (From "Frozen"/Soundtrack Version) [Remastered]', "Idina Menzel")
        said = jukebox().intro(listed)
        assert "Let It Go, by Idina Menzel" in said
        assert "Frozen" not in said
        assert "(Intro)" in jukebox().intro(song("(Intro)"))  # nothing but an aside: said as is
        assert "CAN'T STOP THE FEELING, by" in jukebox().intro(song("CAN'T STOP THE FEELING!"))
        assert "by P!nk." in jukebox().intro(song("So What", "P!nk"))

    def test_needs_something_to_say(self) -> None:
        with pytest.raises(ValueError, match="intro"):
            Jukebox(FakeLibrary(), ())


def dbfs(clip: Pcm, start_s: float, end_s: float) -> float:
    samples = clip.samples()[round(start_s * clip.sample_rate) : round(end_s * clip.sample_rate)]
    return 20 * math.log10(float(np.sqrt(np.mean((samples / 32768.0) ** 2))))


class TestLoading:
    RATE = 8_000

    async def test_every_song_plays_as_loud_as_her_voice(self) -> None:
        clip = await jukebox(FakeLibrary(clip_s=4.0)).load(HAPPY_BIRTHDAY, self.RATE)
        assert clip.duration == pytest.approx(4.0)
        assert dbfs(clip, 1.0, 2.0) == pytest.approx(SPEECH_DBFS, abs=1.0)

    async def test_the_song_volume_scales_it(self) -> None:
        clip = await jukebox(FakeLibrary(clip_s=4.0), volume=0.5).load(HAPPY_BIRTHDAY, self.RATE)
        assert dbfs(clip, 1.0, 2.0) == pytest.approx(SPEECH_DBFS - 6.0, abs=1.0)

    async def test_it_fades_in_and_out(self) -> None:
        clip = await jukebox(FakeLibrary(clip_s=4.0)).load(HAPPY_BIRTHDAY, self.RATE)
        assert dbfs(clip, 0.0, 0.02) < dbfs(clip, 1.0, 2.0) - 20
        assert dbfs(clip, 3.98, 4.0) < dbfs(clip, 1.0, 2.0) - 20

    async def test_it_is_cued_as_music_with_a_dance(self) -> None:
        clip = await jukebox().load(HAPPY_BIRTHDAY, self.RATE)
        music, dance = clip.cues
        assert (music.kind, music.start_s, music.duration_s) == (CueKind.MUSIC, 0.0, clip.duration)
        assert (dance.kind, dance.move, dance.start_s) == (CueKind.MOVE, Move.DANCE, 0.0)

    async def test_the_same_song_again_is_not_fetched_twice(self) -> None:
        library = FakeLibrary()
        box = Jukebox(library, LUCY.song_intros, rng=random.Random(1))
        first = await box.load(HAPPY_BIRTHDAY, self.RATE)
        assert await box.load(HAPPY_BIRTHDAY, self.RATE) is first
        await box.load(song("Other"), self.RATE)
        assert [loaded.title for loaded in library.loaded] == ["Happy Birthday", "Other"]
