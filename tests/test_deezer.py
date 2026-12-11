"""Song clips from Deezer (lucy.adapters.deezer, lucy.adapters.mp3)."""

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from lucy.adapters.deezer import DeezerLibrary
from lucy.adapters.mp3 import decode_mp3
from lucy.adapters.openai_api import ApiClient
from lucy.core.errors import RateLimited, ServiceError, ServiceUnreachable
from lucy.core.types import Song

TONE = (Path(__file__).parent / "data" / "tone.mp3").read_bytes()  # 1 s of 440 Hz, 64 kbps
CLIP = "https://cdn.test/clips/hb1.mp3?exp=1"
FRESH = "https://cdn.test/clips/hb1.mp3?exp=2"
SONG = Song("3135556", "Happy Birthday", "Benny Clavis", "Party Songs", CLIP)

Handler = Callable[[httpx.Request], httpx.Response]


def library(handler: Handler, *, timeout_s: float = 5.0) -> DeezerLibrary:
    api = ApiClient("https://api.test", "", transport=httpx.MockTransport(handler))
    return DeezerLibrary(api, timeout_s=timeout_s)


def track(**fields: Any) -> dict[str, Any]:
    return {
        "id": 3135556,
        "title": "Happy Birthday",
        "artist": {"id": 1, "name": "Benny Clavis"},
        "album": {"id": 2, "title": "Party Songs"},
        "explicit_lyrics": False,
        "preview": CLIP,
    } | fields


def tracks(*found: Any) -> httpx.Response:
    return httpx.Response(200, json={"data": list(found), "total": len(found)})


class Requests:
    """Answers each request with the next of ``answers`` (the last one repeats)."""

    def __init__(self, *answers: httpx.Response | Exception) -> None:
        self.answers = list(answers)
        self.urls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.urls.append(str(request.url))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


class TestFind:
    async def test_a_search_finds_songs_with_clips_best_first(self) -> None:
        requests = Requests(
            tracks(
                track(),
                track(id=7, title="  Happy   Birthday (Live) ", artist={"name": "Stevie"}),
                track(id=8, preview=""),  # no clip to play
                track(id=9, preview="http://cdn.test/plain.mp3"),  # not over TLS
                track(id=10, title=""),
                track(id=11, artist={}),
                "junk",
            )
        )
        found = await library(requests).find("Happy  Birthday", 10)
        assert found == [SONG, Song("7", "Happy Birthday (Live)", "Stevie", "Party Songs", CLIP)]
        assert requests.urls == ["https://api.test/search?q=happy+birthday&limit=10"]

    async def test_explicit_songs_are_not_filtered_out(self) -> None:
        requests = Requests(tracks(track(explicit_lyrics=True)))
        assert await library(requests).find("happy birthday", 10) == [SONG]

    async def test_any_song_comes_from_the_chart(self) -> None:
        requests = Requests(tracks(track()))
        assert await library(requests).find("", 25) == [SONG]
        assert requests.urls == ["https://api.test/chart/0/tracks?limit=25"]

    @pytest.mark.parametrize(
        ("kind", "genre"), [("Jazz", 129), ("rock and roll", 152), ("hip hop", 116), ("kids", 95)]
    )
    async def test_a_kind_of_music_plays_its_chart(self, kind: str, genre: int) -> None:
        requests = Requests(tracks(track()))
        assert await library(requests).find(kind, 10) == [SONG]
        assert requests.urls == [f"https://api.test/chart/{genre}/tracks?limit=10"]

    async def test_an_empty_chart_falls_back_to_a_search(self) -> None:
        requests = Requests(tracks(), tracks(track()))
        assert await library(requests).find("jazz", 10) == [SONG]
        assert requests.urls[1] == "https://api.test/search?q=jazz&limit=10"

    async def test_nothing_found_is_an_empty_list(self) -> None:
        assert await library(Requests(tracks())).find("zzzz", 10) == []

    @pytest.mark.parametrize(
        "hiccup",
        [
            httpx.ReadTimeout("stalled"),
            httpx.Response(502, text="bad gateway"),
            httpx.Response(
                200, json={"error": {"type": "Exception", "message": "busy", "code": 700}}
            ),
            httpx.Response(200, text="<html>oops</html>"),
        ],
    )
    async def test_a_passing_failure_is_tried_once_more(
        self, hiccup: httpx.Response | Exception
    ) -> None:
        requests = Requests(hiccup, tracks(track()))
        assert await library(requests).find("happy birthday", 10) == [SONG]
        assert len(requests.urls) == 2

    async def test_a_lasting_failure_is_reported(self) -> None:
        requests = Requests(httpx.Response(200, json={"error": {"message": "no", "code": 800}}))
        with pytest.raises(ServiceError, match="Deezer: no"):
            await library(requests).find("happy birthday", 10)
        assert len(requests.urls) == 2

    async def test_too_many_requests_are_not_followed_by_another(self) -> None:
        quota = {"error": {"type": "Exception", "message": "Quota limit exceeded", "code": 4}}
        requests = Requests(httpx.Response(200, json=quota))
        with pytest.raises(RateLimited):
            await library(requests).find("happy birthday", 10)
        assert len(requests.urls) == 1

    async def test_no_network_is_reported_at_once(self) -> None:
        requests = Requests(httpx.ConnectError("no route to host"))
        with pytest.raises(ServiceUnreachable):
            await library(requests).find("happy birthday", 10)
        assert len(requests.urls) == 1

    async def test_an_answer_without_tracks_is_an_error(self) -> None:
        with pytest.raises(ServiceError, match="no list of tracks"):
            await library(Requests(httpx.Response(200, json={"total": 0}))).find("x", 10)


class TestLoad:
    async def test_the_clip_is_downloaded_and_decoded_at_the_asked_rate(self) -> None:
        requests = Requests(httpx.Response(200, content=TONE))
        clip = await library(requests).load(SONG, 8_000)
        assert clip.sample_rate == 8_000
        assert clip.duration == pytest.approx(1.0, abs=0.1)
        assert abs(clip.samples()).max() > 1_000
        assert requests.urls == [CLIP]

    @pytest.mark.parametrize(
        "stale",
        [
            httpx.Response(403, text="link expired"),
            httpx.Response(200, content=b"not an mp3 at all"),
            httpx.ReadError("connection reset"),
        ],
    )
    async def test_a_clip_that_fails_is_looked_up_again(
        self, stale: httpx.Response | Exception
    ) -> None:
        requests = Requests(
            stale,
            httpx.Response(200, json=track(preview=FRESH)),
            httpx.Response(200, content=TONE),
        )
        clip = await library(requests).load(SONG, 8_000)
        assert clip.duration == pytest.approx(1.0, abs=0.1)
        assert requests.urls == [CLIP, "https://api.test/track/3135556", FRESH]

    async def test_a_song_without_a_link_is_looked_up_first(self) -> None:
        requests = Requests(
            httpx.Response(200, json=track(preview=FRESH)), httpx.Response(200, content=TONE)
        )
        await library(requests).load(Song("3135556", "Happy Birthday", "Benny Clavis"), 8_000)
        assert requests.urls == ["https://api.test/track/3135556", FRESH]

    async def test_a_song_whose_clip_is_gone_is_an_error(self) -> None:
        requests = Requests(
            httpx.Response(403, text="link expired"), httpx.Response(200, json=track(preview=""))
        )
        with pytest.raises(ServiceError, match="no clip"):
            await library(requests).load(SONG, 8_000)

    async def test_a_clip_that_keeps_failing_is_an_error(self) -> None:
        requests = Requests(
            httpx.Response(200, content=b"junk"),
            httpx.Response(200, json=track(preview=FRESH)),
            httpx.Response(200, content=b"junk"),
        )
        with pytest.raises(ServiceError, match="MP3"):
            await library(requests).load(SONG, 8_000)
        assert len(requests.urls) == 3

    async def test_no_network_is_reported_at_once(self) -> None:
        requests = Requests(httpx.ConnectError("no route to host"))
        with pytest.raises(ServiceUnreachable):
            await library(requests).load(SONG, 8_000)
        assert requests.urls == [CLIP]

    async def test_a_download_that_is_far_too_large_is_dropped(self) -> None:
        requests = Requests(
            httpx.Response(200, content=bytes(5 * 1024 * 1024)),
            httpx.Response(200, json=track(preview=FRESH)),
            httpx.Response(200, content=bytes(5 * 1024 * 1024)),
        )
        with pytest.raises(ServiceError, match="too large"):
            await library(requests).load(SONG, 8_000)

    async def test_a_download_that_dawdles_is_given_up(self) -> None:
        async def trickle() -> AsyncIterator[bytes]:
            for _ in range(1_000):
                await asyncio.sleep(0.01)  # each read is quick; the whole is not
                yield TONE[:64]

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "api.test":
                return httpx.Response(200, json=track(preview=FRESH))
            return httpx.Response(200, content=trickle())

        with pytest.raises(ServiceError, match="too long"):
            await asyncio.wait_for(library(handler, timeout_s=0.1).load(SONG, 8_000), 2.0)


class TestDecoding:
    def test_stereo_or_mono_any_rate_becomes_mono_at_the_speaker_s_rate(self) -> None:
        low, high = decode_mp3(TONE, 8_000), decode_mp3(TONE, 22_050)
        assert low.duration == pytest.approx(high.duration, abs=0.01)
        assert high.frames == pytest.approx(22_050, rel=0.1)

    @pytest.mark.parametrize("data", [b"", b"plain text", bytes(2_000)])
    def test_data_that_is_not_an_mp3_is_an_error(self, data: bytes) -> None:
        with pytest.raises(ServiceError):
            decode_mp3(data, 8_000)
