"""Songs from Audius, decoded as they download (lucy.adapters.audius, lucy.adapters.mp3)."""

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from lucy.adapters.audius import AudiusLibrary
from lucy.adapters.openai_api import ApiClient
from lucy.core.audio import Pcm
from lucy.core.errors import ServiceError, ServiceUnreachable
from lucy.core.types import Song

TONE = (Path(__file__).parent / "data" / "tone.mp3").read_bytes()  # 1 s of 440 Hz, 64 kbps
SONG = Song("D7KyD", "Tone", "Tester", 1.0)
NODE = "https://node.test/tracks/cidstream/Qm123?signature=x"

Handler = Callable[[httpx.Request], httpx.Response]


def library(handler: Handler) -> AudiusLibrary:
    api = ApiClient("https://api.test/v1", "", transport=httpx.MockTransport(handler))
    return AudiusLibrary(api, timeout_s=5.0)


def track(**fields: Any) -> dict[str, Any]:
    return {
        "id": "D7KyD",
        "title": "Happy Birthday",
        "duration": 164,
        "is_streamable": True,
        "is_stream_gated": False,
        "stream_conditions": None,
        "allowed_api_keys": None,
        "is_delete": False,
        "is_available": True,
        "access": {"stream": True, "download": True},
        "user": {"name": "Benny Clavis", "handle": "bennyclavis"},
    } | fields


async def pieces(
    data: bytes, size: int = 700, *, error_at: int | None = None
) -> AsyncIterator[bytes]:
    for start in range(0, len(data), size):
        if error_at is not None and start >= error_at:
            raise httpx.ReadError("connection reset")
        await asyncio.sleep(0)
        yield data[start : start + size]


def serving(body: Callable[[], Any], status: int = 200) -> Handler:
    """The API redirects the stream to a content node, which sends ``body()``."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.test":
            assert request.url.path == f"/v1/tracks/{SONG.id}/stream"
            return httpx.Response(302, headers={"location": NODE})
        assert str(request.url) == NODE
        return httpx.Response(status, content=body())

    return handler


async def collect(songs: AudiusLibrary, sample_rate: int = 8_000) -> list[Pcm]:
    return [part async for part in songs.stream(SONG, sample_rate)]


class TestFind:
    async def test_searches_without_a_key_for_songs_anyone_may_stream(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(
                200,
                json={
                    "data": [
                        track(),
                        track(id="g", is_stream_gated=True),
                        track(id="c", stream_conditions={"usdc_purchase": {}}),
                        track(id="k", allowed_api_keys=["0xabc"]),
                        track(id="s", is_streamable=False),
                        track(id="d", is_delete=True),
                        track(id="a", access={"stream": False}),
                        track(id="t", title=""),
                        track(id="u", title="Hi_There", user={"name": "@dj_goose"}),
                    ]
                },
            )

        songs = await library(handler).find("happy birthday", 10)
        assert songs == [
            Song("D7KyD", "Happy Birthday", "Benny Clavis", 164.0),
            Song("u", "Hi There", "dj goose", 164.0),
        ]
        (request,) = seen
        assert request.url.path == "/v1/tracks/search"
        assert request.url.params["query"] == "happy birthday"
        assert request.url.params["limit"] == "10"
        assert "authorization" not in request.headers

    async def test_any_song_comes_from_whats_trending(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            return httpx.Response(200, json={"data": [track()]})

        assert len(await library(handler).find("", 5)) == 1
        assert seen == ["/v1/tracks/trending"]

    async def test_an_odd_reply_is_a_service_error(self) -> None:
        songs = library(lambda request: httpx.Response(200, json={"data": {"oops": 1}}))
        with pytest.raises(ServiceError, match="no list"):
            await songs.find("x", 5)

    async def test_no_network_is_unreachable(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route to host")

        with pytest.raises(ServiceUnreachable):
            await library(handler).find("x", 5)


class TestStream:
    async def test_decodes_the_mp3_as_it_downloads(self) -> None:
        parts = await collect(library(serving(lambda: pieces(TONE))), sample_rate=8_000)
        assert len(parts) >= 4
        assert {part.sample_rate for part in parts} == {8_000}
        assert parts[0].duration == pytest.approx(0.25)
        assert sum(part.duration for part in parts) == pytest.approx(1.0, abs=0.1)
        loudest = max(int(abs(part.samples().astype(int)).max()) for part in parts)
        assert loudest > 1_000  # the tone (at 1/8 of full scale), not silence

    async def test_a_missing_song_is_a_service_error(self) -> None:
        songs = library(serving(lambda: b'{"error": "not found"}', status=404))
        with pytest.raises(ServiceError, match="404"):
            await collect(songs)

    async def test_something_that_is_not_an_mp3_is_a_service_error(self) -> None:
        songs = library(serving(lambda: b"<html>" + b"nope " * 2_000))
        with pytest.raises(ServiceError, match="decode"):
            await collect(songs)

    async def test_a_download_cut_off_plays_what_came_then_fails(self) -> None:
        songs = library(serving(lambda: pieces(TONE, error_at=len(TONE) // 2)))
        parts: list[Pcm] = []

        async def listen() -> None:
            async for part in songs.stream(SONG, 8_000):
                parts.append(part)

        with pytest.raises(ServiceError, match="connection reset"):
            await listen()
        assert 0 < sum(part.duration for part in parts) < 0.9

    async def test_stopping_early_closes_the_download(self) -> None:
        closed = asyncio.Event()

        async def endless() -> AsyncIterator[bytes]:
            try:
                while True:
                    async for chunk in pieces(TONE):
                        yield chunk
            finally:
                closed.set()

        stream = library(serving(endless)).stream(SONG, 8_000)
        first = await anext(stream)
        assert first.frames > 0
        await asyncio.wait_for(stream.aclose(), timeout=2.0)
        await asyncio.wait_for(closed.wait(), timeout=2.0)
