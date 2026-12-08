"""Songs from Audius (lucy.core.music): a free music service whose API needs no key.

* Search is ``tracks/search``; "any song" picks from ``tracks/trending``. Only tracks anyone
  may stream in full are offered: no gated, members-only, or deleted ones.
* ``tracks/{id}/stream`` redirects to an MP3 (320 kbps) on one of Audius's content nodes,
  decoded as it downloads (lucy.adapters.mp3). Nothing is saved: Audius's API terms allow
  only caching for the session.
"""

from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from typing import Any
from urllib.parse import quote, urlencode

from lucy.adapters.mp3 import decode_mp3
from lucy.adapters.openai_api import ApiClient
from lucy.core.audio import Pcm
from lucy.core.errors import ServiceError
from lucy.core.types import Song


class AudiusLibrary:
    def __init__(self, api: ApiClient, *, timeout_s: float = 10.0) -> None:
        self._api = api
        self._timeout_s = timeout_s

    async def find(self, query: str, limit: int) -> list[Song]:
        if query:
            path = f"tracks/search?{urlencode({'query': query, 'limit': limit})}"
        else:
            path = f"tracks/trending?{urlencode({'limit': limit})}"
        body = await self._api.get_json(path, timeout_s=self._timeout_s)
        found = body.get("data")
        if not isinstance(found, list):
            raise ServiceError("Audius sent no list of tracks")
        return [song for track in found if (song := _song(track)) is not None]

    async def stream(self, song: Song, sample_rate: int) -> AsyncGenerator[Pcm, None]:
        async with aclosing(decode_mp3(self._download(song), sample_rate)) as parts:
            async for part in parts:
                yield part

    async def _download(self, song: Song) -> AsyncGenerator[bytes, None]:
        path = f"tracks/{quote(song.id, safe='')}/stream"
        async with self._api.download(path, timeout_s=self._timeout_s) as body:
            async for chunk in body:
                yield chunk


def _song(track: Any) -> Song | None:
    """A track anyone may stream in full, or None."""
    if not isinstance(track, Mapping):
        return None
    access = track.get("access")
    if (
        not track.get("is_streamable")
        or track.get("is_stream_gated")
        or track.get("stream_conditions")
        or track.get("allowed_api_keys")
        or track.get("is_delete")
        or track.get("is_available") is False
        or (isinstance(access, Mapping) and access.get("stream") is False)
    ):
        return None
    user = track.get("user")
    artist = _name(user.get("name") or user.get("handle")) if isinstance(user, Mapping) else ""
    title = _name(track.get("title"))
    try:
        duration_s = float(track.get("duration") or 0)
    except (TypeError, ValueError):
        return None
    if not (title and artist and track.get("id")):
        return None
    return Song(str(track["id"]), title, artist, duration_s)


def _name(text: Any) -> str:
    """A title or artist as she would say it: "@dj_goose" is "dj goose"."""
    return " ".join(str(text or "").replace("_", " ").split()).lstrip("@")
