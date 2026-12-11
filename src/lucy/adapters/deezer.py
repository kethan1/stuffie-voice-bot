"""Songs from Deezer (lucy.core.music): the real recording, as a 30-second clip.

* Deezer's public API needs no key or account. ``search`` finds songs by title, artist, or
  film; ``chart/{genre}/tracks`` lists what is popular, overall or in one kind of music.
* Each track comes with a preview: 30 seconds of MP3 (~480 KB), downloaded whole and then
  decoded (lucy.adapters.mp3). Links to previews expire within minutes, so a failed one is
  looked up again by track id.
* Deezer reports its own failures as HTTP 200 with an ``error`` object.
* Nothing is saved to disk.
"""

import asyncio
import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlencode

from lucy.adapters.mp3 import decode_mp3
from lucy.adapters.openai_api import ApiClient, JsonObject
from lucy.core.audio import Pcm
from lucy.core.errors import RateLimited, ServiceError, ServiceUnreachable
from lucy.core.types import Song

log = logging.getLogger(__name__)

DEEZER_API = "https://api.deezer.com"

_EVERYTHING = 0  # the chart across all kinds of music
# Searching for "rock" finds songs with rock in the title, so a kind of music plays its chart.
_GENRES: dict[str, int] = {
    "pop": 132,
    "rap": 116,
    "hip hop": 116,
    "hiphop": 116,
    "reggaeton": 122,
    "rock": 152,
    "rock and roll": 152,
    "rock n roll": 152,
    "dance": 113,
    "dancing": 113,
    "disco": 113,
    "party": 113,
    "r and b": 165,
    "r&b": 165,
    "rnb": 165,
    "alternative": 85,
    "indie": 85,
    "christian": 186,
    "gospel": 186,
    "worship": 186,
    "electronic": 106,
    "electro": 106,
    "edm": 106,
    "techno": 106,
    "folk": 466,
    "reggae": 144,
    "jazz": 129,
    "country": 84,
    "salsa": 67,
    "classical": 98,
    "movie": 173,
    "movies": 173,
    "film": 173,
    "soundtrack": 173,
    "video game": 173,
    "metal": 464,
    "heavy metal": 464,
    "soul": 169,
    "funk": 169,
    "blues": 153,
    "latin": 197,
    "kids": 95,
    "kid": 95,
    "kids'": 95,
    "children's": 95,
    "childrens": 95,
    "children": 95,
}
_QUOTA = 4  # Deezer's error code for too many requests (50 in 5 seconds)
_LARGEST_CLIP = 4 * 1024 * 1024  # bytes; a preview is about 480 KB


class DeezerLibrary:
    def __init__(self, api: ApiClient, *, timeout_s: float = 5.0) -> None:
        self._api = api
        self._timeout_s = timeout_s

    async def find(self, query: str, limit: int) -> list[Song]:
        asked = " ".join(query.casefold().split())
        genre = _GENRES.get(asked) if asked else _EVERYTHING
        if genre is not None:
            songs = await self._songs(f"chart/{genre}/tracks?{urlencode({'limit': limit})}")
            if songs or not asked:
                return songs
        return await self._songs(f"search?{urlencode({'q': asked, 'limit': limit})}")

    async def load(self, song: Song, sample_rate: int) -> Pcm:
        if song.url:
            try:
                return await self._clip(song.url, sample_rate)
            except ServiceUnreachable:
                raise
            except ServiceError as error:  # most often an expired link
                log.info("the clip of %r failed (%s); looking it up again", song.title, error)
        return await self._clip(await self._preview(song), sample_rate)

    async def _songs(self, path: str) -> list[Song]:
        found = (await self._get(path)).get("data")
        if not isinstance(found, list):
            raise ServiceError("Deezer sent no list of tracks")
        return [song for track in found if (song := _song(track)) is not None]

    async def _preview(self, song: Song) -> str:
        """A fresh link to ``song``'s clip."""
        found = _song(await self._get(f"track/{quote(song.id, safe='')}"))
        if found is None:
            raise ServiceError(f"Deezer has no clip of {song.title!r}")
        return found.url

    async def _get(self, path: str) -> JsonObject:
        """Deezer's answer to ``path``, asked again once if it stalls or fails in passing."""
        try:
            return await self._answer(path)
        except (ServiceUnreachable, RateLimited):
            raise
        except ServiceError as error:
            log.info("Deezer failed (%s); asking once more", error)
            return await self._answer(path)

    async def _answer(self, path: str) -> JsonObject:
        body = await self._api.get_json(path, timeout_s=self._timeout_s)
        error = body.get("error")
        if not error:
            return body
        code = error.get("code") if isinstance(error, Mapping) else None
        message = error.get("message") if isinstance(error, Mapping) else error
        if code == _QUOTA:
            raise RateLimited(f"Deezer: {message}")
        raise ServiceError(f"Deezer: {message} (code {code})")

    async def _clip(self, url: str, sample_rate: int) -> Pcm:
        """The MP3 at ``url``, decoded; the download as a whole gets ``timeout_s``."""
        data = bytearray()
        try:
            async with (
                asyncio.timeout(self._timeout_s),
                self._api.download(url, timeout_s=self._timeout_s) as body,
            ):
                async for chunk in body:
                    data += chunk
                    if len(data) > _LARGEST_CLIP:
                        raise ServiceError("the song clip is far too large")
        except TimeoutError as error:
            raise ServiceError("the song clip took too long to download") from error
        return await asyncio.to_thread(decode_mp3, bytes(data), sample_rate)


def _song(track: Any) -> Song | None:
    """A track with a clip to play, or None."""
    if not isinstance(track, Mapping):
        return None
    artist, album = track.get("artist"), track.get("album")
    title = _text(track.get("title"))
    name = _text(artist.get("name")) if isinstance(artist, Mapping) else ""
    preview = track.get("preview")
    if not (title and name and track.get("id")):
        return None
    if not (isinstance(preview, str) and preview.startswith("https://")):
        return None
    record = _text(album.get("title")) if isinstance(album, Mapping) else ""
    return Song(str(track["id"]), title, name, record, preview)


def _text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""
