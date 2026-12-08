"""MP3 to Lucy's PCM while it downloads; miniaudio decodes and resamples in C.

* The download task pours bytes into a feed; the decoder pulls from it on a worker thread,
  one short part at a time, so the event loop never waits on either.
* Parts come out mono at the speaker's rate, so they queue like her voice.
* Stopping ends the feed, so a decoder waiting on the network returns at once.
"""

import array
import asyncio
import logging
import threading
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

import miniaudio

from lucy.core.audio import Pcm
from lucy.core.errors import ServiceError

log = logging.getLogger(__name__)

Decoder = Any  # miniaudio's sample generator


class _Feed(miniaudio.StreamableSource):  # type: ignore[misc]
    """Downloaded bytes waiting for the decoder thread."""

    def __init__(self) -> None:
        self._data = bytearray()
        self._ended = False
        self._ready = threading.Condition()

    def put(self, data: bytes) -> None:
        with self._ready:
            self._data += data
            self._ready.notify()

    def end(self) -> None:
        """No more bytes: the decoder reads what is left, then reaches the end."""
        with self._ready:
            self._ended = True
            self._ready.notify()

    def read(self, num_bytes: int) -> bytes:
        """Decoder thread: up to ``num_bytes``, waiting for some; b"" only at the end."""
        with self._ready:
            self._ready.wait_for(lambda: bool(self._data) or self._ended)
            chunk = bytes(self._data[:num_bytes])
            del self._data[:num_bytes]  # O(1) from the front of a bytearray
            return chunk


async def decode_mp3(
    chunks: AsyncGenerator[bytes, None], sample_rate: int, *, part_s: float = 0.25
) -> AsyncGenerator[Pcm, None]:
    """``chunks`` (iterated on a task of its own) decoded into parts of about ``part_s``."""
    feed = _Feed()
    turn = threading.Lock()  # a generator may run on only one thread at a time
    pouring = asyncio.create_task(_pour(chunks, feed), name="mp3-download")
    decoder: Decoder = None
    try:
        try:
            decoder = await asyncio.to_thread(
                _open, feed, sample_rate, max(1, round(part_s * sample_rate))
            )
            while (samples := await asyncio.to_thread(_next, decoder, turn)) is not None:
                yield Pcm(samples.tobytes(), sample_rate)
        except miniaudio.MiniaudioError as error:
            if pouring.done() and not pouring.cancelled() and pouring.exception() is not None:
                await pouring  # the download's error says more
            raise ServiceError(f"could not decode the song: {error}") from error
        await pouring  # the decoder ends early if the download failed part-way
    finally:
        feed.end()
        pouring.cancel()
        await asyncio.wait({pouring})  # it closes the download on its own task
        if decoder is not None:  # not awaited: barge-in never waits on the decoder
            asyncio.get_running_loop().run_in_executor(None, _close, decoder, turn)


async def _pour(chunks: AsyncGenerator[bytes, None], feed: _Feed) -> None:
    try:
        async with aclosing(chunks) as data:
            async for chunk in data:
                feed.put(chunk)
    finally:
        feed.end()


def _open(feed: _Feed, sample_rate: int, frames: int) -> Decoder:
    """Worker thread: reads the first frame, so it waits for the download to start."""
    return miniaudio.stream_any(
        feed,
        source_format=miniaudio.FileFormat.MP3,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=sample_rate,
        frames_to_read=frames,
    )


def _next(decoder: Decoder, turn: threading.Lock) -> "array.array[int] | None":
    with turn:
        samples: array.array[int] | None = next(decoder, None)
        return samples


def _close(decoder: Decoder, turn: threading.Lock) -> None:
    with turn:
        try:
            decoder.close()
        except Exception:
            log.debug("the MP3 decoder did not close cleanly", exc_info=True)
