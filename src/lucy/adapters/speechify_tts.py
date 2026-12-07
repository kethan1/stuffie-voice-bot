"""Lucy's cloud voice: Speechify's Simba model, streamed as raw PCM.

* ``simba-3.2`` ranked 11th of 103 in Artificial Analysis's blind TTS arena (Nov 2026).
* ~60 ms to first audio, so whole sentences can be sent (splitting mid-sentence sounds
  stitched) and still start about as fast as Piper renders a clause.
* Free plan: 500k chars/month (~3,000 replies), no card; when exhausted it refuses rather
  than bills, and :class:`lucy.core.speech.FallbackVoice` switches to Piper.
* Free-plan bursts of 10 requests, then 1/s: a rate-limited request (e.g. start-up
  pre-rendering) waits once for the requested ~1 s instead of switching voices.
* Raw PCM at the speaker's rate (``pcm_22050``): no decode or resample; passed on in ~100 ms
  parts. Shares the warm HTTP/2 client with Groq. Cloud synthesis keeps Pi clocks low.
* Pace: the goose filter's pitch-up speeds speech, so ``slower`` is sent as SSML
  ``<prosody rate="-7%">`` (tags aren't billed as characters).
* Voices differ by >12 dB and ``loudness_normalization`` does nothing to PCM (measured Dec
  2026), so :mod:`lucy.core.levelling` evens it out.
* Only ``<prosody>`` works on Simba 3 (emotion/emphasis tags are ignored), so character comes
  from the voice choice. Default ``carly``: the highest, quickest, brightest upbeat narrator;
  her energy sits at 1-4 kHz, where a toy speaker and a honk are. Low voices fall below
  what the speaker plays.
* Only Lucy's reply text is sent, never the child's voice.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any
from urllib.parse import urlencode
from xml.sax.saxutils import escape

from lucy.adapters.openai_api import ApiClient, JsonObject
from lucy.core.audio import SAMPLE_WIDTH, Pcm
from lucy.core.errors import ConfigError, RateLimited

log = logging.getLogger(__name__)

SAMPLE_RATES = (8_000, 16_000, 22_050, 24_000, 44_100, 48_000)
"""Speechify's raw PCM rates (``pcm_*`` output formats)."""
_MAX_RATE_LIMIT_WAIT_S = 1.5


class SpeechifySpeech:
    def __init__(
        self,
        api: ApiClient,
        *,
        voice_id: str,
        model: str = "simba-3.2",
        sample_rate: int = 22_050,
        slower: float = 1.0,
        timeout_s: float = 2.0,
        part_s: float = 0.1,
    ) -> None:
        if sample_rate not in SAMPLE_RATES:
            raise ConfigError(
                f"the cloud voice cannot stream {sample_rate} Hz audio "
                f"(it offers {', '.join(map(str, SAMPLE_RATES))} Hz)"
            )
        self._api = api
        self._model = model
        self._request: dict[str, Any] = {
            "voice_id": voice_id,
            "model": model,
            "output_format": f"pcm_{sample_rate}",
        }
        self._sample_rate = sample_rate
        self._rate = round((1 / slower - 1) * 100)
        self._timeout_s = timeout_s
        self._part_bytes = max(1, round(part_s * sample_rate)) * SAMPLE_WIDTH

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        payload = {**self._request, "input": self._paced(text)}
        if any(ch.isdigit() for ch in text):
            # Says "56" as "fifty-six"; costs a little latency, so only when needed.
            payload["options"] = {"text_normalization": True}
        try:
            async with aclosing(self._stream(payload)) as parts:
                async for part in parts:
                    yield part
            return
        except RateLimited as error:  # always raised before any audio
            wait_s = error.retry_after_s
            if wait_s is None or wait_s > _MAX_RATE_LIMIT_WAIT_S:
                raise
        log.debug("cloud voice rate-limited; retrying in %.1f s", wait_s)
        await asyncio.sleep(wait_s)
        async with aclosing(self._stream(payload)) as parts:
            async for part in parts:
                yield part

    def _paced(self, text: str) -> str:
        if self._rate == 0:
            return text
        return f'<speak><prosody rate="{self._rate:+d}%">{escape(text)}</prosody></speak>'

    async def _stream(self, payload: dict[str, Any]) -> AsyncGenerator[Pcm, None]:
        pending = bytearray()
        async with self._api.stream_bytes(
            "audio/stream", payload, timeout_s=self._timeout_s
        ) as body:
            async for data in body:
                pending += data
                if len(pending) >= self._part_bytes:
                    yield self._take(pending)
        if len(pending) >= SAMPLE_WIDTH:
            yield self._take(pending)

    def _take(self, pending: bytearray) -> Pcm:
        """Take whole samples from ``pending``; a trailing odd byte waits for its pair."""
        whole = len(pending) - len(pending) % SAMPLE_WIDTH
        audio = Pcm(bytes(pending[:whole]), self._sample_rate)
        del pending[:whole]
        return audio

    async def voices(self, locale: str = "en") -> list[JsonObject]:
        """Catalogue voices for this model, best first (for ``lucy voices``)."""
        voices: list[JsonObject] = []
        query = {"type": "shared", "locale": locale, "model": self._model, "limit": "200"}
        while True:
            body = await self._api.get_json(f"voices?{urlencode(query)}")
            voices.extend(v for v in body.get("voices") or () if isinstance(v, dict))
            if not body.get("has_more") or not body.get("next_cursor"):
                break
            query["cursor"] = str(body["next_cursor"])
        return sorted(voices, key=lambda v: (v.get("staff_pick_rank") or 999, str(v.get("id"))))
