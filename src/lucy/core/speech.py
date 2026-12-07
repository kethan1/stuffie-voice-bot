"""Cloud voice with per-sentence fallback to the on-device voice.

* Falls back only before any audio of the sentence has played; mid-sentence failures
  end the sentence rather than repeat it in another voice.
* After a failure the cloud voice rests (longer if the service asks), so later
  sentences do not each wait out the same timeout.
* A content refusal is never retried on the on-device voice.
"""

import logging
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing

from lucy.core.audio import Pcm, join
from lucy.core.errors import Backoff, ContentRefused, ServiceError, ServiceUnreachable
from lucy.core.ports import TextToSpeech

log = logging.getLogger(__name__)


async def render(tts: TextToSpeech, text: str) -> Pcm:
    """Synthesise ``text`` into one clip (keeping the parts' cues, such as honks)."""
    async with aclosing(tts.stream(text)) as parts:
        return join([part async for part in parts], tts.sample_rate)


class FallbackVoice:
    def __init__(
        self,
        primary: TextToSpeech,
        backup: TextToSpeech,
        *,
        available: Callable[[], bool] = lambda: True,
        rest_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if primary.sample_rate != backup.sample_rate:
            raise ValueError(
                f"both voices must share one sample rate, not {primary.sample_rate} Hz "
                f"and {backup.sample_rate} Hz"
            )
        self._primary = primary
        self._backup = backup
        self._available = available  # False while the network is known to be down
        self._backoff = Backoff(rest_s, clock)
        self._recovery_callbacks: list[Callable[[], None]] = []

    @property
    def sample_rate(self) -> int:
        return self._backup.sample_rate

    def on_recovery(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` when the cloud voice works again, e.g. to re-render cached lines."""
        self._recovery_callbacks.append(callback)

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        if self._available() and not self._backoff.resting:
            produced = False
            try:
                async with aclosing(self._primary.stream(text)) as parts:
                    async for part in parts:
                        produced = True
                        yield part
            except ContentRefused:
                raise
            except ServiceError as error:
                if produced:
                    raise
                self._rest(error)
            else:
                if self._backoff.succeeded():
                    log.info("the cloud voice is back")
                    for callback in self._recovery_callbacks:
                        callback()
                return
        async with aclosing(self._backup.stream(text)) as parts:
            async for part in parts:
                yield part

    def _rest(self, error: ServiceError) -> None:
        was_failing = self._backoff.failing
        # Unreachable: ``available`` skips it until the connection is back.
        self._backoff.failed(error, 0.0 if isinstance(error, ServiceUnreachable) else None)
        if was_failing:
            log.debug("cloud voice still failing: %s: %s", type(error).__name__, error)
            return
        log.warning(
            "cloud voice failed (%s: %s); using the on-device voice", type(error).__name__, error
        )
