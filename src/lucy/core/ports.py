"""Interfaces the core depends on; implemented in :mod:`lucy.adapters` and by test fakes."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from typing import Protocol

from lucy.core.audio import Pcm
from lucy.core.types import (
    Assessment,
    ButtonEvent,
    Message,
    Motor,
    PowerMode,
    Song,
    Status,
    Tool,
    ToolCall,
    TurnRecord,
)


class SpeechToText(Protocol):
    async def transcribe(self, speech: Pcm) -> str:
        """Empty if nothing was intelligible."""
        ...


class ChatModel(Protocol):
    def stream(
        self, messages: Sequence[Message], tools: Sequence[Tool] = ()
    ) -> AsyncGenerator[str | ToolCall, None]:
        """The reply as it is written, and any of ``tools`` the model asks for."""
        ...


class Screen(Protocol):
    def screen(self, text: str) -> Assessment: ...


class TextToSpeech(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        """Render one sentence, yielding audio parts as soon as each is ready."""
        ...


class MusicLibrary(Protocol):
    async def find(self, query: str, limit: int) -> list[Song]:
        """Songs for ``query`` (a title, an artist, a kind of music), best first; popular ones
        for ""."""
        ...

    async def load(self, song: Song, sample_rate: int) -> Pcm:
        """The song's audio, whole, at ``sample_rate``."""
        ...


class Microphone(Protocol):
    async def start(self) -> None: ...

    async def stop(self) -> Pcm:
        """Stop, close the device, and return everything captured."""
        ...


class Speaker(Protocol):
    def enqueue(self, audio: Pcm) -> asyncio.Future[None]:
        """Queue audio for gapless playback.

        Resolves once handed to the sound card; cancelling drops the clip if not yet playing.
        """
        ...

    def stop(self) -> bool:
        """Silence now and drop the queue; True if anything was playing."""
        ...

    def set_volume(self, db: float) -> None:
        """Gain in dB for clips queued from now on (negative is quieter)."""
        ...

    async def close(self) -> None:
        """Release the device so the amplifier can idle."""
        ...


class PlaybackListener(Protocol):
    """Notified of playback timing (drives :mod:`lucy.core.motion`)."""

    def playing(self, audio: Pcm, at: float) -> None:
        """``audio``'s first sample is heard at loop time ``at``."""
        ...

    def stopped(self) -> None:
        """Playback was cut short: nothing already reported will be heard."""
        ...


class Motors(Protocol):
    def drive(self, motor: Motor, power: float) -> None:
        """``power`` from -1 to 1; the sign picks the direction, 0 coasts."""
        ...

    def sleep(self) -> None:
        """Coast every motor with the driver's outputs off."""
        ...


class Button(Protocol):
    def events(self) -> AsyncIterator[ButtonEvent]: ...


class Indicator(Protocol):
    def show(self, status: Status) -> None: ...


class PowerControl(Protocol):
    async def apply(self, mode: PowerMode) -> None: ...

    async def restore(self) -> None:
        """Restore the system settings from before Lucy started."""
        ...


class SetupStarter(Protocol):
    @property
    def available(self) -> bool:
        """False off the Pi or without the systemd service."""
        ...

    async def start(self) -> bool:
        """Request setup mode and wait to be stopped for it; False if it did not start."""
        ...


class TurnLog(Protocol):
    def record(self, turn: TurnRecord) -> None:
        """Returns at once: no reply ever waits for the SD card."""
        ...


class Prewarmable(Protocol):
    def prewarm(self) -> None:
        """Start DNS/TCP/TLS setup for an imminent request."""
        ...
