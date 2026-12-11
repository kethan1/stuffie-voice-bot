"""In-memory stand-ins for every port, so the core runs without hardware or network."""

import asyncio
import math
import random
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence

import numpy as np

from lucy.core.audio import Pcm
from lucy.core.conversation import Conversation
from lucy.core.metrics import TurnTimer
from lucy.core.music import Jukebox
from lucy.core.notes import NoteTaker
from lucy.core.phrases import Phrase, PhraseBook
from lucy.core.pipeline import TurnPipeline, TurnSettings
from lucy.core.ports import ChatModel, SetupStarter, SpeechToText, TextToSpeech, TurnLog
from lucy.core.safety import ReplyFilter, SafetyScreen
from lucy.core.types import (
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
from lucy.core.volume import Volume, VolumeSettings
from lucy.persona import LUCY

RATE = 1_000  # tiny sample rate keeps fake audio cheap


def tone(seconds: float, rate: int = 16_000, dbfs: float = -20.0) -> Pcm:
    t = np.arange(round(seconds * rate)) / rate
    amplitude = 10 ** (dbfs / 20) * math.sqrt(2)
    return Pcm.from_float(np.sin(2 * np.pi * 440 * t) * amplitude, rate)


async def until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.001)


class FakeSTT:
    def __init__(self, text: str = "why is the sky blue", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[Pcm] = []

    async def transcribe(self, speech: Pcm) -> str:
        self.calls.append(speech)
        if self.error:
            raise self.error
        return self.text


class FakeChat:
    def __init__(
        self,
        deltas: Sequence[str | ToolCall] = (
            "Honk! The sky ",
            "is blue because ",
            "of sunlight. ",
            "Neat?",
        ),
        error: Exception | None = None,
        error_after: int | None = None,
        delay: float = 0.0,
        in_words: Sequence[str] | None = None,
    ) -> None:
        self.deltas = list(deltas)
        self.in_words = in_words  # its reply when offered no tools, if that differs
        self.error = error
        self.error_after = error_after
        self.delay = delay
        self.calls: list[list[Message]] = []
        self.tools: list[Tool] = []  # offered with the last call
        self.closed = False

    async def stream(
        self, messages: Sequence[Message], tools: Sequence[Tool] = ()
    ) -> AsyncGenerator[str | ToolCall, None]:
        self.calls.append(list(messages))
        self.tools = list(tools)
        try:
            if self.error and self.error_after is None:
                raise self.error
            deltas = self.deltas if tools or self.in_words is None else self.in_words
            for index, delta in enumerate(deltas):
                if self.error and index == self.error_after:
                    raise self.error
                await asyncio.sleep(self.delay)
                yield delta
        finally:
            self.closed = True


class GatedChat(FakeChat):
    """Starts each reply only once ``opened`` is set."""

    def __init__(self, deltas: Sequence[str | ToolCall]) -> None:
        super().__init__(deltas)
        self.opened = asyncio.Event()

    async def stream(
        self, messages: Sequence[Message], tools: Sequence[Tool] = ()
    ) -> AsyncGenerator[str | ToolCall, None]:
        self.calls.append(list(messages))
        try:
            await self.opened.wait()
            for delta in self.deltas:
                yield delta
        finally:
            self.closed = True


class FakeTTS:
    """Renders each character as one sample, in ``parts`` equal parts per sentence."""

    sample_rate = RATE

    def __init__(
        self,
        error: Exception | None = None,
        *,
        parts: int = 1,
        error_after: int | None = None,
        sample: bytes = b"\x01\x00",
    ) -> None:
        self.texts: list[str] = []
        self.error = error
        self.error_after = error_after
        self.parts = parts
        self.sample = sample

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        self.texts.append(text)
        await asyncio.sleep(0)
        if self.error and self.error_after is None:
            raise self.error
        for index in range(self.parts):
            if self.error and index == self.error_after:
                raise self.error
            yield Pcm(self.sample * len(text), self.sample_rate)
            await asyncio.sleep(0)


class FakeSpeaker:
    """Plays each clip for ``seconds_per_clip`` of wall time, strictly in order."""

    def __init__(self, seconds_per_clip: float = 0.001) -> None:
        self.seconds_per_clip = seconds_per_clip
        self.played: list[Pcm] = []
        self.queued: list[tuple[Pcm, asyncio.Future[None]]] = []
        self.closed = 0
        self.volume_db = 0.0
        self._worker: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()

    def set_volume(self, db: float) -> None:
        self.volume_db = db

    def enqueue(self, audio: Pcm) -> asyncio.Future[None]:
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.queued.append((audio, future))
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._play())
        return future

    async def _play(self) -> None:
        while self.queued:
            audio, future = self.queued[0]
            if future.done():
                self.queued.pop(0)
                continue
            await asyncio.sleep(self.seconds_per_clip)
            if self.queued and self.queued[0][1] is future and not future.done():
                self.queued.pop(0)
                self.played.append(audio)
                future.set_result(None)

    def stop(self) -> bool:
        pending = [f for _, f in self.queued if not f.done()]
        for future in pending:
            future.cancel()
        self.queued.clear()
        return bool(pending)

    async def close(self) -> None:
        self.closed += 1
        self.stop()


HAPPY_BIRTHDAY = Song("hb1", "Happy Birthday", "Benny Clavis", "Party Songs", "https://a.test/hb1")


class FakeLibrary:
    """Songs from memory: ``answers`` by query, ``songs`` for any other.

    Every clip is ``clip_s`` of a loud tone, and takes ``load_s`` to load.
    """

    def __init__(
        self,
        songs: Sequence[Song] = (HAPPY_BIRTHDAY,),
        *,
        answers: Mapping[str, Sequence[Song]] | None = None,
        clip_s: float = 0.05,
        load_s: float = 0.0,
        find_error: Exception | None = None,
        load_error: Exception | None = None,
    ) -> None:
        self.songs = list(songs)
        self.answers = dict(answers or {})
        self.clip_s = clip_s
        self.load_s = load_s
        self.find_error = find_error
        self.load_error = load_error
        self.queries: list[str] = []
        self.loaded: list[Song] = []
        self.abandoned = 0  # loads cancelled before they finished

    async def find(self, query: str, limit: int) -> list[Song]:
        self.queries.append(query)
        await asyncio.sleep(0)
        if self.find_error:
            raise self.find_error
        return list(self.answers.get(query, self.songs))[:limit]

    async def load(self, song: Song, sample_rate: int) -> Pcm:
        self.loaded.append(song)
        try:
            await asyncio.sleep(self.load_s)
        except asyncio.CancelledError:
            self.abandoned += 1
            raise
        if self.load_error:
            raise self.load_error
        return tone(self.clip_s, sample_rate, dbfs=-6.0)


def jukebox(library: FakeLibrary | None = None, *, volume: float = 1.0) -> Jukebox:
    return Jukebox(library or FakeLibrary(), LUCY.song_intros, volume=volume, rng=random.Random(3))


class FakeMic:
    def __init__(self, recording: Pcm | None = None) -> None:
        self.recording = recording or tone(1.0)
        self.recording_now = False
        self.starts = 0

    async def start(self) -> None:
        self.recording_now = True
        self.starts += 1

    async def stop(self) -> Pcm:
        self.recording_now = False
        return self.recording


class FakeIndicator:
    def __init__(self) -> None:
        self.history: list[Status] = []

    def show(self, status: Status) -> None:
        self.history.append(status)

    @property
    def current(self) -> Status | None:
        return self.history[-1] if self.history else None


class FakePower:
    def __init__(self) -> None:
        self.modes: list[PowerMode] = []
        self.restored = False

    async def apply(self, mode: PowerMode) -> None:
        self.modes.append(mode)

    async def restore(self) -> None:
        self.restored = True


class FakeMotors:
    """Records every motor command with its event-loop time."""

    def __init__(self) -> None:
        self.moves: list[tuple[float, Motor, float]] = []
        self.awake = False
        self.sleeps = 0

    def drive(self, motor: Motor, power: float) -> None:
        self.moves.append((asyncio.get_running_loop().time(), motor, power))
        self.awake = self.awake or bool(power)

    def sleep(self) -> None:
        self.awake = False
        self.sleeps += 1

    def of(self, motor: Motor) -> list[tuple[float, float]]:
        """(time, power) of each command ``motor`` was given."""
        return [(at, power) for at, which, power in self.moves if which is motor]

    def powers(self, motor: Motor) -> list[float]:
        return [power for _, power in self.of(motor)]


class FakeWarmer:
    def __init__(self) -> None:
        self.count = 0

    def prewarm(self) -> None:
        self.count += 1


class FakeButton:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[ButtonEvent] = asyncio.Queue()
        self.now = 100.0

    def press(self, at: float | None = None) -> None:
        self.now = self.now if at is None else at
        self.queue.put_nowait(ButtonEvent(True, self.now))

    def release(self, after: float = 1.0) -> None:
        self.now += after
        self.queue.put_nowait(ButtonEvent(False, self.now))

    async def events(self) -> AsyncIterator[ButtonEvent]:
        while True:
            yield await self.queue.get()


class FakeResponder:
    """Stands in for TurnPipeline when testing the controller."""

    def __init__(self, respond_s: float = 0.0, say_s: float = 0.0) -> None:
        self.respond_s = respond_s
        self.say_s = say_s
        self.recordings: list[Pcm] = []
        self.knocks: list[bool] = []
        self.said: list[Phrase] = []
        self.cancelled = 0

    async def respond(self, recording: Pcm, timer: TurnTimer, *, knocked: bool = False) -> None:
        self.recordings.append(recording)
        self.knocks.append(knocked)
        try:
            await asyncio.sleep(self.respond_s)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise

    async def say(self, phrase: Phrase) -> None:
        self.said.append(phrase)
        try:
            await asyncio.sleep(self.say_s)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


class FakeLogbook:
    def __init__(self, error: Exception | None = None) -> None:
        self.turns: list[TurnRecord] = []
        self.error = error

    def record(self, turn: TurnRecord) -> None:
        if self.error:
            raise self.error
        self.turns.append(turn)


class FakeSetup:
    def __init__(self, *, available: bool = True, starts: bool = True) -> None:
        self.available = available
        self.starts = starts
        self.asked = 0

    async def start(self) -> bool:
        self.asked += 1
        return self.starts


def make_pipeline(
    *,
    stt: SpeechToText,
    chat: ChatModel,
    tts: TextToSpeech,
    speaker: "FakeSpeaker | None" = None,
    indicator: "FakeIndicator | None" = None,
    conversation: Conversation | None = None,
    logbook: TurnLog | None = None,
    setup: SetupStarter | None = None,
    settings: TurnSettings | None = None,
    music: Jukebox | None = None,
) -> TurnPipeline:
    """A real pipeline with Lucy's real screens and lines; fakes for the rest."""
    conversation = conversation or Conversation(4)
    speaker = speaker or FakeSpeaker()
    return TurnPipeline(
        stt=stt,
        chat=chat,
        tts=tts,
        input_screen=SafetyScreen(),
        reply_screen=ReplyFilter(),
        speaker=speaker,
        indicator=indicator or FakeIndicator(),
        phrases=PhraseBook(LUCY.lines, tts),
        conversation=conversation,
        notes=NoteTaker(conversation, FakeChat(["none"])),
        logbook=logbook or FakeLogbook(),
        volume=Volume(speaker, VolumeSettings()),
        music=music or jukebox(),
        setup=setup or FakeSetup(available=False),
        system_prompt=LUCY.system_prompt,
        settings=settings or TurnSettings(opening_honk_chance=0.0),
    )
