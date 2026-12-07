"""Microphone and speaker on PortAudio/ALSA (via ``sounddevice``).

* The mic stream exists only while the button is held; nothing reads the mic otherwise.
* The speaker stream is open from conversation start until dormant (idle speaker, no
  callback waking the CPU).
* Playback is a PortAudio callback over a queue of clips: sample-accurate splicing, silence
  on an empty queue, ``stop()`` within one block (~46 ms) for barge-in.
* The :class:`~lucy.core.ports.PlaybackListener` (motors) is told when each clip is heard,
  sample-accurate via ``outputBufferDacTime``.
* Volume changes only the card's ALSA mixer (capped at ``speaker_max_db``), never samples, so
  the beak opens the same at any volume. A card without a playback control can't change.

Unplugged speaker (USB cable loose inside the goose) recovers without a restart:

* A stream whose card is gone stops asking for audio. PortAudio on ALSA polls ~2,000 times
  (~13 s on the Pi), calling it active and unstoppable meanwhile. So if nothing was asked for
  in 1 s (checked twice a second while clips wait, and on each enqueue), waiting clips fail
  and the stream is dropped; the next clip opens a new one.
* With no speaker plugged in, sounds fail without asking PortAudio: opening a vanished card
  can abort the whole process on ALSA.
* PortAudio lists cards only once, at load. :class:`_Streams` re-lists when no stream is open
  to find a card plugged in later.
* With no device configured, ALSA's default is pointed (:mod:`lucy.adapters.sound_cards`) at
  ``audio.speaker_card`` if present, else any USB speaker, before each open.
"""

import asyncio
import contextlib
import logging
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from time import monotonic
from typing import Any

from lucy.adapters import sound_cards
from lucy.adapters.mixer import CardVolume, Mixer
from lucy.adapters.sound_cards import Kind
from lucy.core.audio import SAMPLE_WIDTH, Pcm
from lucy.core.errors import AudioDeviceError
from lucy.core.ports import PlaybackListener
from lucy.core.tasks import BackgroundTasks
from lucy.core.volume import VolumeSettings

log = logging.getLogger(__name__)

Device = int | str | None

# A stream silent this long has lost its card, though PortAudio still calls it active.
_STALLED_S = 1.0


def import_sounddevice() -> Any:
    """Import ``sounddevice``, or say how to install PortAudio."""
    try:
        import sounddevice
    except OSError as error:  # only the Linux wheel lacks a bundled PortAudio
        raise AudioDeviceError(
            f"{error} (on Debian or Ubuntu: sudo apt install libportaudio2)"
        ) from error
    return sounddevice


class _Streams:
    """Opens and closes PortAudio streams, re-listing cards to find newly plugged ones.

    PortAudio opens only cards on its load-time list, and re-listing closes every open stream,
    so a failed open retries after a re-list only when no other stream (e.g. the mic) is open.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()  # one open at a time keeps the count right
        self._open = 0
        self.cards: dict[Kind, str | None] = {}
        """Card each kind of stream last opened on, if known (for its volume)."""

    def open(
        self, sd: Any, device: Device, kind: Kind, create: Callable[[], Any], card: str = ""
    ) -> Any:
        """Start ``create``'s stream; with no ``device``, route ALSA's default to ``card`` first."""
        with self._lock:
            route = sound_cards.route(kind, card) if device is None else None
            if route is not None and route.card is None and route.wanted:
                # PortAudio may abort() opening a vanished card (pa_linux_alsa.c assertion).
                raise AudioDeviceError(str(route))
            try:
                try:
                    stream = create()
                except Exception:
                    if self._open or _listed(sd, device, kind):
                        raise  # a re-list would close a stream in use, or not help
                    with contextlib.suppress(Exception):
                        sd._terminate()
                    sd._initialize()
                    stream = create()
                    log.info("found the %s sound card that was plugged in", kind)
            except Exception as error:
                if route is not None and route.card is None:
                    raise AudioDeviceError(f"{error} ({route})") from error
                raise
            self._open += 1
            self.cards[kind] = route.card.id if route is not None and route.card else None
            return stream

    def shut(self, stream: Any) -> None:
        try:
            try:
                stream.stop()
            finally:
                stream.close()
        finally:
            with self._lock:
                self._open -= 1


def _listed(sd: Any, device: Device, kind: str) -> bool:
    """True if ``device`` is on PortAudio's card list.

    If ALSA's "default" had no card when PortAudio listed, it falls back to the first raw card,
    which can't resample ("Invalid sample rate"), so that list counts as stale too.
    """
    try:
        info = sd.query_devices(device, kind)
        if device is None and info.get("hostapi") is not None:
            alsa = sd.query_hostapis(info["hostapi"]).get("name") == "ALSA"
            return not alsa or info.get("name") == "default"
    except Exception:
        return False
    return True


def _started(stream: Any) -> Any:
    """Start a stream, closing it on failure so it doesn't keep the card busy."""
    try:
        stream.start()
    except BaseException:
        stream.close()
        raise
    return stream


_streams = _Streams()


class SoundDeviceMicrophone:
    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        device: Device = None,
        card: str = "",
        max_seconds: float = 20.0,
        block_s: float = 0.05,
    ) -> None:
        if device is None:
            sound_cards.route("input", card)  # before PortAudio first lists the sound cards
        self._sd = import_sounddevice()
        self._sample_rate = sample_rate
        self._device = device
        self._card = card
        self._max_bytes = round(max_seconds * sample_rate) * SAMPLE_WIDTH
        self._blocksize = round(block_s * sample_rate)
        self._stream: Any = None
        self._chunks: list[bytes] = []
        self._captured = 0
        self._overflows = 0

    async def start(self) -> None:
        if self._stream is not None:
            return
        self._chunks, self._captured, self._overflows = [], 0, 0
        try:
            self._stream = await asyncio.to_thread(
                _streams.open, self._sd, self._device, "input", self._create_stream, self._card
            )
        except Exception as error:
            raise AudioDeviceError(f"cannot open the microphone: {error}") from error

    async def stop(self) -> Pcm:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                await asyncio.to_thread(_streams.shut, stream)
            except Exception as error:
                raise AudioDeviceError(f"cannot stop the microphone: {error}") from error
        if self._overflows:
            log.warning("microphone dropped audio %d time(s)", self._overflows)
        data, self._chunks = b"".join(self._chunks), []
        return Pcm(data, self._sample_rate)

    def _create_stream(self) -> Any:
        return _started(
            self._sd.RawInputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
                device=self._device,
                blocksize=self._blocksize,
                latency="low",
                callback=self._on_audio,
            )
        )

    def _on_audio(self, indata: Any, frames: int, time: Any, status: Any) -> None:
        if status.input_overflow:
            self._overflows += 1
        if self._captured < self._max_bytes:
            chunk = bytes(indata)
            self._chunks.append(chunk)
            self._captured += len(chunk)


@dataclass(eq=False, slots=True)
class _Clip:
    audio: Pcm
    data: memoryview
    future: asyncio.Future[None]
    offset: int = 0


class SoundDeviceSpeaker:
    def __init__(
        self,
        *,
        sample_rate: int,
        device: Device = None,
        card: str = "",
        latency_s: float = 0.08,
        blocksize: int = 1024,
        volume: VolumeSettings | None = None,
        listener: PlaybackListener | None = None,
        mixer: Callable[[str], CardVolume] = Mixer,
    ) -> None:
        if device is None:
            sound_cards.route("output", card)  # before PortAudio first lists the sound cards
        self._sd = import_sounddevice()
        self._sample_rate = sample_rate
        self._device = device
        self._card = card
        self._latency_s = latency_s
        self._delay_s = latency_s  # until the stream reports its real latency
        self._blocksize = blocksize
        self._listener = listener
        self._silence = bytes(blocksize * SAMPLE_WIDTH)
        self._lock = threading.Lock()
        self._queue: deque[_Clip] = deque()
        self._generation = 0  # bumped by stop() to stale older reports
        self._stream: Any = None
        self._ended: threading.Event | None = None  # set when PortAudio stops self._stream
        self._asked_at = 0.0  # last callback (or start)
        self._opening: asyncio.Task[None] | None = None
        self._watchdog: asyncio.Task[None] | None = None
        self._tasks = BackgroundTasks()
        self._loop: asyncio.AbstractEventLoop | None = None
        # No settings (e.g. a one-off tool): leave the card's volume alone.
        self._settings = volume or VolumeSettings(speaker_mixer=False)
        self._volume_db = 0.0  # child's request, relative to her usual loudness
        self._card_id: str | None = None
        self._has_mixer = self._settings.speaker_mixer  # until a card says it has none
        self._make_mixer = mixer
        self._mixers: dict[str, CardVolume] = {}
        self._tuning = asyncio.Lock()
        self._failing = False  # last open failed (logged once)

    def set_volume(self, db: float) -> None:
        """Set the card's mixer volume for ``db``."""
        self._volume_db = db
        if self._has_mixer and self._stream is not None:
            self._tune_soon()

    def enqueue(self, audio: Pcm) -> asyncio.Future[None]:
        if audio.sample_rate != self._sample_rate:
            raise ValueError(f"speaker runs at {self._sample_rate} Hz, got {audio.sample_rate} Hz")
        self._loop = asyncio.get_running_loop()
        self._check_stream()  # before queueing, so a dead stream doesn't take this clip
        future: asyncio.Future[None] = self._loop.create_future()
        clip = _Clip(audio, memoryview(audio.data), future)
        with self._lock:
            self._queue.append(clip)
        future.add_done_callback(partial(self._withdraw, clip))
        self._ensure_open()
        if self._watchdog is None or self._watchdog.done():
            self._watchdog = asyncio.create_task(self._watch(), name="speaker-watchdog")
        return future

    def stop(self) -> bool:
        clips = self._take_queued()
        for clip in clips:
            clip.future.cancel()
        if self._listener is not None:
            self._listener.stopped()
        return bool(clips)

    async def open(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._check_stream()
        self._ensure_open()
        if self._opening is not None:
            await asyncio.shield(self._opening)
        if self._stream is None:
            raise AudioDeviceError("the speaker could not be opened")

    async def close(self) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
        if self._opening is not None and not self._opening.done():
            await asyncio.wait({self._opening})
        self._check_stream()  # stopping a stream whose card is gone can stall PortAudio
        stream, self._stream, self._ended = self._stream, None, None
        self.stop()
        if stream is not None:
            await self._shut(stream, logging.WARNING)
            log.debug("speaker closed")

    def _ensure_open(self) -> None:
        if self._stream is None and (self._opening is None or self._opening.done()):
            self._opening = asyncio.create_task(self._open(), name="speaker-open")

    async def _open(self) -> None:
        ended = threading.Event()
        create = partial(self._create_stream, ended)
        try:
            stream = await asyncio.to_thread(
                _streams.open, self._sd, self._device, "output", create, self._card
            )
        except Exception as error:
            # Every sound retries, so log the error only once while the speaker is gone.
            log.log(
                logging.DEBUG if self._failing else logging.ERROR,
                "cannot open the speaker: %s",
                error,
            )
            self._failing = True
            self._fail_queued(f"cannot open the speaker: {error}")
            return
        self._stream, self._ended = stream, ended
        self._card_id = _streams.cards.get("output")
        if self._failing:
            self._failing = False
            log.warning("the speaker works again")
        log.debug("speaker opened")
        self._tune_soon()  # a swapped or replugged card has its own volume
        if ended.is_set():
            self._lost()  # stopped before the event loop saw it start

    def _create_stream(self, ended: threading.Event) -> Any:
        def finished() -> None:
            """PortAudio: stream stopped (by close() or its card went)."""
            ended.set()
            if self._loop is not None:
                with contextlib.suppress(RuntimeError):  # loop closed: shutting down
                    self._loop.call_soon_threadsafe(self._stream_ended, ended)

        stream = self._sd.RawOutputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="int16",
            device=self._device,
            blocksize=self._blocksize,
            latency=self._latency_s,
            callback=self._fill,
            finished_callback=finished,
        )
        self._delay_s = float(getattr(stream, "latency", None) or self._latency_s)
        self._asked_at = monotonic()
        return _started(stream)

    def _tune_soon(self) -> None:
        if self._settings.speaker_mixer and self._loop is not None:
            self._tasks.spawn(self._tune(), "speaker-volume")

    async def _tune(self) -> None:
        """Set the card's mixer to the current volume, and learn whether it has a mixer."""
        async with self._tuning:
            card = self._card_id
            if card is None:  # device named by hand, or chosen by asound.conf
                self._has_mixer = False
                return
            mixer = self._mixers.setdefault(card, self._make_mixer(card))
            settings = self._settings
            # Capped at speaker_max_db, or at speaker_db if that is louder.
            wanted = min(
                settings.speaker_db + self._volume_db,
                max(settings.speaker_db, settings.speaker_max_db),
            )
            level = await asyncio.to_thread(mixer.set_db, wanted)
            if card != self._card_id:
                return  # speaker changed meanwhile; its own tune follows
            self._has_mixer = level is not None
            if level is None:
                return
            log.debug("speaker volume: %s at %.1f dB", card, level)
            if abs(level - wanted) > 0.5:
                log.info(
                    "the %s card's volume stops at %.1f dB (asked for %.1f)", card, level, wanted
                )

    def _stream_ended(self, ended: threading.Event) -> None:
        """Event loop: a stream stopped; unless close() did it, the speaker is gone."""
        if ended is self._ended:
            self._lost()

    async def _watch(self) -> None:
        """While clips wait, catch a stalled stream instead of waiting ~13 s for PortAudio."""
        while True:
            await asyncio.sleep(_STALLED_S / 2)
            with self._lock:
                waiting = bool(self._queue)
            if not waiting:
                return  # the next clip restarts the watch
            self._check_stream()

    def _check_stream(self) -> None:
        """Catch a stalled stream before PortAudio reports it."""
        if self._stream is not None and monotonic() - self._asked_at > _STALLED_S:
            self._lost()

    def _lost(self) -> None:
        """Speaker gone: fail queued clips, drop the stream (closed in the background,
        as PortAudio can be slow to release a vanished card) so the next clip reopens."""
        stream, self._stream, self._ended = self._stream, None, None
        log.warning("the speaker stopped working (unplugged?); the next sound opens it again")
        self._fail_queued("the speaker stopped working")
        if self._listener is not None:
            self._listener.stopped()
        self._tasks.spawn(self._shut(stream, logging.DEBUG), "speaker-discard")

    def _take_queued(self) -> list[_Clip]:
        """Empty the queue and stale any pending playing reports."""
        with self._lock:
            clips = list(self._queue)
            self._queue.clear()
            self._generation += 1
        return clips

    def _fail_queued(self, reason: str) -> None:
        for clip in self._take_queued():
            if not clip.future.done():
                clip.future.set_exception(AudioDeviceError(reason))

    async def _shut(self, stream: Any, level: int) -> None:
        """Stop and close a stream; a just-unplugged speaker may refuse both."""
        try:
            await asyncio.to_thread(_streams.shut, stream)
        except Exception as error:
            log.log(level, "the speaker did not close cleanly: %s", error)

    def _withdraw(self, clip: _Clip, future: asyncio.Future[None]) -> None:
        if not future.cancelled():
            return
        with self._lock:
            try:
                self._queue.remove(clip)
            except ValueError:
                return
            cut_short = clip.offset > 0
            if cut_short:
                self._generation += 1
        if cut_short and self._listener is not None:
            self._listener.stopped()  # a started clip was cut short

    def _fill(self, outdata: Any, frames: int, timing: Any, status: Any) -> None:
        """PortAudio callback (audio thread): copy queued clips, pad with silence."""
        self._asked_at = monotonic()
        need = len(outdata)
        filled = 0
        finished: list[asyncio.Future[None]] = []
        started: list[tuple[Pcm, int]] = []  # (clip, byte offset) starting in this buffer
        with self._lock:
            generation = self._generation
            while filled < need and self._queue:
                clip = self._queue[0]
                if clip.offset == 0 and self._listener is not None:
                    started.append((clip.audio, filled))
                take = min(need - filled, len(clip.data) - clip.offset)
                outdata[filled : filled + take] = clip.data[clip.offset : clip.offset + take]
                clip.offset += take
                filled += take
                if clip.offset >= len(clip.data):
                    self._queue.popleft()
                    finished.append(clip.future)
        if filled < need:
            outdata[filled:need] = self._silence[: need - filled]
        if self._loop is None:
            return
        for future in finished:
            self._loop.call_soon_threadsafe(_resolve, future)
        if started:
            heard_at = monotonic() + self._output_delay(timing)
            for audio, offset in started:
                at = heard_at + offset / SAMPLE_WIDTH / self._sample_rate
                self._loop.call_soon_threadsafe(self._report, generation, audio, at)

    def _output_delay(self, timing: Any) -> float:
        """Seconds until this buffer's first sample is heard."""
        dac = getattr(timing, "outputBufferDacTime", 0.0) or 0.0
        now = getattr(timing, "currentTime", 0.0) or 0.0
        if dac > 0 and now > 0 and 0 <= dac - now < 1.0:
            return float(dac - now)
        return self._delay_s  # some host APIs leave the times at zero

    def _report(self, generation: int, audio: Pcm, at: float) -> None:
        """Event loop: report a clip playing, unless stop() came since."""
        if generation == self._generation and self._listener is not None:
            self._listener.playing(audio, at)


def _resolve(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)
