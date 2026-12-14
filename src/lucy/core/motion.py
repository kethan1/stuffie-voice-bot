"""Beak and body motors (L293D, docs/HARDWARE.md) in time with Lucy's sound.

The beak is spring-return: it opens with loudness per 25 ms frame and closes over a few
frames. The body flaps on honk cues, bobs at phrase starts, tilts while thinking, and plays
a :class:`Routine` on move cues. Through a song the beak follows the tune instead. Nothing
moves while listening (motor noise), and chimes keep the beak shut. Moves are timed against
when audio reaches the speaker, ``lead_s`` early. ``max_hold_s`` rests a stalled motor before
it overheats in the plush; idle motors coast.
"""

import asyncio
import heapq
import itertools
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from lucy.core.audio import CueKind, Pcm
from lucy.core.levelling import SPEECH_DBFS
from lucy.core.ports import Motors
from lucy.core.types import Motor, Move, Status, ranged

log = logging.getLogger(__name__)

Levels = npt.NDArray[np.float64]

FRAME_S = 0.025
"""Beak update period; faster than a motor can follow."""
# Relative to the levelled speech level (lucy.core.levelling).
_QUIET_DBFS = SPEECH_DBFS - 16.0  # gap between words: shut
_LOUD_DBFS = SPEECH_DBFS + 2.0  # stressed syllable: wide open
_POSITIONS = 10  # round to tenths: finer steps are invisible and cost writes
_CLOSING_PER_FRAME = 0.34  # about 75 ms to shut fully
_PAUSE_S = 0.25  # quiet needed before a phrase start
_PHRASE_LEVEL = 0.3  # beak opening that counts as a phrase start
_CONTIGUOUS_S = 0.03  # a clip this close to the last one continues its sound
_SHUT_AFTER_S = 0.1  # shut the beak if no clip continues the sound by then
_HOLD_REST_S = 0.2  # rest after running max_hold_s
_SLACK_S = 0.002  # moves due this close together are made together
# Songs are mastered loud and even: as speech, one holds the beak wide open throughout.
_TUNE_HZ = (300.0, 3000.0)  # singing and melody; bass and drums sit below
_TUNE_AROUND_S = 2.0  # the stretch of song each frame is set against
_TUNE_SHUT, _TUNE_WIDE = 0.4, 0.85  # how far up the tune's levels over that stretch
_TUNE_LEAST_DB = 4.0  # from shut to wide, so a held note does not flutter the beak
_TUNE_HUSH_DBFS = SPEECH_DBFS - 30.0  # quieter is silence


@dataclass(frozen=True, slots=True)
class MotionSettings:
    lead_s: float = ranged(0.05, 0, 0.3)
    """Seconds to start each move ahead of its sound, for motor spin-up."""
    beak_min_power: float = ranged(0.35, 0, 1)
    """Least power (0-1) that opens the beak against its spring."""
    beak_max_power: float = ranged(0.8, 0, 1)
    """Power (0-1) for a wide-open beak; enough to open fully without slamming."""
    body_power: float = ranged(0.6, 0, 1)
    body_two_way: bool = True
    """False if the body motor may only run forward (e.g. against a return spring)."""
    bob_every_s: float = ranged(2.5, 0, 30)
    """Minimum seconds between phrase-start bobs; 0 disables bobbing (honks still flap)."""
    max_hold_s: float = 2.0
    """Seconds a motor may run before a forced rest, so a stall cannot overheat."""


@dataclass(frozen=True, slots=True)
class Step:
    """``seconds`` at ``power``: for the body a signed fraction of ``body_power``
    (negative runs backward), for the beak an opening from 0 to 1."""

    seconds: float
    power: float


Gesture = tuple[Step, ...]

PONDER: Gesture = (Step(0.25, 0.5), Step(0.25, -0.5))
"""Tilt and back while thinking."""
BOB: Gesture = (Step(0.16, 0.7),)


def flap(seconds: float) -> Gesture:
    """A flap lasting ``seconds``: out, back, then still."""
    return (Step(0.55 * seconds, 1.0), Step(0.35 * seconds, -1.0))


@dataclass(frozen=True, slots=True)
class Routine:
    """Body and beak gestures for a deliberate move, starting together."""

    body: Gesture = ()
    beak: Gesture = ()

    @property
    def seconds(self) -> float:
        return max(_seconds(self.body), _seconds(self.beak))


def _seconds(gesture: Sequence[Step]) -> float:
    return sum(step.seconds for step in gesture)


# About 165 bpm: bob, bob, flap, twice, with a beak clack on every beat.
_BOB_BEAT = (Step(0.16, 0.7), Step(0.14, -0.7), Step(0.06, 0.0))
_FLAP_BEATS = (Step(0.28, 1.0), Step(0.26, -1.0), Step(0.18, 0.0))
_CLACK_BEAT = (Step(0.12, 1.0), Step(0.24, 0.0))

ROUTINES: Mapping[Move, Routine] = {
    Move.BOB: Routine(body=(Step(0.16, 0.7), Step(0.14, -0.7)) * 3),
    Move.NOD: Routine(body=(Step(0.24, 0.5), Step(0.24, -0.5)) * 2),
    Move.FLAP: Routine(body=(Step(0.2, 1.0), Step(0.13, -1.0), Step(0.05, 0.0)) * 3),
    Move.WIGGLE: Routine(body=(Step(0.1, 0.8), Step(0.1, -0.8)) * 5),
    Move.DANCE: Routine(body=(*_BOB_BEAT, *_BOB_BEAT, *_FLAP_BEATS) * 2, beak=_CLACK_BEAT * 8),
    Move.SNAP: Routine(beak=(Step(0.12, 1.0), Step(0.14, 0.0)) * 3),
    Move.OPEN: Routine(beak=(Step(1.0, 1.0),)),
}
"""Routines distinct on one body motor (bob quick, nod slow, flap big, wiggle fast).

Still steps (power 0) keep every routine under ``max_hold_s``. After changing the
mechanism, retune with ``lucy say "*bob* *flap* *dance*"``.
"""


# -- Measuring the sound ----------------------------------------------------------------------


def loudness(audio: Pcm) -> Levels:
    """Unsmoothed beak opening (0 to 1) per :data:`FRAME_S` frame of her voice; chimes and
    songs are silence here (:func:`singing`).

    A short last frame is measured over its own samples, so no dip at stream seams.
    """
    samples = audio.samples().astype(np.float64) / 32768.0
    if samples.size == 0:
        return np.zeros(0)
    size = max(1, round(FRAME_S * audio.sample_rate))
    count = -(-samples.size // size)
    squares = np.zeros(count * size)
    squares[: samples.size] = samples * samples
    lengths = np.full(count, size)
    lengths[-1] = samples.size - (count - 1) * size
    rms = np.sqrt(squares.reshape(count, size).sum(axis=1) / lengths)
    dbfs = 20.0 * np.log10(np.maximum(rms, 1e-9))
    levels: Levels = np.clip((dbfs - _QUIET_DBFS) / (_LOUD_DBFS - _QUIET_DBFS), 0.0, 1.0)
    for cue in audio.cues:
        if cue.kind in (CueKind.CHIME, CueKind.MUSIC):
            levels[round(cue.start_s / FRAME_S) : math.ceil(cue.end_s / FRAME_S - 1e-9)] = 0.0
    return levels


def singing(audio: Pcm) -> Levels:
    """Unsmoothed beak opening per frame through the songs in ``audio``; 0 outside them.

    Follows the tune, set against its own level around then: open on notes, shut between.
    """
    size = max(1, round(FRAME_S * audio.sample_rate))
    levels = np.zeros(-(-audio.frames // size))
    for cue in audio.cues:
        if cue.kind is CueKind.MUSIC:
            first, last = round(cue.start_s / FRAME_S), math.ceil(cue.end_s / FRAME_S - 1e-9)
            sung = _tune(audio.samples()[first * size : last * size], size, audio.sample_rate)
            levels[first : first + sung.size] = sung
    return levels


def _tune(samples: npt.NDArray[np.int16], size: int, sample_rate: int) -> Levels:
    """Beak opening for each whole ``size``-sample frame of a song."""
    count = samples.size // size
    if count == 0:
        return np.zeros(0)
    frames = samples[: count * size].reshape(count, size) / 32768.0  # floats first: faster
    hz = np.fft.rfftfreq(size, 1.0 / sample_rate)
    band = (hz >= _TUNE_HZ[0]) & (hz <= _TUNE_HZ[1])
    power = (np.abs(np.fft.rfft(frames, axis=1)[:, band]) ** 2).sum(axis=1) * 2.0 / size**2
    dbfs = np.maximum(10.0 * np.log10(np.maximum(power, 1e-18)), _TUNE_HUSH_DBFS)
    half = round(_TUNE_AROUND_S / FRAME_S / 2)
    around = np.lib.stride_tricks.sliding_window_view(np.pad(dbfs, half, "reflect"), 2 * half + 1)
    ranked = np.sort(around, axis=1)
    shut, wide = (ranked[:, round(rank * 2 * half)] for rank in (_TUNE_SHUT, _TUNE_WIDE))
    levels: Levels = np.clip((dbfs - shut) / np.maximum(wide - shut, _TUNE_LEAST_DB), 0.0, 1.0)
    return levels


def beak_openings(levels: Levels, start: float = 0.0) -> Levels:
    """Open at once, shut over a few frames, from opening ``start``; rounded to tenths."""
    openings = np.empty_like(levels)
    opening = start
    for index, level in enumerate(levels):
        opening = level if level >= opening else max(level, opening - _CLOSING_PER_FRAME)
        openings[index] = opening
    rounded: Levels = np.round(openings * _POSITIONS) / _POSITIONS
    return rounded


def beak_through(openings: Levels, start_s: float, gesture: Gesture) -> None:
    """Overwrite ``openings`` with a routine's beak ``gesture`` from ``start_s``, cut at the end."""
    at = start_s
    for step in gesture:
        first, last = round(at / FRAME_S), round((at + step.seconds) / FRAME_S)
        openings[first:last] = round(min(max(step.power, 0.0), 1.0) * _POSITIONS) / _POSITIONS
        at += step.seconds


def phrase_starts(levels: Levels, quiet_before_s: float) -> tuple[list[float], float]:
    """Phrase start times in the clip, and the quiet seconds at its end.

    ``quiet_before_s`` is how long it had been quiet before the clip.
    """
    starts: list[float] = []
    quiet = quiet_before_s
    for index, level in enumerate(levels):
        if level < _PHRASE_LEVEL:
            quiet += FRAME_S
            continue
        if quiet >= _PAUSE_S:
            starts.append(index * FRAME_S)
        quiet = 0.0
    return starts, quiet


# -- Moving -----------------------------------------------------------------------------------


class Puppeteer:
    """Drives the motors; both an :class:`~lucy.core.ports.Indicator` and a
    :class:`~lucy.core.ports.PlaybackListener`."""

    def __init__(self, motors: Motors, settings: MotionSettings) -> None:
        self._motors = motors
        self._settings = settings
        # heap of (when, tie-breaker, motor, power)
        self._moves: list[tuple[float, int, Motor, float]] = []
        self._order = itertools.count()
        self._timer: asyncio.TimerHandle | None = None
        self._shut: asyncio.TimerHandle | None = None
        self._power = dict.fromkeys(Motor, 0.0)
        self._held: dict[Motor, asyncio.TimerHandle] = {}
        self._resting_until = dict.fromkeys(Motor, -math.inf)
        self._awake = False
        self._listening = False
        self._forget_sound()

    def _forget_sound(self) -> None:
        """Reset to: nothing played, long quiet."""
        self._sound_end = -math.inf  # when the last reported clip ends
        self._beak_end = 0.0  # beak opening then
        self._quiet_end = math.inf  # quiet seconds by then
        self._body_free_at = -math.inf
        self._last_bob = -math.inf
        self._bob_way = 1.0

    # -- Indicator ---------------------------------------------------------------------------

    def show(self, status: Status) -> None:
        if status is Status.LISTENING:
            self._listening = True
            self._halt()
            return
        self._listening = False
        if status is Status.THINKING:
            self._perform(PONDER, _now(), take_over=False)
            self._schedule()

    # -- PlaybackListener --------------------------------------------------------------------

    def playing(self, audio: Pcm, at: float) -> None:
        if self._listening or audio.frames == 0:
            return  # keep still while the mic is open
        settings = self._settings
        gap = at - self._sound_end
        contiguous = gap < _CONTIGUOUS_S
        levels = loudness(audio)
        sounds = np.maximum(levels, singing(audio))  # her voice, or a song's tune
        openings = beak_openings(sounds, self._beak_end if contiguous else 0.0)
        starts, quiet_end = phrase_starts(levels, self._quiet_end + max(0.0, gap))
        begin = at - settings.lead_s
        moves = [
            (cue.start_s, ROUTINES[cue.move])
            for cue in audio.cues
            if cue.kind is CueKind.MOVE and cue.move is not None
        ]
        songs = [cue for cue in audio.cues if cue.kind is CueKind.MUSIC]
        for start_s, routine in moves:
            if not any(song.start_s <= start_s < song.end_s for song in songs):  # there it sings
                beak_through(openings, start_s, routine.beak)

        last = self._beak_end if contiguous else math.nan  # nan: always set the first frame
        for index, opening in enumerate(openings):
            if opening != last:
                self._push(begin + index * FRAME_S, Motor.BEAK, self._beak_power(opening))
                last = opening

        # Flaps for honks, plus requested moves.
        shows = [
            (begin + cue.start_s, flap(cue.duration_s))
            for cue in audio.cues
            if cue.kind is CueKind.HONK
        ]
        shows += [(begin + start_s, routine.body) for start_s, routine in moves if routine.body]
        planned: list[tuple[float, Gesture | None]] = [*shows]  # None: a bob, if there is room
        if settings.bob_every_s > 0:
            planned += [(begin + offset, None) for offset in starts]
        # In time order, so each bob is judged against the body's state at that moment.
        for when, gesture in sorted(planned, key=lambda move: move[0]):
            if gesture is not None:
                self._perform(gesture, when, take_over=True)
                continue
            if when - self._last_bob < settings.bob_every_s:
                continue
            bob = (Step(BOB[0].seconds, BOB[0].power * self._bob_way),)
            if any(_overlap(when, bob, start, show) for start, show in shows):
                continue  # a honk or move is coming
            if self._perform(bob, when, take_over=False):
                self._last_bob = when
                if settings.body_two_way:
                    self._bob_way = -self._bob_way

        self._sound_end = at + audio.duration
        self._beak_end = float(openings[-1])
        self._quiet_end = quiet_end
        self._watch_for_silence()
        self._schedule()

    def stopped(self) -> None:
        self._halt()

    def close(self) -> None:
        """Stop and sleep, for shutdown."""
        self._halt()
        self._motors.sleep()

    # -- Planning ----------------------------------------------------------------------------

    def _beak_power(self, opening: float) -> float:
        if opening <= 0:
            return 0.0
        low, high = self._settings.beak_min_power, self._settings.beak_max_power
        return low + opening * (high - low)

    def _perform(self, gesture: Gesture, when: float, *, take_over: bool) -> bool:
        """Plan a body gesture at ``when``; False if busy and not ``take_over``.

        Taking over drops the body's moves planned from ``when`` on.
        """
        if when < self._body_free_at:
            if not take_over:
                return False
            self._moves = [
                move for move in self._moves if move[2] is not Motor.BODY or move[0] < when
            ]
            heapq.heapify(self._moves)
        settings = self._settings
        for step in gesture:
            power = step.power * settings.body_power
            if power < 0 and not settings.body_two_way:
                power = 0.0
            self._push(when, Motor.BODY, power)
            when += step.seconds
        self._push(when, Motor.BODY, 0.0)
        self._body_free_at = when
        return True

    def _push(self, when: float, motor: Motor, power: float) -> None:
        heapq.heappush(self._moves, (when, next(self._order), motor, power))

    def _watch_for_silence(self) -> None:
        """Shut the beak shortly after the sound ends, unless another clip continues it."""
        if self._shut is not None:
            self._shut.cancel()
            self._shut = None
        if self._beak_end > 0:
            when = self._sound_end - self._settings.lead_s + _SHUT_AFTER_S
            self._shut = asyncio.get_running_loop().call_at(when, self._shut_beak)

    def _shut_beak(self) -> None:
        self._shut = None
        self._beak_end = 0.0
        self._push(_now(), Motor.BEAK, 0.0)
        self._schedule()

    # -- Moving ------------------------------------------------------------------------------

    def _schedule(self) -> None:
        """Wake for the next move, or coast both motors if none."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._moves:
            loop = asyncio.get_running_loop()
            self._timer = loop.call_at(self._moves[0][0], self._move_due)
        elif self._awake and not any(self._power.values()):
            self._awake = False
            self._motors.sleep()

    def _move_due(self) -> None:
        self._timer = None
        due = _now() + _SLACK_S
        while self._moves and self._moves[0][0] <= due:
            _, _, motor, power = heapq.heappop(self._moves)
            self._drive(motor, power)
        self._schedule()

    def _drive(self, motor: Motor, power: float) -> None:
        if power and _now() < self._resting_until[motor]:
            power = 0.0
        was = self._power[motor]
        if power == was:
            return
        self._power[motor] = power
        self._motors.drive(motor, power)
        if power:
            self._awake = True
            if not was:
                self._held[motor] = asyncio.get_running_loop().call_later(
                    self._settings.max_hold_s, self._overheld, motor
                )
        elif (held := self._held.pop(motor, None)) is not None:
            held.cancel()

    def _overheld(self, motor: Motor) -> None:
        self._held.pop(motor, None)
        log.debug("%s motor ran for %.1fs; resting it", motor, self._settings.max_hold_s)
        self._resting_until[motor] = _now() + _HOLD_REST_S
        self._drive(motor, 0.0)
        self._schedule()

    def _halt(self) -> None:
        """Drop all planned moves and coast both motors."""
        for handle in (self._timer, self._shut):
            if handle is not None:
                handle.cancel()
        self._timer = self._shut = None
        self._moves.clear()
        for motor in Motor:
            self._drive(motor, 0.0)
        self._forget_sound()
        self._schedule()


def _now() -> float:
    return asyncio.get_running_loop().time()


def _overlap(when: float, gesture: Sequence[Step], start: float, other: Sequence[Step]) -> bool:
    return when < start + _seconds(other) and start < when + _seconds(gesture)


async def exercise(
    driver: Motors,
    motion: MotionSettings,
    *,
    repeats: int = 3,
    report: Callable[[str], None] = print,
) -> None:
    """Run each motor alone to check wiring and direction (``lucy motors``, setup mode)."""

    async def run(motor: Motor, power: float, seconds: float, rest_s: float = 0.5) -> None:
        driver.drive(motor, power)
        await asyncio.sleep(seconds)
        driver.drive(motor, 0.0)
        await asyncio.sleep(rest_s)

    times = {1: "once", 2: "twice"}.get(repeats, f"{repeats} times")
    report(f"beak: opening wide {times} (the spring should shut it in between)")
    for _ in range(repeats):
        await run(Motor.BEAK, motion.beak_max_power, 0.25, 0.4)
    report(f"beak: opening a little {times} (beak_min_power: it should only just move)")
    for _ in range(repeats):
        await run(Motor.BEAK, motion.beak_min_power, 0.25, 0.4)
    report("body: forward")
    await run(Motor.BODY, motion.body_power, 0.3)
    if motion.body_two_way:
        report("body: backward")
        await run(Motor.BODY, -motion.body_power, 0.3)
    driver.sleep()
    report("done. Swap a motor's two wires at the driver if it moved the wrong way.")
