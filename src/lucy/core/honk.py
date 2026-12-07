"""Synthesised goose calls in place of an interjected "honk" ("Honk!", not "geese honk").

Modelled on two Canada goose recordings from Wikimedia Commons ("Branta canadensis.ogg",
"Low flyover by five Canadian Geese.flac"); ``tests/test_honk.py`` measures these back:

* Growl: ~150 ms of pulses at 130-200 Hz, 15-25 dB down, windpipe ringing at ~1.3 kHz.
* Break: the last 35 ms sweep to half the honk's pitch, then jump an octave (odd
  partials drop out).
* Honk: 600-850 Hz, 2nd partial loudest, dip near 3 kHz, brassy peak near 4 kHz; starts
  flat, holds ~40 ms, falls a fifth over ~60 ms while dulling; brief rasp.

Punctuation picks the mood ("!" bright, "?" rising, "." or "," lower and longer), with a
few random variants each. Calls are cued as honks so the body flaps with them.
"""

import math
import random
import re
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from lucy.core.audio import CueKind, Pcm, minimum_phase, soft_limit
from lucy.core.moves import words_of
from lucy.core.ports import TextToSpeech

Samples = npt.NDArray[np.float64]

_HONK = r"h+o+n+k+"
_RUN = re.compile(rf"\b{_HONK}(?:[\s,\u2013\u2014-]+{_HONK})*\b(?P<punct>[!?.\u2026,;:]*)", re.I)
_OPENERS = frozenset(".,!?;:\u2026\"'(\u201c\u2018\u2013\u2014-")  # may precede a honk
_MAX_HONKS = 3
_VARIANTS = (0.95, 1.0, 1.05)  # pitch multipliers for each mood's variants
_TARGET_RMS = 10 ** (-18.5 / 20)  # sounds about as loud as the loud parts of her speech


class Mood(StrEnum):
    EXCITED = "!"
    CURIOUS = "?"
    CALM = "."


@dataclass(frozen=True, slots=True)
class Call:
    """One or more honks said as an interjection."""

    count: int
    mood: Mood


def split_honks(text: str) -> list[str | Call]:
    """Split ``text`` into words to speak and honks to call, in order."""
    segments: list[str | Call] = []
    position = 0
    for match in _RUN.finditer(text):
        before = text[: match.start()].rstrip()
        after = text[match.end() :].strip()
        if before and before[-1] not in _OPENERS:
            continue  # "geese honk ...": an ordinary word
        if not match["punct"] and after:
            continue  # "honk if you love geese"
        _add_words(segments, text[position : match.start()])
        punct = match["punct"]
        mood = Mood.CURIOUS if "?" in punct else Mood.EXCITED if "!" in punct else Mood.CALM
        segments.append(Call(len(re.findall(_HONK, match[0], re.I)), mood))
        position = match.end()
    _add_words(segments, text[position:])
    return segments


def starts_with_honk(text: str) -> bool:
    """True if ``text`` opens with an interjected honk."""
    segments = split_honks(text)
    return bool(segments) and isinstance(segments[0], Call)


# Words in a reply's first sentence that rule out a cheerful opening honk.
_SOMBER = re.compile(
    r"\b(?:sorry|sad|sadly|died|dies|dead|death|hurt|hurts|pain|scared|afraid|sick|lonely|"
    r"cry|crying|upset|worried|bully|bullied|grown-?ups?|trust|safe|unsafe|danger|dangerous|"
    r"nurse|counselor|private|war|wars)\b",
    re.IGNORECASE,
)


class OpeningHonk:
    """Randomly puts "Honk!" before a reply's first words, unless they honk or sound somber."""

    def __init__(self, chance: float, rng: random.Random | None = None) -> None:
        self._chance = chance
        self._rng = rng or random.Random()

    def add(self, script: str) -> str:
        said = words_of(script)  # a leading move is not her first words
        if self._chance <= 0 or not said or starts_with_honk(said) or _SOMBER.search(said):
            return script
        if self._rng.random() >= self._chance:
            return script
        return ("Honk honk! " if self._rng.random() < 0.25 else "Honk! ") + script


def _add_words(segments: list[str | Call], words: str) -> None:
    words = words.strip()
    if any(ch.isalnum() for ch in words):
        segments.append(words)


@dataclass(frozen=True, slots=True)
class Shape:
    """One call's shape; defaults are a measured Canada goose honk."""

    pitch_hz: float = 740.0
    """Geese range from about 580 to 850 Hz."""
    end: float = 0.82
    """End pitch over ``pitch_hz``; below 1 falls (a goose's), above 1 rises."""
    growl_s: float = 0.15
    honk_s: float = 0.11
    rasp: float = 0.2
    """Momentary period doubling (0: a clean honk)."""


_PLAIN_CALL = Shape()
_MOOD_SHAPES = {
    Mood.EXCITED: Shape(pitch_hz=760.0, rasp=0.25),
    Mood.CURIOUS: Shape(pitch_hz=710.0, end=1.22, growl_s=0.12, honk_s=0.15, rasp=0.15),
    Mood.CALM: Shape(pitch_hz=680.0, end=0.8, growl_s=0.13, honk_s=0.18, rasp=0.15),
}

# Measurements. Spectra are (Hz, dB below the strongest partial).
_GROWL_PITCH = (1 / 5.3, 1 / 4.5)  # growl pulse rate over honk pitch: start, end
_SWEEP_S = 0.035  # growl's sweep up to half the honk's pitch
_BREAK_S = 0.008  # the octave break
_GROWL_SPECTRUM = (
    (0, -40),
    (250, -20),
    (400, -8),
    (1050, -7),
    (1200, -5),
    (1330, 0),  # windpipe ring
    (1480, -7),
    (1650, -17),
    (1900, -19),
    (2050, -13),
    (2300, -17),
    (2800, -20),
    (3200, -28),
    (3800, -19),
    (4400, -21),
    (5000, -30),
    (9000, -55),
)
_HONK_SPECTRUM = (
    (0, -40),
    (300, -25),
    (600, -5),
    (750, -3),
    (1100, -1),
    (1450, 0),  # 2nd partial is loudest
    (1700, 0),
    (2150, -5),
    (2500, -15),
    (2900, -18),
    (3300, -16),
    (3600, -6),  # brassy edge
    (4300, -7),
    (5000, -12),
    (5800, -15),
    (6800, -24),
    (9000, -45),
)
# Extra loss per octave above 600 Hz as the beak closes.
_CLOSING_SPECTRUM = ((0, 0), (600, 0), (1200, -8), (2400, -16), (4800, -24), (9000, -31))
_TOP_HZ = 8000.0  # negligible energy above


class _Resonance:
    """A spectrum's gain (dB) and minimum phase per frequency, so pulses ring afterwards."""

    def __init__(self, spectrum: tuple[tuple[float, float], ...], points: int = 2048) -> None:
        self._hz = np.linspace(0.0, spectrum[-1][0], points + 1)
        self._db = np.interp(self._hz, *np.array(spectrum, dtype=np.float64).T)
        self._phase = np.unwrap(minimum_phase(self._db * (np.log(10) / 20)).imag)

    def db(self, hz: Samples) -> Samples:
        db: Samples = np.interp(hz, self._hz, self._db)
        return db

    def phase(self, hz: Samples) -> Samples:
        phase: Samples = np.interp(hz, self._hz, self._phase)
        return phase


_GROWL = _Resonance(_GROWL_SPECTRUM)
_OPEN = _Resonance(_HONK_SPECTRUM)
_CLOSING = _Resonance(_CLOSING_SPECTRUM)


def goose_call(sample_rate: int, shape: Shape = _PLAIN_CALL, *, seed: int = 0) -> Samples:
    """One call (growl, break, honk) as float samples peaking at 1.0."""
    if sample_rate < 8_000:
        raise ValueError(f"a goose call needs at least 8 kHz audio, not {sample_rate} Hz")
    if shape.growl_s < 2 * _SWEEP_S or shape.honk_s < 2 * _BREAK_S:
        raise ValueError(f"a goose call needs a longer growl and honk than {shape}")
    rng = np.random.default_rng(seed)
    t = np.arange(round((shape.growl_s + shape.honk_s) * sample_rate)) / sample_rate
    growling = np.clip(t / (shape.growl_s - _SWEEP_S), 0.0, 1.0)  # progress through growl
    sweep = np.clip((t - shape.growl_s) / _SWEEP_S + 1, 0.0, 1.0)  # 0 growl, 1 from the break
    into = np.clip((t - shape.growl_s) / shape.honk_s, 0.0, 1.0)  # progress through honk
    broken = _smoothstep((t - shape.growl_s) / _BREAK_S)  # 0 before the break, then 1

    # Pulse rate sweeps to half the honk's pitch; dropping odd partials gives the octave.
    growl_hz = shape.pitch_hz * (_GROWL_PITCH[0] + (_GROWL_PITCH[1] - _GROWL_PITCH[0]) * growling)
    arch = 1 - 0.05 * (1 - _smoothstep(into / 0.15))  # starts a little flat
    glide = 1 + (shape.end - 1) * _smoothstep((into - 0.4) / 0.5)
    half_hz = 0.5 * shape.pitch_hz * arch * glide
    pulse_hz = growl_hz * (half_hz / growl_hz) ** sweep
    pulse_hz *= 1 + 0.012 * _wobble(t, rng, every_s=0.008)  # jitter
    phase = 2 * np.pi * np.cumsum(pulse_hz) / sample_rate
    # Period doubling: full before the break, then only in rasp moments and the decay.
    doubled = 0.03 + shape.rasp * _stretches(t, rng, every_s=0.02, share=0.35)
    doubled += 0.3 * _smoothstep((into - 0.75) / 0.25)
    voice = _pulses(
        sample_rate,
        pulse_hz,
        phase,
        opened=_smoothstep(sweep),
        closing=_smoothstep((into - 0.6) / 0.4),
        odd=1 - broken * (1 - np.clip(doubled, 0.0, 1.0)),
    )

    # dB below peak: growl swells -24 to -15, sweep rises to the break, honk decays.
    level_db = -24.0 + 9.0 * growling + 13.0 * sweep**1.5 + 2.0 * broken
    level_db -= 30.0 * np.clip((into - 0.1) / 0.9, 0.0, 1.0) ** 1.5
    shimmer = 1 + (0.12 - 0.09 * broken) * _wobble(t, rng, every_s=0.007)
    breath = 0.06 * _shaped_noise(rng, t.size, sample_rate)
    edges = _smoothstep(t / 0.01) * _smoothstep((t[-1] - t) / 0.012)
    out = (voice * shimmer + breath) * 10 ** (level_db / 20) * edges
    call: Samples = out / np.max(np.abs(out))
    return call


def _pulses(
    rate: int,
    pulse_hz: Samples,
    phase: Samples,
    *,
    opened: Samples,
    closing: Samples,
    odd: Samples,
) -> Samples:
    """Additive pulse train through the resonances, at RMS 1.

    ``opened`` blends growl (0) to honk (1) spectrum, ``closing`` dulls it, ``odd`` scales
    odd partials (0 = octave up). Gains and phases are computed every 32 samples and
    interpolated, since the spectrum changes slowly.
    """
    index = np.arange(pulse_hz.size)
    coarse = index[::32]
    top = min(0.45 * rate, _TOP_HZ)
    orders = np.arange(1, int(top / float(np.min(pulse_hz))) + 1)
    hz = orders[:, None] * pulse_hz[coarse]
    # dB and phases both add, so resonances mix linearly here.
    mix = ((_GROWL, 1 - opened[coarse]), (_OPEN, opened[coarse]), (_CLOSING, closing[coarse]))
    db, lag = np.zeros(hz.shape), np.zeros(hz.shape)
    for resonance, share in mix:
        db += share * resonance.db(hz)
        lag += share * resonance.phase(hz)
    gain = 10 ** (db / 20) * (hz < top)
    gain[0::2] *= odd[coarse]  # orders 1, 3, 5, ...
    gain /= np.sqrt(0.5 * np.sum(gain**2, axis=0))
    voice = np.zeros(pulse_hz.size)
    for order, loudness, late in zip(orders, gain, lag, strict=True):
        if loudness.any():  # the highest partials exist only in the growl
            voice += np.interp(index, coarse, loudness) * np.cos(
                order * phase + np.interp(index, coarse, late)
            )
    return voice


def _shaped_noise(rng: np.random.Generator, frames: int, rate: int) -> Samples:
    """Breath noise with the growl's spectrum, at RMS 1."""
    spectrum = np.fft.rfft(rng.standard_normal(frames))
    spectrum *= 10 ** (_GROWL.db(np.fft.rfftfreq(frames, 1 / rate)) / 20)
    noise: Samples = np.fft.irfft(spectrum, frames)
    noise /= np.sqrt(np.mean(noise**2)) + 1e-12
    return noise


def _wobble(t: Samples, rng: np.random.Generator, *, every_s: float) -> Samples:
    """Random wander in [-1, 1], a new value every ``every_s``."""
    points = np.arange(0.0, float(t[-1]) + every_s, every_s)
    wobble: Samples = np.interp(t, points, rng.uniform(-1.0, 1.0, points.size))
    return wobble


def _stretches(t: Samples, rng: np.random.Generator, *, every_s: float, share: float) -> Samples:
    """1 in random stretches, about ``share`` of the time."""
    points = np.arange(0.0, float(t[-1]) + every_s, every_s)
    on: Samples = np.interp(t, points, (rng.uniform(0.0, 1.0, points.size) < share) * 1.0)
    return on


def _smoothstep(x: Samples) -> Samples:
    x = np.clip(x, 0.0, 1.0)
    smooth: Samples = x * x * (3 - 2 * x)
    return smooth


class GooseCalls:
    """Pre-rendered honks for every mood, at Lucy's voice level."""

    def __init__(
        self, sample_rate: int, *, volume: float = 1.0, rng: random.Random | None = None
    ) -> None:
        self.sample_rate = sample_rate
        self._rng = rng or random.Random()
        self._calls = {
            mood: [
                self._call(replace(shape, pitch_hz=shape.pitch_hz * pitch), seed, volume)
                for seed, pitch in enumerate(_VARIANTS)
            ]
            for mood, shape in _MOOD_SHAPES.items()
        }
        self._lead = Pcm.silence(0.04, sample_rate)
        self._gap = Pcm.silence(0.07, sample_rate)

    def render(self, call: Call) -> Pcm:
        count = max(1, min(call.count, _MAX_HONKS))
        # Earlier honks in "honk honk!" are bright; the last one carries the mood.
        moods = [Mood.EXCITED] * (count - 1) + [call.mood]
        audio = self._lead
        for mood in moods:
            audio += self._rng.choice(self._calls[mood]) + self._gap
        return audio

    def _call(self, shape: Shape, seed: int, volume: float) -> Pcm:
        samples = goose_call(self.sample_rate, shape, seed=seed)
        rms = math.sqrt(float(np.mean(samples * samples)))
        scaled = samples * (_TARGET_RMS * volume / rms)
        call = Pcm.from_float(0.95 * soft_limit(scaled / 0.95), self.sample_rate)
        return call.cued(CueKind.HONK)


class HonkingVoice:
    """A voice that calls each interjected "honk" instead of saying it."""

    def __init__(self, tts: TextToSpeech, calls: GooseCalls) -> None:
        if calls.sample_rate != tts.sample_rate:
            raise ValueError(
                f"honks at {calls.sample_rate} Hz cannot join a {tts.sample_rate} Hz voice"
            )
        self._tts = tts
        self._calls = calls

    @property
    def sample_rate(self) -> int:
        return self._tts.sample_rate

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        for segment in split_honks(text):
            if isinstance(segment, Call):
                yield self._calls.render(segment)
                continue
            async with aclosing(self._tts.stream(segment)) as parts:
                async for part in parts:
                    yield part
