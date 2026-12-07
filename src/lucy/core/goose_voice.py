"""Streaming filter that makes Lucy's speech sound more like a goose.

* Honky: goose resonances (1.35 kHz ring, 2.9 kHz dip, 4 kHz brass), no chest below 250 Hz.
* Raspy: period doubling (:class:`Rasp`) tracking her pitch, strongest at phrase onsets.
* Smaller: resampled up by :func:`pitch_ratio`; voices are asked to speak slower to match.

``strength`` (``tts.goose_voice``, 0..1) scales all three. Resonances and rasp cost almost
no intelligibility; pitch costs nearly all of it, so it stays modest (docs/ARCHITECTURE.md
§5.5). Expects input at :mod:`lucy.core.levelling`'s level; goes inside
:class:`~lucy.core.honk.HonkingVoice` so honks are not filtered. State carries between
parts, so there are no seams.
"""

from collections.abc import AsyncGenerator
from contextlib import aclosing

import numpy as np
import numpy.typing as npt

from lucy.core.audio import Pcm, minimum_phase, soft_limit
from lucy.core.ports import TextToSpeech

Samples = npt.NDArray[np.float64]

_PITCH_UP = 0.2  # at full strength: about three semitones
# At full strength: (Hz after the pitch shift, dB, width in octaves).
_BANDS = (
    (1350.0, 9.0, 0.4),  # windpipe ring
    (2900.0, -3.0, 0.3),  # dip
    (4000.0, 5.0, 0.35),  # brassy edge
)
_LOW_CUT_HZ = 250.0
_TAPS = 255  # 12 ms at 22 kHz; minimum phase puts nearly all of it in the first 3 ms

# Rasp at full strength: how much weaker every other cycle is.
_RASP = 0.35  # steady, swaying at _RASP_SWAY_HZ
_RASP_ONSET = 0.45  # extra at a phrase start
_RASP_SWAY_HZ = 0.8
_ONSET_S = 0.15
# Separates her fundamental from overtones. Stressed syllables can cross it and the rasp
# briefly loses count, which sounds goose-like. A higher corner tracked no better.
_PITCH_TOP_HZ = 330.0
_QUIET = 10 ** (-50 / 20)  # no rasp below this


def pitch_ratio(strength: float) -> float:
    """Pitch and speed-up factor; voices speak this much slower to compensate."""
    return 1.0 + _PITCH_UP * max(0.0, strength)


class GooseVoice:
    """A voice that sounds more like a goose."""

    def __init__(self, tts: TextToSpeech, strength: float) -> None:
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"the goose voice's strength must be between 0 and 1, not {strength}")
        self._tts = tts
        self._strength = strength
        self._taps = design_filter(tts.sample_rate, strength)

    @property
    def sample_rate(self) -> int:
        return self._tts.sample_rate

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        if self._strength == 0:
            async with aclosing(self._tts.stream(text)) as parts:
                async for part in parts:
                    yield part
            return
        goose = Goosifier(self._taps, self._strength, self.sample_rate)
        async with aclosing(self._tts.stream(text)) as parts:
            async for part in parts:
                audio = goose.process(part.samples() / 32768.0)
                if audio.size:
                    yield Pcm.from_float(audio, self.sample_rate)
        tail = goose.finish()
        if tail.size:
            yield Pcm.from_float(tail, self.sample_rate)


def design_filter(rate: int, strength: float) -> Samples:
    """FIR with goose resonances, low cut, and anti-aliasing for the later resampling.

    Designed at pre-resampling frequencies. Normalised to keep speech level (so beak and
    levelling are unaffected). Minimum phase, since linear phase would pre-ring and smear
    consonants.
    """
    n = 4096
    freqs = np.fft.rfftfreq(n, 1 / rate)
    heard = np.maximum(freqs * pitch_ratio(strength), 1.0)  # after the pitch shift
    goose_db = np.zeros(freqs.size)
    for hz, db, octaves in _BANDS:
        goose_db += strength * db * np.exp(-0.5 * (np.log2(heard / hz) / octaves) ** 2)
    high_pass = heard**2 / np.sqrt(heard**4 + _LOW_CUT_HZ**4)
    low_cut = (1 - strength) + strength * high_pass
    anti_alias = 1.0 / np.sqrt(1.0 + (heard / (0.45 * rate)) ** 16)
    magnitude = 10 ** (goose_db / 20) * low_cut * anti_alias
    speech = _speech_power(freqs)
    magnitude *= np.sqrt(np.sum(speech) / np.sum(speech * magnitude**2))
    impulse = np.fft.irfft(np.exp(minimum_phase(np.log(np.maximum(magnitude, 1e-4)))), n)
    taps: Samples = impulse[:_TAPS]
    fade = _TAPS // 4  # fade the tiny tail rather than truncate it
    taps[-fade:] *= np.hanning(2 * fade + 1)[fade + 1 :]
    return taps


def _speech_power(hz: Samples) -> Samples:
    """Average power per Hz of Lucy's speech: flat per octave to 800 Hz, -4 dB/octave above.

    Fitted to Piper and Speechify's bright voices (keeps their level within ~0.5 dB);
    brighter than textbook speech. Dark voices come out a few dB quieter.
    """
    hz = np.maximum(hz, 1.0)
    per_octave = np.where(hz < 800.0, 1.0, (800.0 / hz) ** (4.0 / 3.01))
    power: Samples = per_octave / hz * (hz > 100.0)
    return power


class Goosifier:
    """The goose signal chain for one utterance, fed part by part."""

    def __init__(self, taps: Samples, strength: float, rate: int) -> None:
        self._filter = _Fir(taps)
        self._ratio = pitch_ratio(strength)
        self._pending = np.zeros(0)  # filtered samples not yet resampled
        self._position = 0.0  # next read position within ``_pending``
        self._rasp = Rasp(rate, strength)
        self._tail = taps.size // 2

    def process(self, samples: npt.NDArray[np.floating]) -> Samples:
        """Next part, goosified (slightly shorter than the input)."""
        return soft_limit(self._rasp.process(self._resample(self._filter(samples))), knee=0.85)

    def finish(self) -> Samples:
        """Flush the filter's ringing."""
        return self.process(np.zeros(self._tail))

    def _resample(self, filtered: Samples) -> Samples:
        """Linear-interpolation resampling, ``ratio`` times faster."""
        buffer = np.concatenate((self._pending, filtered))
        last = buffer.size - 1
        if last < 0 or self._position > last:
            self._pending = buffer
            return np.zeros(0)
        count = int((last - self._position) // self._ratio) + 1
        positions = self._position + self._ratio * np.arange(count)
        out: Samples = np.interp(positions, np.arange(buffer.size), buffer)
        following = self._position + self._ratio * count
        keep = int(following)
        self._pending = buffer[keep:]
        self._position = following - keep
        return out


class Rasp:
    """Period doubling: every other cycle of the voice made weaker.

    Cycles are counted like a guitar octave pedal: low-pass to the fundamental, count
    upward zero crossings with hysteresis, flip gain each cycle. Depth peaks just after a
    silence and sways slowly otherwise; silence gets none.
    """

    def __init__(self, rate: int, strength: float) -> None:
        self._rate = rate
        self._steady = _RASP * strength
        self._onset = _RASP_ONSET * strength
        self._fundamental = _Fir(_low_pass(rate, _PITCH_TOP_HZ, round(0.006 * rate) | 1))
        self._swing = _Mean(max(1, round(0.008 * rate)))  # fundamental's amplitude
        self._soften = _Fir(_window(round(0.0025 * rate) | 1))  # de-clicks each flip
        self._now = _Mean(max(1, round(0.015 * rate)))  # short-term power
        self._lately = _Mean(max(1, round(2 * _ONSET_S * rate)))  # longer-term power
        self._high = False  # trigger state: fundamental last seen above zero
        self._weak = 0  # 1 during turned-down cycles
        self._produced = 0  # samples so far, for the sway's phase

    def process(self, voice: Samples) -> Samples:
        if not voice.size:
            return voice
        return voice * (1.0 + self._depth(voice) * self._soften(self._cycles(voice)))

    def _cycles(self, voice: Samples) -> Samples:
        """+1 and -1 on alternate cycles of the voice."""
        low = self._fundamental(voice)
        margin = 0.5 * self._swing(np.abs(low)) + 1e-5
        # Trigger state per sample: whichever of above/below was seen last.
        seen = np.where(low > margin, 1, np.where(low < -margin, -1, 0))
        latest = np.maximum.accumulate(np.where(seen != 0, np.arange(seen.size), -1))
        high = np.where(latest >= 0, seen[latest] > 0, self._high)
        rose = high & ~np.concatenate(([self._high], high[:-1]))
        weak = (self._weak + np.cumsum(rose)) % 2
        self._high = bool(high[-1])
        self._weak = int(weak[-1])
        cycles: Samples = 1.0 - 2.0 * weak.astype(np.float64)
        return cycles

    def _depth(self, voice: Samples) -> Samples:
        power = voice * voice
        now = np.maximum(self._now(power), 0.0)
        lately = np.maximum(self._lately(power), 0.0)
        # 1 after a silence, falling to 0 over _ONSET_S.
        starting = np.clip(1.0 - 2.0 * lately / (now + 1e-12), 0.0, 1.0)
        seconds = (self._produced + np.arange(voice.size)) / self._rate
        self._produced += voice.size
        sway = 0.6 + 0.4 * np.sin(2 * np.pi * _RASP_SWAY_HZ * seconds)
        audible = now / (now + _QUIET**2)
        depth: Samples = (self._steady * sway + self._onset * starting) * audible
        return depth


class _Fir:
    """Streaming FIR filter."""

    def __init__(self, taps: Samples) -> None:
        self._taps = taps
        self._history = np.zeros(taps.size - 1)

    def __call__(self, block: npt.NDArray[np.floating]) -> Samples:
        stream = np.concatenate((self._history, block))
        self._history = stream[stream.size - self._history.size :]
        out: Samples = np.convolve(stream, self._taps, mode="valid")
        return out


class _Mean:
    """Streaming moving average over ``width`` samples."""

    def __init__(self, width: int) -> None:
        self._width = width
        self._history = np.zeros(width)

    def __call__(self, block: Samples) -> Samples:
        stream = np.concatenate((self._history, block))
        self._history = stream[block.size :]
        total = np.cumsum(stream)
        mean: Samples = (total[self._width :] - total[: -self._width]) / self._width
        return mean


def _window(taps: int) -> Samples:
    """Hann window summing to 1."""
    window: Samples = np.hanning(taps + 2)[1:-1]
    window /= window.sum()
    return window


def _low_pass(rate: int, cutoff_hz: float, taps: int) -> Samples:
    """Windowed-sinc low-pass; ``taps`` must be odd."""
    n = np.arange(taps) - taps // 2
    kernel: Samples = np.sinc(2 * cutoff_hz / rate * n) * np.hamming(taps)
    kernel /= kernel.sum()
    return kernel
