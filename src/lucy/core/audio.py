"""The :class:`Pcm` audio type (mono int16 LE) and Lucy's small DSP helpers.

:class:`Cue` regions label parts of a clip (honk, chime, move, music) and survive joins, so
the motors (:mod:`lucy.core.motion`) can follow them inside pre-rendered lines.
"""

import io
import math
import wave
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Self

import numpy as np
import numpy.typing as npt

from lucy.core.types import Move

SAMPLE_WIDTH = 2  # bytes per int16 sample
_INT16_FULL_SCALE = 32768.0
SILENCE_DBFS = -120.0


class CueKind(StrEnum):
    HONK = "honk"
    """A goose call, which Lucy flaps through."""
    CHIME = "chime"
    """An earcon, not her voice: the beak stays shut."""
    MOVE = "move"
    """A pause for a deliberate move (:mod:`lucy.core.moves`)."""
    MUSIC = "music"
    """A song, not her voice: the beak follows its tune, not its loudness."""


@dataclass(frozen=True, slots=True)
class Cue:
    """A labelled stretch of a clip, in seconds from its start."""

    kind: CueKind
    start_s: float
    duration_s: float
    move: Move | None = None
    """For a :attr:`CueKind.MOVE` cue."""

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


@dataclass(frozen=True, slots=True)
class Pcm:
    """Mono signed 16-bit little-endian PCM audio."""

    data: bytes
    sample_rate: int
    cues: tuple[Cue, ...] = ()

    @classmethod
    def silence(cls, seconds: float, sample_rate: int) -> Self:
        frames = max(0, round(seconds * sample_rate))
        return cls(bytes(frames * SAMPLE_WIDTH), sample_rate)

    @classmethod
    def from_float(cls, samples: npt.NDArray[np.floating], sample_rate: int) -> Self:
        """From float samples in [-1.0, 1.0]; values outside are clipped."""
        clipped = np.clip(samples, -1.0, 1.0) * (_INT16_FULL_SCALE - 1)
        return cls(clipped.astype("<i2").tobytes(), sample_rate)

    @property
    def frames(self) -> int:
        return len(self.data) // SAMPLE_WIDTH

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate

    def samples(self) -> npt.NDArray[np.int16]:
        return np.frombuffer(self.data, dtype="<i2")

    def cued(self, kind: CueKind) -> "Pcm":
        """This clip, cued whole as ``kind``."""
        return replace(self, cues=(*self.cues, Cue(kind, 0.0, self.duration)))

    def __add__(self, other: "Pcm") -> "Pcm":
        return join((self, other), self.sample_rate)

    def to_wav(self) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(SAMPLE_WIDTH)
            wav.setframerate(self.sample_rate)
            wav.writeframes(self.data)
        return buffer.getvalue()


def join(parts: Iterable[Pcm], sample_rate: int) -> Pcm:
    """Concatenate ``parts``, shifting their cues."""
    data: list[bytes] = []
    cues: list[Cue] = []
    offset = 0.0
    for part in parts:
        if part.sample_rate != sample_rate:
            raise ValueError(f"cannot join {part.sample_rate} Hz audio to {sample_rate} Hz audio")
        data.append(part.data)
        cues += (replace(cue, start_s=cue.start_s + offset) for cue in part.cues)
        offset += part.duration
    return Pcm(b"".join(data), sample_rate, tuple(cues))


def amplify(pcm: Pcm, gain: float) -> Pcm:
    """Scale by ``gain``, keeping cues. Above 1.0, peaks are soft-limited, not clipped."""
    if gain == 1.0:
        return pcm
    if gain < 1.0:
        samples = pcm.samples().astype(np.float32) * gain
        clipped = np.clip(samples, -_INT16_FULL_SCALE, _INT16_FULL_SCALE - 1)
        return Pcm(clipped.astype("<i2").tobytes(), pcm.sample_rate, pcm.cues)
    limited = soft_limit(pcm.samples().astype(np.float64) * (gain / _INT16_FULL_SCALE), knee=0.85)
    return replace(Pcm.from_float(limited, pcm.sample_rate), cues=pcm.cues)


def fade(pcm: Pcm, in_s: float, out_s: float) -> Pcm:
    """Ramp the start up over ``in_s`` and the end down over ``out_s``, keeping cues."""
    samples = pcm.samples().astype(np.float32)
    rising = min(samples.size, round(in_s * pcm.sample_rate))
    falling = min(samples.size, round(out_s * pcm.sample_rate))
    if rising:
        samples[:rising] *= np.linspace(0.0, 1.0, rising, dtype=np.float32)
    if falling:
        samples[-falling:] *= np.linspace(1.0, 0.0, falling, dtype=np.float32)
    return Pcm(np.round(samples).astype("<i2").tobytes(), pcm.sample_rate, pcm.cues)


def soft_limit(samples: npt.NDArray[np.floating], knee: float = 0.5) -> npt.NDArray[np.float64]:
    """Round off peaks above ``knee`` with a tanh curve, never past 1.0.

    tanh starts at slope 1, so there is no kink at the knee.
    """
    out = np.asarray(samples, dtype=np.float64).copy()
    magnitude = np.abs(out)
    over = magnitude > knee
    room = 1.0 - knee
    out[over] = np.sign(out[over]) * (knee + room * np.tanh((magnitude[over] - knee) / room))
    return out


def minimum_phase(log_magnitude: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
    """Minimum-phase log spectrum for a natural-log magnitude (rfft bins), via the cepstrum.

    The imaginary part is the phase. Minimum phase makes resonances ring only after a
    sound, like real ones, not before it too. Used by :mod:`lucy.core.honk` and
    :mod:`lucy.core.goose_voice`.
    """
    n = 2 * (log_magnitude.size - 1)
    cepstrum = np.fft.irfft(log_magnitude, n)
    cepstrum[1 : n // 2] *= 2.0
    cepstrum[n // 2 + 1 :] = 0.0
    spectrum: npt.NDArray[np.complex128] = np.fft.rfft(cepstrum)
    return spectrum


def level_dbfs(pcm: Pcm) -> float:
    """RMS level in dBFS; :data:`SILENCE_DBFS` for empty or silent audio."""
    if pcm.frames == 0:
        return SILENCE_DBFS
    samples = pcm.samples().astype(np.float32) / _INT16_FULL_SCALE
    rms = math.sqrt(float(np.mean(samples * samples)))
    return SILENCE_DBFS if rms <= 1e-6 else max(SILENCE_DBFS, 20.0 * math.log10(rms))


def trim_silence(
    pcm: Pcm, threshold_dbfs: float, *, frame_s: float = 0.02, pad_s: float = 0.15
) -> Pcm:
    """Drop leading and trailing frames quieter than ``threshold_dbfs``, keeping ``pad_s``.

    Faster uploads, and Whisper hallucinates less without silence. The pad keeps soft
    consonants at the edges.
    """
    frame = max(1, round(frame_s * pcm.sample_rate))
    count = pcm.frames // frame
    if count == 0:
        return pcm
    samples = pcm.samples()[: count * frame].astype(np.float32) / _INT16_FULL_SCALE
    rms = np.sqrt(np.mean(samples.reshape(count, frame) ** 2, axis=1))
    loud = np.flatnonzero(rms > 10.0 ** (threshold_dbfs / 20.0))
    if loud.size == 0:
        return Pcm(b"", pcm.sample_rate)
    pad = round(pad_s / frame_s)
    start = max(0, int(loud[0]) - pad) * frame
    end = min(pcm.frames, (int(loud[-1]) + 1 + pad) * frame)
    return Pcm(pcm.data[start * SAMPLE_WIDTH : end * SAMPLE_WIDTH], pcm.sample_rate)


def chime(
    notes: list[tuple[float, float]],
    sample_rate: int,
    *,
    volume: float = 0.25,
    overtone: float = 0.0,
) -> Pcm:
    """Render ``(frequency_hz, seconds)`` notes peaking at ``volume``, cued as a chime.

    Raised-cosine envelopes avoid clicks. ``overtone`` adds the octave at that fraction,
    which a small speaker plays louder than a pure sine.
    """
    parts: list[npt.NDArray[np.float64]] = []
    for frequency, seconds in notes:
        n = max(1, round(seconds * sample_rate))
        t = np.arange(n) / sample_rate
        envelope = np.sin(np.pi * np.arange(n) / n) ** 2
        tone = np.sin(2 * np.pi * frequency * t) + overtone * np.sin(4 * np.pi * frequency * t)
        parts.append(tone * envelope)
    samples = np.concatenate(parts)
    peak = float(np.max(np.abs(samples))) or 1.0
    return Pcm.from_float(samples * (volume / peak), sample_rate).cued(CueKind.CHIME)
