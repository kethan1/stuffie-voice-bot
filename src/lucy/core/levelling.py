"""Brings any voice to one speech level, :data:`SPEECH_DBFS`.

Voices differ by 12 dB or more, and a loud one leaves no headroom for the goose filter.

* Measures active speech level (ITU-T P.56), so pauses don't count.
* One gain per utterance, from everything heard so far; until ~1.5 s of a voice is
  heard, an utterance is held back and measured first.
* Peaks sit ~6 dB below full scale; big boosts are soft-limited, not clipped.

The goose voice, honks and beak (:mod:`lucy.core.motion`) all assume this level.
"""

import math
from collections.abc import AsyncGenerator
from contextlib import aclosing

import numpy as np

from lucy.core.audio import Pcm, amplify
from lucy.core.ports import TextToSpeech

SPEECH_DBFS = -18.0
"""RMS of Lucy's speech, pauses left out."""

_FRAME_S = 0.02
_FLOOR_DBFS = -70  # quieter is digital silence, not a pause
_MARGIN_DB = 15.9  # P.56: this far below the speech level is a pause
_SURE_AFTER_S = 1.5  # speech heard before a voice's level is trusted
_MOST_GAIN_DB = 20.0  # anything that much quieter is not speech


class SpeechLevel:
    """A voice's active speech level, from a histogram of seconds per whole dB."""

    def __init__(self) -> None:
        self._seconds = np.zeros(1 - _FLOOR_DBFS)  # at -70, -69, ..., 0 dBFS

    def hear(self, audio: Pcm) -> None:
        samples = audio.samples().astype(np.float64) / 32768.0
        size = max(1, round(_FRAME_S * audio.sample_rate))
        for start in range(0, samples.size, size):
            frame = samples[start : start + size]
            power = float(np.mean(frame * frame))
            if power <= 0.0:
                continue
            db = round(10.0 * math.log10(power))
            if db >= _FLOOR_DBFS:
                self._seconds[min(db, 0) - _FLOOR_DBFS] += frame.size / audio.sample_rate

    @property
    def speech_s(self) -> float:
        """Seconds of speech heard, pauses left out."""
        return float(self._seconds[self._speech()].sum())

    @property
    def dbfs(self) -> float | None:
        """Speech level so far, or None before any speech."""
        speech = self._speech()
        seconds = self._seconds[speech]
        if not seconds.sum():
            return None
        power = 10.0 ** ((np.flatnonzero(speech) + _FLOOR_DBFS) / 10.0)
        return 10.0 * math.log10(float(np.sum(seconds * power) / seconds.sum()))

    def _speech(self) -> np.ndarray:
        """Levels within :data:`_MARGIN_DB` of the speech level.

        The two depend on each other, so each cutoff is tried from the bottom up."""
        levels = np.arange(self._seconds.size) + _FLOOR_DBFS
        energy = self._seconds * 10.0 ** (levels / 10.0)
        speech = self._seconds > 0
        for quietest in np.flatnonzero(speech):
            seconds = self._seconds[quietest:].sum()
            level = 10.0 * math.log10(energy[quietest:].sum() / seconds)
            if level - levels[quietest] <= _MARGIN_DB:
                speech[:quietest] = False
                break
        return speech


class LevelledVoice:
    """A voice at :data:`SPEECH_DBFS`, trimmed by ``volume`` (0.5 is 6 dB quieter)."""

    def __init__(self, tts: TextToSpeech, *, volume: float = 1.0) -> None:
        if volume < 0:
            raise ValueError(f"a voice's volume cannot be negative ({volume})")
        self._tts = tts
        self._volume = volume
        self._level = SpeechLevel()

    @property
    def sample_rate(self) -> int:
        return self._tts.sample_rate

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        if self._level.speech_s >= _SURE_AFTER_S:
            gain = self._gain()  # one gain for the whole utterance
            async with aclosing(self._tts.stream(text)) as parts:
                async for part in parts:
                    self._level.hear(part)
                    yield amplify(part, gain)
            return
        # Level not known yet: hear the utterance out first.
        async with aclosing(self._tts.stream(text)) as parts:
            held = [part async for part in parts]
        for part in held:
            self._level.hear(part)
        gain = self._gain()
        for part in held:
            yield amplify(part, gain)

    def _gain(self) -> float:
        level = self._level.dbfs
        if level is None:
            return self._volume
        gain_db = min(SPEECH_DBFS - level, _MOST_GAIN_DB)
        return self._volume * float(10.0 ** (gain_db / 20.0))
