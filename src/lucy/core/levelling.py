"""Lucy's usual loudness, whichever voice is speaking.

Voices arrive at very different levels. Among Speechify's English voices the loudest speaks
over 12 dB above the quietest, some come already touching full scale, and Piper sets each
sentence's highest peak, not its loudness. Left alone, changing her voice would change how
loud she is, her two voices would not match, and a loud voice would have no room left for
the goose voice's resonances (:mod:`lucy.core.goose_voice`): they would be squashed against
full scale, which is heard as distortion.

:class:`LevelledVoice` brings any voice to one speech level, :data:`SPEECH_DBFS`:

* **What it measures** (:class:`SpeechLevel`) is the level of the speech itself, with the
  pauses left out, the way telephone engineers measure it (the "active speech level" of
  ITU-T P.56). A voice that pauses a lot is therefore not turned up for it.
* **It never rides the volume.** The gain is fixed for a whole utterance, from everything
  heard of that voice before, so loud and soft syllables keep their difference. Until it
  has heard a second or so of a voice it holds an utterance back, measures it, and then
  plays it at the right level. That happens while her fixed lines are rendered at start-up,
  and costs nothing with Piper, which renders a sentence in one piece anyway.
* **Room at the top.** :data:`SPEECH_DBFS` leaves the peaks of speech about 6 dB below full
  scale. If a quiet voice has to be turned up far enough to reach it, its peaks are rounded
  off, never clipped.

The goose voice, her honks, and her beak (:mod:`lucy.core.motion`) all count on speech
arriving at this level.
"""

import math
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import replace

import numpy as np

from lucy.core.audio import Pcm, amplify, soft_limit
from lucy.core.ports import TextToSpeech

SPEECH_DBFS = -18.0
"""The level Lucy speaks at: the RMS of her speech, pauses left out, below full scale."""

_FRAME_S = 0.02
_FLOOR_DBFS = -70  # anything quieter is digital silence, not a pause between words
_MARGIN_DB = 15.9  # P.56: sound this far below the speech level is a pause, not speech
_SURE_AFTER_S = 1.5  # speech to hear before trusting the level of a voice
_MOST_GAIN_DB = 20.0  # never turn a voice up by more: that much quieter is not speech


class SpeechLevel:
    """How loud a voice speaks: the level of its speech with the pauses left out.

    It keeps how long the voice has spent at each whole decibel, which is all it needs to
    work the level out again whenever more has been heard.
    """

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
        """How much speech has been heard, pauses left out."""
        return float(self._seconds[self._speech()].sum())

    @property
    def dbfs(self) -> float | None:
        """The level of the speech heard so far, or None if there has been none."""
        speech = self._speech()
        seconds = self._seconds[speech]
        if not seconds.sum():
            return None
        power = 10.0 ** ((np.flatnonzero(speech) + _FLOOR_DBFS) / 10.0)
        return 10.0 * math.log10(float(np.sum(seconds * power) / seconds.sum()))

    def _speech(self) -> np.ndarray:
        """Which levels count as speech: everything down to :data:`_MARGIN_DB` below the
        level of the speech itself. (The two depend on each other, so each level is tried
        as the quietest that counts, from the bottom up.)"""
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
    """A voice (:class:`~lucy.core.ports.TextToSpeech`) at Lucy's usual loudness.

    ``volume`` trims it from there: 1.0 is her usual loudness, 0.5 is 6 dB quieter.
    """

    def __init__(
        self, tts: TextToSpeech, *, volume: float = 1.0, target_dbfs: float = SPEECH_DBFS
    ) -> None:
        if volume < 0:
            raise ValueError(f"a voice's volume cannot be negative ({volume})")
        self._tts = tts
        self._volume = volume
        self._target_dbfs = target_dbfs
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
                    yield _scaled(part, gain)
            return
        # Too little heard of this voice to know its level: hear the utterance out first.
        async with aclosing(self._tts.stream(text)) as parts:
            held = [part async for part in parts]
        for part in held:
            self._level.hear(part)
        gain = self._gain()
        for part in held:
            yield _scaled(part, gain)

    def _gain(self) -> float:
        level = self._level.dbfs
        if level is None:
            return self._volume
        gain_db = min(self._target_dbfs - level, _MOST_GAIN_DB)
        return self._volume * float(10.0 ** (gain_db / 20.0))


def _scaled(pcm: Pcm, gain: float) -> Pcm:
    """``pcm`` at ``gain`` times its level, keeping its cues. Turned up, its peaks are
    rounded off rather than clipped."""
    if gain <= 1.0 or pcm.frames == 0:
        return amplify(pcm, gain)
    samples = soft_limit(pcm.samples().astype(np.float64) * (gain / 32768.0), knee=0.85)
    return replace(Pcm.from_float(samples, pcm.sample_rate), cues=pcm.cues)
