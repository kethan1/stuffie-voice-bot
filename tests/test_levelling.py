"""Lucy's usual loudness (lucy.core.levelling): any voice, brought to one speech level."""

import math
from collections.abc import AsyncGenerator, Sequence

import numpy as np
import pytest

from lucy.core.audio import CueKind, Pcm, level_dbfs
from lucy.core.errors import ServiceError
from lucy.core.levelling import SPEECH_DBFS, LevelledVoice, SpeechLevel
from lucy.core.speech import FallbackVoice, render
from tests.fakes import tone

RATE = 22_050


def pause(seconds: float) -> Pcm:
    return Pcm.silence(seconds, RATE)


def hiss(seconds: float, dbfs: float) -> Pcm:
    """Steady noise: the breath and room tone between a voice's words."""
    noise = np.random.default_rng(5).standard_normal(round(seconds * RATE))
    return Pcm.from_float(noise * 10 ** (dbfs / 20) / np.sqrt(np.mean(noise**2)), RATE)


class Voice:
    """A voice that "says" the same parts every time, and can fail part-way."""

    sample_rate = RATE

    def __init__(self, parts: Sequence[Pcm], *, fail_after: int | None = None) -> None:
        self._parts = parts
        self._fail_after = fail_after
        self.handed_over = 0

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        for index, part in enumerate(self._parts):
            if index == self._fail_after:
                raise ServiceError("the voice service stopped")
            self.handed_over += 1
            yield part


def speaking(dbfs: float, *, parts: int = 20) -> Voice:
    """Two seconds of a voice at ``dbfs``, in parts of 100 ms as the cloud voice streams."""
    return Voice([tone(0.1, RATE, dbfs=dbfs)] * parts)


class TestSpeechLevel:
    def test_nothing_heard_is_no_level(self) -> None:
        level = SpeechLevel()
        assert level.dbfs is None
        assert level.speech_s == 0.0
        level.hear(pause(1.0))
        assert level.dbfs is None

    def test_measures_the_level_of_the_speech(self) -> None:
        level = SpeechLevel()
        level.hear(tone(1.0, RATE, dbfs=-20.0))
        assert level.dbfs == pytest.approx(-20.0, abs=0.5)
        assert level.speech_s == pytest.approx(1.0, abs=0.03)

    def test_pauses_do_not_count(self) -> None:
        """A voice that pauses a lot is as loud, when it speaks, as one that does not."""
        level = SpeechLevel()
        for _ in range(4):
            level.hear(tone(0.3, RATE, dbfs=-14.0))
            level.hear(pause(0.5))
            level.hear(hiss(0.4, dbfs=-50.0))  # breath between words is not speech either
        assert level.dbfs == pytest.approx(-14.0, abs=0.5)
        assert level.speech_s == pytest.approx(1.2, abs=0.05)

    def test_soft_syllables_are_speech_too(self) -> None:
        level = SpeechLevel()
        level.hear(tone(1.0, RATE, dbfs=-12.0))
        level.hear(tone(1.0, RATE, dbfs=-22.0))  # 10 dB softer: still her voice
        mean_power = (10 ** (-12 / 10) + 10 ** (-22 / 10)) / 2
        assert level.dbfs == pytest.approx(10 * math.log10(mean_power), abs=0.5)
        assert level.speech_s == pytest.approx(2.0, abs=0.05)

    def test_adds_up_however_the_audio_is_cut(self) -> None:
        whole, parted = SpeechLevel(), SpeechLevel()
        clip = tone(0.6, RATE, dbfs=-16.0) + pause(0.2) + tone(0.4, RATE, dbfs=-24.0)
        whole.hear(clip)
        for start in range(0, len(clip.data), 4410):  # 100 ms parts
            parted.hear(Pcm(clip.data[start : start + 4410], RATE))
        assert whole.dbfs is not None
        assert parted.dbfs == pytest.approx(whole.dbfs, abs=0.3)


class TestLevelledVoice:
    @pytest.mark.parametrize("dbfs", [-11.0, -18.0, -27.0])  # Speechify's loudest to quietest
    async def test_any_voice_comes_out_at_her_usual_loudness(self, dbfs: float) -> None:
        voice = LevelledVoice(speaking(dbfs))
        for _ in range(2):  # the first utterance, and one after its level is known
            assert level_dbfs(await render(voice, "Honk!")) == pytest.approx(SPEECH_DBFS, abs=0.5)

    async def test_volume_trims_it_from_there(self) -> None:
        half = await render(LevelledVoice(speaking(-12.0), volume=0.5), "Honk!")
        assert level_dbfs(half) == pytest.approx(SPEECH_DBFS - 6.0, abs=0.5)
        assert not any((await render(LevelledVoice(speaking(-12.0), volume=0.0), "Honk!")).data)
        with pytest.raises(ValueError, match="negative"):
            LevelledVoice(speaking(-12.0), volume=-1.0)

    async def test_a_new_voice_is_heard_out_before_it_is_played(self) -> None:
        """Otherwise its first words would come at the wrong loudness."""
        raw = speaking(-10.0)
        voice = LevelledVoice(raw)
        stream = voice.stream("Honk!")
        first = await anext(stream)
        assert raw.handed_over == 20  # the whole utterance was heard first
        assert level_dbfs(first) == pytest.approx(SPEECH_DBFS, abs=0.5)
        await stream.aclose()

    async def test_a_known_voice_streams_as_it_comes(self) -> None:
        raw = speaking(-10.0)
        voice = LevelledVoice(raw)
        await render(voice, "Honk!")  # two seconds of it: enough to know its level
        raw.handed_over = 0
        stream = voice.stream("Honk!")
        first = await anext(stream)
        assert raw.handed_over == 1  # passed on at once, not held back
        assert level_dbfs(first) == pytest.approx(SPEECH_DBFS, abs=0.5)
        await stream.aclose()

    async def test_a_short_first_line_does_not_settle_the_level(self) -> None:
        """One short word says little about a voice: it keeps listening until it is sure."""
        raw = Voice([tone(0.1, RATE, dbfs=-14.0)] * 5)  # half a second
        voice = LevelledVoice(raw)
        await render(voice, "Eight.")
        raw.handed_over = 0
        stream = voice.stream("Eight.")
        await anext(stream)
        assert raw.handed_over == 5  # still hearing each utterance out
        await stream.aclose()

    async def test_loud_and_soft_syllables_keep_their_difference(self) -> None:
        """One gain for a whole utterance: it sets her level, it does not ride the volume."""
        raw = Voice([tone(0.5, RATE, dbfs=-10.0), tone(0.5, RATE, dbfs=-20.0)] * 3)
        voice = LevelledVoice(raw)
        await render(voice, "Honk!")
        parts = [part async for part in voice.stream("Honk!")]
        assert level_dbfs(parts[0]) - level_dbfs(parts[1]) == pytest.approx(10.0, abs=0.2)
        assert level_dbfs(parts[2]) == pytest.approx(level_dbfs(parts[0]), abs=0.1)

    async def test_a_quiet_voice_is_turned_up_without_clipping(self) -> None:
        """Its peaks are rounded off below full scale, not flattened against it."""
        spiky = np.zeros(RATE)
        spiky[::200] = 0.4  # peaks far above its level: turned up, both kinds would
        spiky[100::200] = 0.5  # pass full scale
        voice = LevelledVoice(Voice([Pcm.from_float(spiky, RATE)] * 2))
        out = (await render(voice, "Honk!")).samples()
        assert level_dbfs(Pcm.from_float(spiky, RATE)) < SPEECH_DBFS - 6  # so it was turned up
        lower, higher = int(out[0]), int(out[100])
        assert 0.85 * 32768 < lower < higher < 32767  # squeezed in, and still not alike

    async def test_keeps_the_cues(self) -> None:
        honk = tone(1.0, RATE, dbfs=-9.0).cued(CueKind.HONK)
        out = await render(LevelledVoice(Voice([honk, honk])), "Honk!")
        assert [cue.kind for cue in out.cues] == [CueKind.HONK, CueKind.HONK]
        assert out.cues[1].start_s == pytest.approx(1.0)

    async def test_silence_passes_through(self) -> None:
        quiet = pause(0.3)
        assert await render(LevelledVoice(Voice([quiet])), "...") == quiet

    async def test_a_voice_that_fails_has_said_nothing_yet(self) -> None:
        """So a sentence can still move to the on-device voice whole (FallbackVoice)."""
        failing = LevelledVoice(Voice([tone(0.1, RATE, dbfs=-12.0)] * 3, fail_after=2))
        backup = LevelledVoice(speaking(-20.0))
        voice = FallbackVoice(failing, backup)
        out = await render(voice, "Honk!")
        assert out.duration == pytest.approx(2.0)  # the backup's sentence, and only that
        assert level_dbfs(out) == pytest.approx(SPEECH_DBFS, abs=0.5)
