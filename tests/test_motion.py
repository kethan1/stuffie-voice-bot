"""Beak and body motion (lucy.core.motion) against recording motors.

Most tests report clips as started in the past so every move is due at once; a few wait
for real to check timing.
"""

import asyncio
import itertools
from dataclasses import replace

import numpy as np
import pytest

from lucy.core.audio import Cue, CueKind, Pcm, amplify, chime
from lucy.core.honk import Call, GooseCalls, HonkingVoice, Mood
from lucy.core.levelling import SPEECH_DBFS
from lucy.core.motion import (
    ROUTINES,
    MotionSettings,
    Puppeteer,
    Step,
    beak_openings,
    beak_through,
    loudness,
    phrase_starts,
    singing,
)
from lucy.core.moves import MovingVoice, pause_for
from lucy.core.speech import render
from lucy.core.types import Motor, Move, Status
from tests.fakes import FakeMotors, FakeTTS, tone

RATE = 8_000
STILL_BODY = MotionSettings(lead_s=0.0, bob_every_s=0.0)


def loud(seconds: float) -> Pcm:
    return tone(seconds, RATE, dbfs=-9.0)


def quiet(seconds: float) -> Pcm:
    return Pcm.silence(seconds, RATE)


def song(notes: int) -> Pcm:
    """``notes`` notes, 0.2 s long and 0.3 s apart, over a steady bass: as loud all through."""
    tune = np.tile((loud(0.2) + quiet(0.3)).samples(), notes) / 32768.0
    bass = 0.4 * np.sin(2 * np.pi * 80 * np.arange(tune.size) / RATE)
    return Pcm.from_float(tune + bass, RATE).cued(CueKind.MUSIC)


def times_opened(powers: list[float]) -> int:
    return sum(not before and after > 0 for before, after in itertools.pairwise([0.0, *powers]))


def rig(settings: MotionSettings = STILL_BODY) -> tuple[Puppeteer, FakeMotors]:
    motors = FakeMotors()
    return Puppeteer(motors, settings), motors


def now() -> float:
    return asyncio.get_running_loop().time()


async def play_at_once(puppeteer: Puppeteer, audio: Pcm) -> None:
    """Report ``audio`` as having started long ago, and let every move it plans happen."""
    puppeteer.playing(audio, now() - 60.0)
    await asyncio.sleep(0.01)


class TestLoudness:
    def test_silence_keeps_the_beak_shut(self) -> None:
        assert not loudness(quiet(0.2)).any()

    def test_a_loud_syllable_opens_it_wide(self) -> None:
        levels = loudness(loud(0.2))
        assert len(levels) == 8  # 25 ms frames
        assert levels.min() > 0.95

    def test_the_gaps_between_words_shut_it(self) -> None:
        assert not loudness(tone(0.1, RATE, dbfs=-40.0)).any()

    def test_ordinary_speech_opens_it_part_way(self) -> None:
        assert 0.3 < loudness(tone(0.1, RATE, dbfs=-25.0)).mean() < 0.7

    def test_it_is_set_against_the_level_her_speech_arrives_at(self) -> None:
        assert loudness(tone(0.1, RATE, dbfs=SPEECH_DBFS + 3.0)).min() == 1.0
        assert 0.8 < loudness(tone(0.1, RATE, dbfs=SPEECH_DBFS)).mean() < 0.95
        assert 0.1 < loudness(tone(0.1, RATE, dbfs=SPEECH_DBFS - 12.0)).mean() < 0.35

    def test_a_short_last_frame_is_measured_on_its_own(self) -> None:
        levels = loudness(loud(0.105))  # 4 whole frames and 5 ms
        assert len(levels) == 5
        assert levels[-1] == pytest.approx(levels[0], abs=0.05)

    def test_chimes_are_not_her_voice(self) -> None:
        ding = chime([(880.0, 0.1)], RATE, volume=0.9)
        levels = loudness(loud(0.1) + ding)
        assert levels[:4].min() > 0.9
        assert not levels[4:].any()


class TestSinging:
    def test_her_voice_is_not_a_song(self) -> None:
        assert not singing(loud(0.2)).any()
        assert not loudness(song(2)).any()

    def test_the_beak_opens_on_each_note_of_a_song_that_is_loud_all_through(self) -> None:
        tune = song(4)
        assert loudness(replace(tune, cues=())).min() == 1.0  # as speech: wide open throughout
        levels = singing(tune).reshape(4, 20)  # 0.5 s to a note
        assert levels[:, :8].min() == 1.0
        assert not levels[:, 8:].any()

    def test_it_goes_by_the_songs_own_level(self) -> None:
        assert singing(amplify(song(4), 0.2)).tolist() == singing(song(4)).tolist()

    def test_a_held_note_shuts_it(self) -> None:
        assert singing(loud(3.0).cued(CueKind.MUSIC)).max() < 0.05

    def test_a_silent_song_keeps_it_shut(self) -> None:
        assert not singing(quiet(1.0).cued(CueKind.MUSIC)).any()

    def test_a_song_inside_a_clip_is_sung_where_it_is(self) -> None:
        clip = loud(0.5) + song(2) + loud(0.5)
        levels = singing(clip)
        assert len(levels) == 80
        assert np.flatnonzero(levels).tolist() == [*range(20, 28), *range(40, 48)]

    @pytest.mark.parametrize("seconds", [0.01, 0.025, 0.06])
    def test_a_song_cut_to_a_moment_is_no_trouble(self, seconds: float) -> None:
        assert not singing(loud(seconds).cued(CueKind.MUSIC)).any()


class TestShape:
    def test_the_beak_opens_at_once_and_shuts_over_a_few_frames(self) -> None:
        openings = beak_openings(np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
        assert openings.tolist() == [0.0, 1.0, 1.0, 0.7, 0.3, 0.0, 0.0]

    def test_it_carries_on_from_where_the_beak_already_is(self) -> None:
        assert beak_openings(np.zeros(3), start=1.0).tolist() == [0.7, 0.3, 0.0]

    def test_a_phrase_starts_after_a_pause(self) -> None:
        levels = np.array([0.0] * 12 + [0.8] * 4 + [0.0] * 4 + [0.8] * 2)
        starts, quiet_end = phrase_starts(levels, quiet_before_s=0.0)
        assert starts == [pytest.approx(0.3)]  # not after the short 0.1 s gap
        assert quiet_end == 0.0

    def test_the_pause_can_begin_in_an_earlier_clip(self) -> None:
        assert phrase_starts(np.array([0.8]), quiet_before_s=1.0)[0] == [0.0]
        assert phrase_starts(np.zeros(4), quiet_before_s=0.1)[1] == pytest.approx(0.2)


class TestBeak:
    async def test_follows_the_voice_and_starts_early(self) -> None:
        settings = MotionSettings(lead_s=0.05, bob_every_s=0.0)
        puppeteer, motors = rig(settings)
        at = now() + 0.1
        puppeteer.playing(quiet(0.05) + loud(0.1) + quiet(0.15), at)
        await asyncio.sleep(0.4)
        beak = motors.of(Motor.BEAK)
        opened = [when for when, power in beak if power > 0]
        assert opened[0] - at == pytest.approx(0.05 - settings.lead_s, abs=0.02)
        powers = [power for _, power in beak if power > 0]
        assert max(powers) == pytest.approx(settings.beak_max_power)
        assert min(powers) >= settings.beak_min_power
        assert beak[-1][1] == 0.0  # shut again
        assert not motors.awake  # the driver sleeps once Lucy is still

    async def test_parts_of_one_word_join_without_a_dip(self) -> None:
        puppeteer, motors = rig()
        start = now() - 60.0
        first = loud(0.11)  # ends part-way through a frame, as streamed parts do
        puppeteer.playing(first, start)
        puppeteer.playing(loud(0.1), start + first.duration)
        await asyncio.sleep(0.01)
        assert motors.powers(Motor.BEAK) == [STILL_BODY.beak_max_power, 0.0]

    async def test_shuts_when_the_sound_stops_mid_word(self) -> None:
        puppeteer, motors = rig()
        await play_at_once(puppeteer, loud(0.1))  # no trailing silence, nothing after
        assert motors.powers(Motor.BEAK)[-1] == 0.0

    async def test_stays_shut_for_chimes(self) -> None:
        puppeteer, motors = rig()
        await play_at_once(puppeteer, chime([(587.0, 0.05), (880.0, 0.07)], RATE, volume=0.9))
        assert motors.moves == []

    async def test_sings_along_to_a_song_with_her_body_still(self) -> None:
        puppeteer, motors = rig(MotionSettings(lead_s=0.0, bob_every_s=0.5))
        await play_at_once(puppeteer, song(4))
        beak = motors.powers(Motor.BEAK)
        assert times_opened(beak) == 4  # once a note
        assert max(beak) == pytest.approx(STILL_BODY.beak_max_power)
        assert beak[-1] == 0.0
        assert motors.of(Motor.BODY) == []  # no bob as each note starts

    async def test_a_dance_in_a_song_leaves_her_beak_to_the_tune(self) -> None:
        puppeteer, motors = rig()
        tune = song(6)  # as long as the dance
        dance = Cue(CueKind.MOVE, 0.0, 0.0, Move.DANCE)
        await play_at_once(puppeteer, replace(tune, cues=(*tune.cues, dance)))
        assert sum(power > 0 for power in motors.powers(Motor.BODY)) == 6  # bob, bob, flap, twice
        assert times_opened(motors.powers(Motor.BEAK)) == 6  # the notes, not the dance's clacks

    async def test_a_motor_that_runs_too_long_rests(self) -> None:
        settings = MotionSettings(lead_s=0.0, bob_every_s=0.0, max_hold_s=0.1)
        puppeteer, motors = rig(settings)
        at = now()
        puppeteer.playing(loud(0.3), at)
        await asyncio.sleep(0.2)
        (opened, power), (rested, rest) = motors.of(Motor.BEAK)[:2]
        assert power > 0
        assert rest == 0.0
        assert rested - opened == pytest.approx(0.1, abs=0.03)


class TestBody:
    async def test_a_honk_is_a_flap(self) -> None:
        puppeteer, motors = rig()
        honk = GooseCalls(RATE).render(Call(1, Mood.EXCITED))
        await play_at_once(puppeteer, honk)
        power = STILL_BODY.body_power
        assert motors.powers(Motor.BODY) == [power, -power, 0.0]
        assert max(motors.powers(Motor.BEAK)) > 0  # the beak opens for the honk too

    async def test_a_flap_lasts_as_long_as_its_honk(self) -> None:
        puppeteer, motors = rig()
        honk = GooseCalls(RATE).render(Call(1, Mood.CALM))
        (cue,) = honk.cues
        at = now()
        puppeteer.playing(honk, at)
        await asyncio.sleep(cue.start_s + 0.9 * cue.duration_s + 0.03)
        body = motors.of(Motor.BODY)
        assert body[0][0] - at == pytest.approx(cue.start_s, abs=0.02)
        assert body[-1][0] - at == pytest.approx(cue.start_s + 0.9 * cue.duration_s, abs=0.02)

    async def test_a_one_way_body_never_runs_backward(self) -> None:
        puppeteer, motors = rig(MotionSettings(lead_s=0.0, bob_every_s=0.0, body_two_way=False))
        await play_at_once(puppeteer, GooseCalls(RATE).render(Call(2, Mood.EXCITED)))
        assert motors.powers(Motor.BODY) == [0.6, 0.0, 0.6, 0.0]

    async def test_every_honk_in_a_rendered_line_flaps(self) -> None:
        tts = FakeTTS()
        tts.sample_rate = RATE
        line = await render(HonkingVoice(tts, GooseCalls(RATE)), "Honk! Hi there. Honk honk!")
        assert [cue.kind for cue in line.cues] == [CueKind.HONK] * 3
        puppeteer, motors = rig()
        await play_at_once(puppeteer, line)
        assert sum(power > 0 for power in motors.powers(Motor.BODY)) == 3

    async def test_she_bobs_at_the_start_of_phrases_but_not_too_often(self) -> None:
        settings = MotionSettings(lead_s=0.0, bob_every_s=0.8)
        puppeteer, motors = rig(settings)
        speech = loud(0.3) + quiet(0.4) + loud(0.3) + quiet(0.4) + loud(0.3)  # phrases 0.7 s apart
        await play_at_once(puppeteer, speech)
        bob = 0.7 * settings.body_power
        assert motors.powers(Motor.BODY) == [pytest.approx(bob), 0.0, pytest.approx(-bob), 0.0]

    async def test_she_bobs_between_the_honks_of_one_line(self) -> None:
        settings = MotionSettings(lead_s=0.0, bob_every_s=0.5)
        puppeteer, motors = rig(settings)
        honk = GooseCalls(RATE).render(Call(1, Mood.EXCITED))
        await play_at_once(puppeteer, honk + quiet(0.3) + loud(0.5) + quiet(0.3) + honk)
        flap, bob = settings.body_power, pytest.approx(0.7 * settings.body_power)
        assert motors.powers(Motor.BODY) == [flap, -flap, 0.0, bob, 0.0, flap, -flap, 0.0]

    async def test_a_honk_is_not_also_a_bob(self) -> None:
        puppeteer, motors = rig(MotionSettings(lead_s=0.0, bob_every_s=0.5))
        await play_at_once(puppeteer, GooseCalls(RATE).render(Call(1, Mood.EXCITED)))
        assert motors.powers(Motor.BODY) == [0.6, -0.6, 0.0]

    async def test_she_ponders_while_thinking(self) -> None:
        puppeteer, motors = rig()
        puppeteer.show(Status.THINKING)
        await asyncio.sleep(0.55)
        assert motors.powers(Motor.BODY) == [0.3, -0.3, 0.0]
        assert not motors.awake


class TestMoves:
    def test_every_move_has_a_routine(self) -> None:
        assert set(ROUTINES) == set(Move)
        for move, routine in ROUTINES.items():
            assert routine.body or routine.beak, move
            assert 0.5 < routine.seconds < 3.5, move  # long enough to see, short enough to wait for

    @pytest.mark.parametrize("move", Move)
    @pytest.mark.parametrize("two_way", [True, False])
    def test_no_routine_runs_a_motor_as_long_as_it_may_be_held(
        self, move: Move, two_way: bool
    ) -> None:
        """Routines rest on their own, so the hold limit never cuts one short."""
        limit = MotionSettings().max_hold_s
        for gesture in (ROUTINES[move].body, ROUTINES[move].beak):
            running = longest = 0.0
            for step in gesture:
                rests = step.power == 0 or (step.power < 0 and not two_way)
                running = 0.0 if rests else running + step.seconds
                longest = max(longest, running)
            assert longest < limit

    def test_the_beak_part_of_a_routine_is_written_over_the_sound(self) -> None:
        openings = np.full(40, 0.3)  # one second of half-open beak
        beak_through(openings, 0.25, (Step(0.1, 1.0), Step(0.1, 0.0), Step(0.1, 0.5)))
        assert list(openings[8:24]) == [0.3] * 2 + [1.0] * 4 + [0.0] * 4 + [0.5] * 4 + [0.3] * 2
        beak_through(openings, 0.9, (Step(0.5, 1.0),))  # runs past the end of the clip
        assert list(openings[34:]) == [0.3] * 2 + [1.0] * 4

    async def test_a_bob_is_three_bobs_up_and_down(self) -> None:
        puppeteer, motors = rig()
        await play_at_once(puppeteer, pause_for(Move.BOB, RATE))
        bob = 0.7 * STILL_BODY.body_power
        assert motors.powers(Motor.BODY) == pytest.approx([bob, -bob, bob, -bob, bob, -bob, 0.0])
        assert motors.of(Motor.BEAK) == []  # her beak has no part in it
        assert not motors.awake

    async def test_a_one_way_body_bobs_and_rests(self) -> None:
        puppeteer, motors = rig(MotionSettings(lead_s=0.0, bob_every_s=0.0, body_two_way=False))
        await play_at_once(puppeteer, pause_for(Move.BOB, RATE))
        bob = pytest.approx(0.7 * STILL_BODY.body_power)
        assert motors.powers(Motor.BODY) == [bob, 0.0, bob, 0.0, bob, 0.0]

    async def test_snapping_her_beak_needs_no_sound(self) -> None:
        puppeteer, motors = rig()
        await play_at_once(puppeteer, pause_for(Move.SNAP, RATE))
        wide = STILL_BODY.beak_max_power
        assert motors.powers(Motor.BEAK) == [wide, 0.0, wide, 0.0, wide, 0.0]
        assert motors.of(Motor.BODY) == []

    async def test_she_holds_her_beak_open_and_shuts_it_again(self) -> None:
        puppeteer, motors = rig()
        at = now()
        puppeteer.playing(pause_for(Move.OPEN, RATE), at)
        await asyncio.sleep(ROUTINES[Move.OPEN].seconds + 0.1)
        (opened, power), (shut, rest) = motors.of(Motor.BEAK)
        assert (power, rest) == (STILL_BODY.beak_max_power, 0.0)
        assert shut - opened == pytest.approx(ROUTINES[Move.OPEN].seconds, abs=0.04)
        assert not motors.awake

    async def test_a_dance_moves_her_body_and_her_beak_together(self) -> None:
        puppeteer, motors = rig()
        await play_at_once(puppeteer, pause_for(Move.DANCE, RATE))
        body, beak = motors.powers(Motor.BODY), motors.powers(Motor.BEAK)
        assert sum(power > 0 for power in body) == 6  # bob, bob, flap, twice
        assert max(body) == STILL_BODY.body_power  # the flaps are as big as a honk's
        assert sum(power > 0 for power in beak) == 8  # a clack on every beat
        assert body[-1] == beak[-1] == 0.0

    async def test_a_move_in_a_line_is_made_where_it_stands(self) -> None:
        tts = FakeTTS()
        tts.sample_rate = RATE
        voice = MovingVoice(HonkingVoice(tts, GooseCalls(RATE)), moving=True)
        line = await render(voice, "Watch this! *bob* Honk!")
        bob, honk = line.cues
        puppeteer, motors = rig()
        at = now()
        puppeteer.playing(line, at)
        await asyncio.sleep(line.duration + 0.05)
        body = motors.of(Motor.BODY)
        assert body[0][0] - at == pytest.approx(bob.start_s, abs=0.03)
        flap = next(when for when, power in body if power == STILL_BODY.body_power)
        assert flap - at == pytest.approx(honk.start_s, abs=0.03)  # then the honk's flap
        assert bob.end_s <= honk.start_s

    async def test_she_does_not_bob_by_herself_into_a_move(self) -> None:
        puppeteer, motors = rig(MotionSettings(lead_s=0.0, bob_every_s=0.5))
        # A phrase starts just before the move: its bob would run into it.
        await play_at_once(puppeteer, quiet(0.3) + loud(0.1) + pause_for(Move.FLAP, RATE))
        flap = STILL_BODY.body_power
        assert motors.powers(Motor.BODY) == [flap, -flap, 0.0] * 3

    async def test_barge_in_stops_a_move_half_way(self) -> None:
        puppeteer, motors = rig()
        puppeteer.playing(pause_for(Move.DANCE, RATE), now())
        await asyncio.sleep(0.25)
        assert motors.awake
        puppeteer.stopped()
        moved = len(motors.moves)
        await asyncio.sleep(0.3)
        assert len(motors.moves) == moved
        assert motors.powers(Motor.BODY)[-1] == motors.powers(Motor.BEAK)[-1] == 0.0
        assert not motors.awake


class TestStillness:
    async def test_nothing_moves_while_she_listens(self) -> None:
        puppeteer, motors = rig()
        puppeteer.show(Status.LISTENING)
        await play_at_once(puppeteer, loud(0.2))  # the "I'm listening" chime, or anything else
        assert motors.moves == []

    async def test_listening_stops_her_at_once(self) -> None:
        puppeteer, motors = rig(MotionSettings(lead_s=0.0))
        puppeteer.playing(GooseCalls(RATE).render(Call(1, Mood.EXCITED)), now())
        await asyncio.sleep(0.15)
        assert motors.awake
        puppeteer.show(Status.LISTENING)
        assert motors.powers(Motor.BEAK)[-1] == motors.powers(Motor.BODY)[-1] == 0.0
        assert not motors.awake
        moved = len(motors.moves)
        await asyncio.sleep(0.25)  # past the end of the flap it had planned
        assert len(motors.moves) == moved  # nothing planned was left behind

    async def test_barge_in_stops_everything_planned(self) -> None:
        puppeteer, motors = rig()
        puppeteer.playing(loud(0.1) + quiet(0.1) + loud(0.1), now())
        await asyncio.sleep(0.05)
        puppeteer.stopped()
        moved = len(motors.moves)
        await asyncio.sleep(0.25)
        assert len(motors.moves) == moved
        assert motors.powers(Motor.BEAK)[-1] == 0.0
        assert not motors.awake

    async def test_she_moves_again_after_listening(self) -> None:
        puppeteer, motors = rig()
        puppeteer.show(Status.LISTENING)
        puppeteer.show(Status.SPEAKING)
        await play_at_once(puppeteer, loud(0.1))
        assert motors.powers(Motor.BEAK)[0] > 0

    async def test_closing_stops_and_sleeps(self) -> None:
        puppeteer, motors = rig()
        puppeteer.playing(loud(0.5), now())
        await asyncio.sleep(0.02)
        puppeteer.close()
        assert motors.powers(Motor.BEAK)[-1] == 0.0
        assert not motors.awake
