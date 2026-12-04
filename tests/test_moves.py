"""Moves Lucy makes on purpose (lucy.core.moves): from a stage direction in a reply to a
pause in her speech that is cued as the move."""

import pytest

from lucy.core.audio import Cue, CueKind
from lucy.core.honk import GooseCalls, HonkingVoice
from lucy.core.motion import ROUTINES
from lucy.core.moves import MovingVoice, pause_for, split_script, to_script, words_of
from lucy.core.safety import ReplyFilter
from lucy.core.speech import render
from lucy.core.types import Move
from lucy.persona import MOVING_SYSTEM_PROMPT, SYSTEM_PROMPT
from tests.fakes import RATE, FakeTTS


class TestScript:
    @pytest.mark.parametrize(
        ("reply", "script"),
        [
            (
                "*bob* Honk! Bobbing is a goose specialty.",
                "*bob* Honk! Bobbing is a goose specialty.",
            ),
            ("Watch this! *dance* Honk honk!", "Watch this! *dance* Honk honk!"),
            ("Honk! *wiggle*", "Honk! *wiggle*"),
            ("*snap* *nod*", "*snap* *nod*"),
            ("*dance*", "*dance*"),
        ],
    )
    def test_a_move_she_knows_stays_where_the_model_put_it(self, reply: str, script: str) -> None:
        assert to_script(reply) == script

    @pytest.mark.parametrize(
        ("direction", "move"),
        [
            ("*bobs up and down*", Move.BOB),
            ("*Bobbing*", Move.BOB),
            ("*bounces*", Move.BOB),
            ("*nods*", Move.NOD),
            ("*flaps her wings happily*", Move.FLAP),
            ("*waves a wing*", Move.FLAP),
            ("*wiggles*", Move.WIGGLE),
            ("*shakes tail feathers*", Move.WIGGLE),
            ("*does a little dance*", Move.DANCE),
            ("*snaps beak*", Move.SNAP),
            ("*clacks her beak*", Move.SNAP),
            ("*opens beak wide*", Move.OPEN),
            ("*opens wings and flaps*", Move.FLAP),  # her wings do not open: the flap is hers
        ],
    )
    def test_however_the_model_words_it(self, direction: str, move: Move) -> None:
        assert to_script(f"{direction} Honk!") == f"*{move.value}* Honk!"

    @pytest.mark.parametrize("move", Move)
    def test_every_move_can_be_written(self, move: Move) -> None:
        assert to_script(f"*{move.value}*") == f"*{move.value}*"

    @pytest.mark.parametrize(
        ("reply", "script"),
        [
            ("*spins* Whee!", "Whee!"),
            ("Watch this! *jumps high*", "Watch this!"),
            ("*giggles* That's funny.", "That's funny."),
            ("*opens a book* Let's read.", "Let's read."),
            ("*snaps beak* *twirls* Honk!", "*snap* Honk!"),
            ("*spins*", ""),
        ],
    )
    def test_what_she_cannot_do_is_neither_said_nor_done(self, reply: str, script: str) -> None:
        assert to_script(reply) == script

    @pytest.mark.parametrize(
        ("reply", "said"),
        [
            ("I do *not* like ducks.", "I do not like ducks."),
            ("*Geese* are the best.", "Geese are the best."),
            ("**Geese** are the best, *really*.", "Geese are the best, really."),
            ("I can *flap* my wings and *bob* my head.", "I can flap my wings and bob my head."),
            ("Well, *sighs* okay.", "Well, sighs okay."),
            ("*Honk!* Hello.", "Honk! Hello."),
            ("5 * 3 * 2 is 30.", "5 3 2 is 30."),
            ("* one\n* two", "one two"),
        ],
    )
    def test_stars_that_only_stress_a_word_still_say_it(self, reply: str, said: str) -> None:
        assert to_script(reply) == said

    def test_the_words_are_cleaned_for_speech_as_ever(self) -> None:
        assert to_script("Hello \U0001f642 *bob* **Honk!** #1") == "Hello *bob* Honk! 1"
        assert to_script("\U0001f642") == ""

    def test_punctuation_left_over_is_not_a_sentence(self) -> None:
        assert to_script("Sure, *bob*!") == "Sure, *bob*"
        assert to_script("*bob*.") == "*bob*"

    @pytest.mark.parametrize(
        "reply",
        [
            "*bob* Honk! Bobbing is a goose specialty.",
            "*bobs up and down* *nods* *flaps wings* *wiggles* *dances*",
            "*snaps beak* *opens beak wide* Aaah!",
        ],
    )
    def test_the_reply_screen_lets_her_moves_through(self, reply: str) -> None:
        assert ReplyFilter().screen(reply).allowed


class TestSplitting:
    def test_words_and_moves_in_order(self) -> None:
        assert split_script("Watch this! *dance* Honk honk! *bob*") == [
            "Watch this!",
            Move.DANCE,
            "Honk honk!",
            Move.BOB,
        ]
        assert split_script("Honk! Just words.") == ["Honk! Just words."]
        assert split_script("*open*") == [Move.OPEN]

    def test_a_script_reads_back_whatever_was_cleaned_out_of_it(self) -> None:
        """After cleaning, a move may touch the word before it. It is still a move."""
        assert split_script(to_script("Hello \U0001f642 *bobs*")) == ["Hello", Move.BOB]

    def test_what_a_script_says_out_loud(self) -> None:
        assert words_of("*bob* Honk! Watch me. *dance*") == "Honk! Watch me."
        assert words_of("*bob*") == ""


class TestMovingVoice:
    async def test_a_move_is_a_pause_of_its_own_cued_as_that_move(self) -> None:
        tts = FakeTTS()
        voice = MovingVoice(tts, moving=True)
        watch, pause, honk = [part async for part in voice.stream("Watch this! *bob* Honk!")]
        assert tts.texts == ["Watch this!", "Honk!"]  # the move is never said
        assert (watch.cues, honk.cues) == ((), ())
        assert not any(pause.data)  # silence
        seconds = ROUTINES[Move.BOB].seconds
        assert pause.cues == (Cue(CueKind.MOVE, 0.0, seconds, Move.BOB),)
        assert seconds < pause.duration < seconds + 0.3  # and a moment to settle

    @pytest.mark.parametrize("move", Move)
    def test_the_pause_lasts_as_long_as_the_move(self, move: Move) -> None:
        pause = pause_for(move, RATE)
        (cue,) = pause.cues
        assert (cue.move, cue.duration_s) == (move, ROUTINES[move].seconds)
        assert pause.duration > cue.end_s

    async def test_without_motors_the_move_is_left_out_with_no_pause(self) -> None:
        tts = FakeTTS()
        voice = MovingVoice(tts, moving=False)
        parts = [part async for part in voice.stream("Watch this! *bob* Honk!")]
        assert tts.texts == ["Watch this!", "Honk!"]
        assert len(parts) == 2
        assert [part async for part in voice.stream("*dance*")] == []

    async def test_moves_and_honks_keep_their_places_in_a_rendered_line(self) -> None:
        tts = FakeTTS()
        tts.sample_rate = 8_000  # a goose call needs at least that
        voice = MovingVoice(HonkingVoice(tts, GooseCalls(tts.sample_rate)), moving=True)
        line = await render(voice, "Honk! Watch this! *flap* Honk honk!")
        kinds = [(cue.kind, cue.move) for cue in line.cues]
        assert kinds == [
            (CueKind.HONK, None),
            (CueKind.MOVE, Move.FLAP),
            (CueKind.HONK, None),
            (CueKind.HONK, None),
        ]
        starts = [cue.start_s for cue in line.cues]
        assert starts == sorted(starts)
        assert line.cues[1].end_s <= line.cues[2].start_s  # the flap is over before she honks

    def test_it_plays_at_the_rate_of_the_voice_inside(self) -> None:
        assert MovingVoice(FakeTTS(), moving=True).sample_rate == RATE


class TestPrompt:
    @pytest.mark.parametrize("move", Move)
    def test_a_lucy_who_moves_is_told_every_move(self, move: Move) -> None:
        assert f"*{move.value}*" in MOVING_SYSTEM_PROMPT

    def test_a_lucy_who_keeps_still_is_told_none(self) -> None:
        assert "*" not in SYSTEM_PROMPT

    def test_its_example_answers_are_scripts_she_can_perform(self) -> None:
        for example in (
            "*bob* Honk! Bobbing is a goose specialty.",
            "Watch this! *dance* Honk honk!",
        ):
            assert example in MOVING_SYSTEM_PROMPT
            assert to_script(example) == example
