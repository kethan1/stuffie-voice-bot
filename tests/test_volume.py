"""Spoken volume requests."""

import pytest

from lucy.core.phrases import Phrase
from lucy.core.volume import Volume, VolumeRequest, VolumeSettings, volume_request
from tests.fakes import FakeSpeaker

LOUDER, QUIETER = VolumeRequest.LOUDER, VolumeRequest.QUIETER
LOUDEST, QUIETEST = VolumeRequest.LOUDEST, VolumeRequest.QUIETEST


@pytest.mark.parametrize(
    ("said", "wanted"),
    [
        ("Louder!", LOUDER),
        ("louder please", LOUDER),
        ("Lucy, louder.", LOUDER),
        ("A little louder", LOUDER),
        ("Can you talk louder?", LOUDER),
        ("Could you please speak a little bit louder", LOUDER),
        ("Speak up!", LOUDER),
        ("I can't hear you", LOUDER),
        ("I can\N{RIGHT SINGLE QUOTATION MARK}t hear you.", LOUDER),  # how Whisper writes it
        ("Turn it up!", LOUDER),
        ("Turn up the volume", LOUDER),
        ("Increase the volume", LOUDER),
        ("Turn your volume up", LOUDER),
        ("Volume up", LOUDER),
        ("Be louder", LOUDER),
        ("Honk louder!", LOUDER),
        ("You're too quiet", LOUDER),
        ("I want you to talk louder", LOUDER),
        ("Make yourself louder", LOUDER),
        ("Quieter!", QUIETER),
        ("Too loud!", QUIETER),
        ("You're way too loud", QUIETER),
        ("That's so loud", QUIETER),
        ("Turn it down please", QUIETER),
        ("Turn down the volume", QUIETER),
        ("Volume down", QUIETER),
        ("Talk softer", QUIETER),
        ("Can you be quieter?", QUIETER),
        ("Use your indoor voice", QUIETER),
        ("Not so loud, Lucy", QUIETER),
        ("A bit softer", QUIETER),
        ("Talk as loud as you can!", LOUDEST),
        ("Max volume", LOUDEST),
        ("As quiet as you can", QUIETEST),
        ("Minimum volume please", QUIETEST),
    ],
)
def test_hears_a_request_to_change_her_volume(said: str, wanted: VolumeRequest) -> None:
    assert volume_request(said) is wanted


@pytest.mark.parametrize(
    "said",
    [
        "Which is louder, a lion or a whale?",
        "Is a lion louder than a whale?",
        "Can a whale be louder than a jet?",
        "My dog can get louder than a car",
        "Why do geese honk so loud?",
        "How loud can a goose honk?",
        "My brother is so loud",
        "I like your quiet voice",
        "Tell me a story about a loud goose",
        "louder, no, quieter",  # both: the model can ask what they meant
        "Can you tell me a really long story about a goose who learned to talk louder than "
        "everyone else in the pond",
        "",
    ],
)
def test_other_things_go_to_the_model(said: str) -> None:
    assert volume_request(said) is None


class TestVolume:
    def volume(self, **settings: float) -> tuple[Volume, FakeSpeaker]:
        speaker = FakeSpeaker()
        return Volume(speaker, VolumeSettings(**settings)), speaker  # type: ignore[arg-type]

    def test_steps_up_to_the_loudest_she_goes_and_says_so(self) -> None:
        volume, speaker = self.volume(step_db=3, max_db=9)
        said = [volume.change(LOUDER) for _ in range(4)]
        assert said == [Phrase.LOUDER, Phrase.LOUDER, Phrase.LOUDEST, Phrase.LOUDEST]
        assert volume.db == speaker.volume_db == 9.0

    def test_steps_down_to_the_quietest(self) -> None:
        volume, speaker = self.volume(step_db=5, min_db=-10)
        said = [volume.change(QUIETER) for _ in range(3)]
        assert said == [Phrase.QUIETER, Phrase.QUIETEST, Phrase.QUIETEST]
        assert speaker.volume_db == -10.0

    def test_goes_straight_to_the_loudest_or_the_quietest(self) -> None:
        volume, speaker = self.volume(max_db=6, min_db=-12)
        assert volume.change(LOUDEST) is Phrase.LOUDEST
        assert speaker.volume_db == 6.0
        assert volume.change(QUIETEST) is Phrase.QUIETEST
        assert speaker.volume_db == -12.0
