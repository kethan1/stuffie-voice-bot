"""Volume changes the model asks for."""

import pytest

from lucy.core.phrases import Phrase
from lucy.core.volume import SET_VOLUME, Volume, VolumeRequest, VolumeSettings, volume_request
from tests.fakes import FakeSpeaker

LOUDER, QUIETER = VolumeRequest.LOUDER, VolumeRequest.QUIETER
LOUDEST, QUIETEST = VolumeRequest.LOUDEST, VolumeRequest.QUIETEST
MUCH_LOUDER, MUCH_QUIETER = VolumeRequest.MUCH_LOUDER, VolumeRequest.MUCH_QUIETER
NORMAL = VolumeRequest.NORMAL


class TestRequests:
    def test_the_tool_offers_the_model_every_change_and_needs_one(self) -> None:
        assert SET_VOLUME.name == "set_volume"
        change = SET_VOLUME.parameters["properties"]["change"]
        assert change["enum"] == [request.value for request in VolumeRequest]
        assert SET_VOLUME.parameters["required"] == ["change"]

    @pytest.mark.parametrize("request_", list(VolumeRequest))
    def test_every_change_offered_is_understood(self, request_: VolumeRequest) -> None:
        assert volume_request({"change": request_.value}) is request_

    @pytest.mark.parametrize(
        ("written", "wanted"),
        [
            ("Louder", LOUDER),
            (" much_louder ", MUCH_LOUDER),
            ("Much-Quieter", MUCH_QUIETER),
            ("up", LOUDER),
            ("down", QUIETER),
            ("softer", QUIETER),
            ("max", LOUDEST),
            ("minimum", QUIETEST),
            ("whisper", QUIETEST),
            ("reset", NORMAL),
        ],
    )
    def test_a_change_the_model_wrote_its_own_way_is_understood(
        self, written: str, wanted: VolumeRequest
    ) -> None:
        assert volume_request({"change": written}) is wanted

    @pytest.mark.parametrize(
        "arguments", [{}, {"change": ""}, {"change": "purple"}, {"change": 3}, {"level": "louder"}]
    )
    def test_anything_else_is_no_request(self, arguments: dict[str, object]) -> None:
        assert volume_request(arguments) is None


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

    def test_much_is_two_steps(self) -> None:
        volume, speaker = self.volume(step_db=3, max_db=9, min_db=-15)
        assert volume.change(MUCH_LOUDER) is Phrase.LOUDER
        assert speaker.volume_db == 6.0
        assert volume.change(MUCH_LOUDER) is Phrase.LOUDEST  # no further than she goes
        assert speaker.volume_db == 9.0
        assert volume.change(MUCH_QUIETER) is Phrase.QUIETER
        assert speaker.volume_db == 3.0

    def test_normal_is_her_usual_voice_again(self) -> None:
        volume, speaker = self.volume(step_db=3)
        volume.change(MUCH_QUIETER)
        assert volume.change(NORMAL) is Phrase.USUAL_VOLUME
        assert volume.db == speaker.volume_db == 0.0
        assert volume.change(NORMAL) is Phrase.USUAL_VOLUME  # already there: still says so
