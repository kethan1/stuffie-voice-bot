import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest

from lucy.adapters.openai_api import ApiClient
from lucy.adapters.piper_tts import slowed_length_scale
from lucy.adapters.speechify_tts import SpeechifySpeech
from lucy.assembly import Voice, build_voice
from lucy.cli import _parser, _trying
from lucy.config import Config, ConfigError, load_config
from lucy.core.audio import CueKind, Pcm
from lucy.core.errors import (
    Backoff,
    ContentRefused,
    RateLimited,
    ServiceError,
    ServiceUnreachable,
)
from lucy.core.goose_voice import GooseVoice
from lucy.core.honk import HonkingVoice
from lucy.core.levelling import LevelledVoice
from lucy.core.moves import MovingVoice
from lucy.core.speech import FallbackVoice, render
from tests.fakes import RATE, FakeTTS

Handler = Callable[[httpx.Request], httpx.Response]
PCM_RATE = 8_000  # the lowest rate Speechify streams


def client(handler: Handler) -> ApiClient:
    return ApiClient("https://api.test/v1", "sk-test", transport=httpx.MockTransport(handler))


async def chunked(*pieces: bytes) -> AsyncIterator[bytes]:
    for piece in pieces:
        yield piece


def speechify(handler: Handler, **options: float) -> SpeechifySpeech:
    # Parts of 10 samples (20 bytes), so a few bytes exercise the splitting.
    return SpeechifySpeech(
        client(handler), voice_id="harper_32", sample_rate=PCM_RATE, part_s=10 / PCM_RATE, **options
    )


async def parts_of(tts: SpeechifySpeech | FallbackVoice, text: str = "Honk!") -> list[Pcm]:
    return [part async for part in tts.stream(text)]


class TestSpeechify:
    async def test_streams_raw_pcm_in_whole_samples(self) -> None:
        seen: list[httpx.Request] = []
        audio = bytes(range(64))  # 32 samples

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            # Split mid-sample on purpose: a sample must never be cut in two.
            return httpx.Response(200, content=chunked(audio[:7], audio[7:21], audio[21:]))

        parts = await parts_of(speechify(handler), "Geese fly in a V.")
        assert b"".join(part.data for part in parts) == audio
        assert all(part.sample_rate == PCM_RATE for part in parts)
        # A part as soon as 20 bytes have arrived; an odd byte waits for its pair.
        assert [len(part.data) for part in parts] == [20, 44]
        (request,) = seen
        assert str(request.url) == "https://api.test/v1/audio/stream"
        assert request.headers["authorization"] == "Bearer sk-test"
        assert json.loads(request.content) == {
            "input": "Geese fly in a V.",
            "voice_id": "harper_32",
            "model": "simba-3.2",
            "output_format": "pcm_8000",
        }

    async def test_numbers_are_read_as_words(self) -> None:
        bodies: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, content=b"\x00\x00")

        await parts_of(speechify(handler), "Seven times eight is 56.")
        assert bodies[0]["options"] == {"text_normalization": True}

    async def test_speaks_more_slowly_for_the_goose_voice(self) -> None:
        bodies: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, content=b"\x00\x00")

        # 1.175x slower is an 85% rate. SSML text must escape "<" and "&".
        await parts_of(speechify(handler, slower=1.175), "Is 3 < 5? Yes & no.")
        await parts_of(speechify(handler, slower=1.0), "Is 3 < 5? Yes & no.")
        assert bodies[0]["input"] == (
            '<speak><prosody rate="-15%">Is 3 &lt; 5? Yes &amp; no.</prosody></speak>'
        )
        assert bodies[1]["input"] == "Is 3 < 5? Yes & no."  # at her usual pace: plain text

    async def test_content_refusal_is_recognised(self) -> None:
        body = {"error": {"code": "content_policy_violation", "message": "refused (violence)"}}
        tts = speechify(lambda _: httpx.Response(400, json=body))
        with pytest.raises(ContentRefused, match="refused"):
            await parts_of(tts)

    async def test_out_of_free_characters_is_an_ordinary_failure(self) -> None:
        body = {"error": {"code": "payment_required", "message": "monthly balance used up"}}
        tts = speechify(lambda _: httpx.Response(402, json=body))
        with pytest.raises(ServiceError, match="balance") as caught:
            await parts_of(tts)
        assert not isinstance(caught.value, ContentRefused)

    async def test_a_short_rate_limit_is_waited_out_once(self) -> None:
        answers = [
            httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"message": "1/s"}}),
            httpx.Response(200, content=b"\x01\x00"),
        ]
        tts = speechify(lambda _: answers.pop(0))
        assert [part.data for part in await parts_of(tts)] == [b"\x01\x00"]

    async def test_a_long_rate_limit_is_reported(self) -> None:
        tts = speechify(
            lambda _: httpx.Response(429, headers={"retry-after": "30"}, json={"error": {}})
        )
        with pytest.raises(RateLimited):
            await parts_of(tts)

    async def test_a_stream_that_breaks_midway_is_a_service_error(self) -> None:
        async def broken() -> AsyncIterator[bytes]:
            yield b"\x01\x00" * 20
            raise httpx.RemoteProtocolError("peer closed connection")

        tts = speechify(lambda _: httpx.Response(200, content=broken()))
        received: list[Pcm] = []

        async def listen() -> None:
            async for part in tts.stream("Honk!"):
                received.append(part)

        with pytest.raises(ServiceError):
            await listen()
        assert received  # the first part was already playable

    def test_only_rates_it_can_stream(self) -> None:
        with pytest.raises(ConfigError, match="11025"):
            SpeechifySpeech(client(lambda _: httpx.Response(200)), voice_id="v", sample_rate=11025)

    async def test_lists_voices_best_first_across_pages(self) -> None:
        pages = {
            None: {
                "voices": [{"id": "b"}, {"id": "a", "staff_pick_rank": 2}],
                "has_more": True,
                "next_cursor": "page 2",
            },
            "page 2": {"voices": [{"id": "c", "staff_pick_rank": 1}], "has_more": False},
        }
        queries: list[dict[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            queries.append(dict(request.url.params))
            return httpx.Response(200, json=pages[request.url.params.get("cursor")])

        voices = await speechify(handler).voices()
        assert [voice["id"] for voice in voices] == ["c", "a", "b"]
        assert queries[0] == {
            "type": "shared",
            "locale": "en",
            "model": "simba-3.2",
            "limit": "200",
        }
        assert queries[1]["cursor"] == "page 2"


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Rig:
    def __init__(self, primary: FakeTTS | None = None, *, available: bool = True) -> None:
        self.primary = primary or FakeTTS(sample=b"\x01\x00")
        self.backup = FakeTTS(sample=b"\x02\x00")
        self.available = available
        self.clock = Clock()
        self.recoveries = 0
        self.voice = FallbackVoice(
            self.primary,
            self.backup,
            available=lambda: self.available,
            rest_s=60.0,
            clock=self.clock,
        )
        self.voice.on_recovery(self.recovered)

    def recovered(self) -> None:
        self.recoveries += 1

    async def say(self, text: str = "Honk!") -> bytes:
        return (await render(self.voice, text)).data


class TestBackoff:
    def test_rests_after_a_failure_and_reports_recovery_once(self) -> None:
        clock = Clock()
        backoff = Backoff(60.0, clock)
        resting = [backoff.resting]
        assert not backoff.succeeded()
        assert backoff.failed(ServiceError("503")) == 60.0
        resting.append(backoff.resting)
        clock.now = 60.0
        resting.append(backoff.resting)
        assert resting == [False, True, False]
        assert backoff.succeeded()
        assert not backoff.succeeded()

    def test_a_rate_limit_can_only_lengthen_the_rest(self) -> None:
        backoff = Backoff(60.0, Clock())
        assert backoff.failed(RateLimited("slow", retry_after_s=120.0)) == 120.0
        assert backoff.failed(RateLimited("slow", retry_after_s=5.0)) == 60.0
        assert backoff.failed(RateLimited("slow", retry_after_s=5.0), 0.0) == 5.0


class TestFallbackVoice:
    async def test_speaks_with_the_cloud_voice(self) -> None:
        rig = Rig(FakeTTS(parts=3, sample=b"\x01\x00"))
        assert await rig.say("Hi") == b"\x01\x00" * 6
        assert rig.backup.texts == []

    async def test_a_failure_before_any_audio_moves_the_sentence_to_the_backup(self) -> None:
        rig = Rig(FakeTTS(ServiceError("503")))
        assert await rig.say("Hi") == b"\x02\x00" * 2
        assert rig.backup.texts == ["Hi"]

    async def test_after_a_failure_the_cloud_voice_rests_then_recovers(self) -> None:
        rig = Rig(FakeTTS(ServiceError("timed out")))
        await rig.say()
        rig.primary.error = None
        await rig.say()
        assert len(rig.primary.texts) == 1  # resting: not even tried
        rig.clock.now = 61.0
        assert await rig.say() == b"\x01\x00" * 5
        assert rig.recoveries == 1
        await rig.say()
        assert rig.recoveries == 1  # only on the way back

    async def test_rests_as_long_as_the_service_asks(self) -> None:
        rig = Rig(FakeTTS(RateLimited("slow down", retry_after_s=120.0)))
        await rig.say()
        rig.primary.error = None
        rig.clock.now = 90.0
        await rig.say()
        assert len(rig.primary.texts) == 1

    async def test_a_known_outage_skips_the_cloud_until_it_is_back(self) -> None:
        rig = Rig(FakeTTS(ServiceUnreachable("no Wi-Fi")))
        await rig.say()
        rig.available = False
        await rig.say()
        assert len(rig.primary.texts) == 1
        rig.available = True
        rig.primary.error = None
        assert await rig.say() == b"\x01\x00" * 5  # no rest: back as soon as reachable
        assert rig.recoveries == 1

    async def test_never_finishes_a_started_sentence_in_another_voice(self) -> None:
        rig = Rig(FakeTTS(ServiceError("dropped"), parts=3, error_after=1))
        with pytest.raises(ServiceError):
            await rig.say()
        assert rig.backup.texts == []

    async def test_a_refused_sentence_is_never_said_by_the_backup(self) -> None:
        rig = Rig(FakeTTS(ContentRefused("refused")))
        with pytest.raises(ContentRefused):
            await rig.say()
        assert rig.backup.texts == []

    def test_both_voices_share_a_sample_rate(self) -> None:
        other = FakeTTS()
        other.sample_rate = RATE * 2
        with pytest.raises(ValueError, match="sample rate"):
            FallbackVoice(other, FakeTTS())


class TestPiperPace:
    """Piper's length scale slows it less than its value, so ``slower`` compensates."""

    def test_no_change_is_no_change(self) -> None:
        assert slowed_length_scale(1.0, 1.0) == 1.0
        assert slowed_length_scale(1.15, 1.0) == 1.15
        assert slowed_length_scale(3.0, 1.0) == 3.0  # even beyond what was measured

    def test_asks_for_more_than_the_ratio_to_get_the_ratio(self) -> None:
        # Measured: a length scale of 1.3 makes speech about 1.19 times as long.
        assert slowed_length_scale(1.0, 1.19) == pytest.approx(1.3, abs=0.005)
        assert slowed_length_scale(1.0, 1.175) == pytest.approx(1.28, abs=0.005)
        assert slowed_length_scale(1.0, 1.25) == pytest.approx(1.375, abs=0.005)

    def test_slows_from_the_pace_she_is_set_to(self) -> None:
        # From 1.2 (really 1.115 times as long) to 1.21 times that: 1.35 times as long.
        assert slowed_length_scale(1.2, 1.21) == pytest.approx(1.5, abs=0.01)
        assert slowed_length_scale(1.0, 1.1) < slowed_length_scale(1.0, 1.2)


def piper_at(rate: int = 22_050) -> FakeTTS:
    piper = FakeTTS()
    piper.sample_rate = rate
    return piper


def honking(voice: Voice) -> HonkingVoice:
    """The HonkingVoice inside the outermost MovingVoice."""
    assert isinstance(voice.tts, MovingVoice)
    assert isinstance(voice.tts._tts, HonkingVoice)
    return voice.tts._tts


def cloud_voice(voice: Voice) -> SpeechifySpeech:
    assert voice.fallback is not None
    primary = voice.fallback._primary
    assert isinstance(primary, LevelledVoice)
    assert isinstance(primary._tts, SpeechifySpeech)
    return primary._tts


class TestBuildVoice:
    @pytest.fixture(autouse=True)
    def no_keys(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)  # no .env
        monkeypatch.delenv("SPEECHIFY_API_KEY", raising=False)
        monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)

    @staticmethod
    def config(tmp_path: Path, toml: str = "") -> Config:
        path = tmp_path / "c.toml"
        path.write_text("[tts]\ngoose_voice = 0.0\n" + toml)
        return load_config(path)

    async def test_without_a_key_the_on_device_voice_speaks(self, tmp_path: Path) -> None:
        on_device = piper_at()
        voice = build_voice(self.config(tmp_path), on_device)  # type: ignore[arg-type]
        levelled = honking(voice)._tts
        assert isinstance(levelled, LevelledVoice)  # at her usual loudness
        assert levelled._tts is on_device
        assert voice.warmers == ()

    async def test_honks_whichever_voice_speaks(self) -> None:
        voice = build_voice(load_config(None), piper_at())  # type: ignore[arg-type]
        assert honking(voice)

    async def test_speaks_with_her_goose_voice_inside_the_honks(self) -> None:
        voice = build_voice(load_config(None), piper_at())  # type: ignore[arg-type]
        assert isinstance(honking(voice)._tts, GooseVoice)  # honks are goose calls already

    @pytest.mark.parametrize("moving", [True, False])
    async def test_makes_her_moves_only_if_she_has_motors(self, moving: bool) -> None:
        on_device = piper_at()
        voice = build_voice(load_config(None), on_device, moving=moving)  # type: ignore[arg-type]
        parts = [part async for part in voice.tts.stream("*bob*")]
        assert [cue.kind for part in parts for cue in part.cues] == [CueKind.MOVE] * moving
        assert on_device.texts == []  # a move is never said

    async def test_keeps_still_unless_told_she_has_motors(self) -> None:
        voice = build_voice(load_config(None), piper_at())  # type: ignore[arg-type]
        assert [part async for part in voice.tts.stream("*bob*")] == []

    async def test_with_a_key_the_cloud_voice_speaks_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SPEECHIFY_API_KEY", "sk-test")
        voice = build_voice(self.config(tmp_path), piper_at())  # type: ignore[arg-type]
        try:
            fallback = honking(voice)._tts
            assert isinstance(fallback, FallbackVoice)
            assert voice.fallback is fallback
            # Each voice is levelled separately so the two match.
            assert isinstance(fallback._primary, LevelledVoice)
            assert isinstance(fallback._backup, LevelledVoice)
            assert cloud_voice(voice).sample_rate == 22_050  # the speaker plays either voice
            assert voice.warmers == (voice.api,)
        finally:
            assert voice.api is not None
            await voice.api.aclose()

    async def test_the_cloud_voice_slows_down_by_what_the_goose_voice_speeds_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SPEECHIFY_API_KEY", "sk-test")
        path = tmp_path / "c.toml"
        for toml, rate in (("", "-7%"), ("[tts]\ngoose_voice = 0.7\n", "-12%")):  # as she ships
            path.write_text(toml)
            voice = build_voice(load_config(path), piper_at())  # type: ignore[arg-type]
            try:
                paced = f'<speak><prosody rate="{rate}">Hi.</prosody></speak>'
                assert cloud_voice(voice)._paced("Hi.") == paced
            finally:
                assert voice.api is not None
                await voice.api.aclose()

    async def test_the_on_device_voice_alone_when_asked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SPEECHIFY_API_KEY", "sk-test")  # as `lucy say --on-device` does
        on_device = piper_at()
        voice = build_voice(self.config(tmp_path), on_device, cloud=False)  # type: ignore[arg-type]
        levelled = honking(voice)._tts
        assert isinstance(levelled, LevelledVoice)
        assert levelled._tts is on_device
        assert voice.api is None

    def test_cloud_settings_are_validated(self, tmp_path: Path) -> None:
        path = tmp_path / "c.toml"
        path.write_text("[tts.cloud]\nvolume = 3.0\n")
        with pytest.raises(ConfigError, match=r"tts\.cloud\.volume"):
            load_config(path)
        path.write_text("[tts.cloud]\nvoice = 'harper_32'\n")
        with pytest.raises(ConfigError, match="unknown setting"):
            load_config(path)


class TestTryingAVoice:
    """``lucy say --voice ID --goose 0.4``: hearing a voice before it is saved."""

    def test_the_command_line_takes_a_voice_and_a_goose_voice(self) -> None:
        args = _parser().parse_args(["say", "--voice", "emily", "--goose", "0.4", "Honk!"])
        assert (args.voice, args.goose, args.text) == ("emily", 0.4, "Honk!")
        plain = _parser().parse_args(["say", "Honk!"])
        assert (plain.voice, plain.goose) == (None, None)

    def test_changes_only_what_was_asked_and_saves_nothing(self) -> None:
        config = load_config(None)
        assert _trying(config, voice_id=None, goose_voice=None) == config
        trying = _trying(config, voice_id="emily", goose_voice=0.4)
        assert (trying.tts.cloud.voice_id, trying.tts.goose_voice) == ("emily", 0.4)
        assert trying.tts.cloud.model == config.tts.cloud.model
        assert config.tts.cloud.voice_id == "carly"  # her own voice is as it was

    def test_zero_is_her_plain_voice_not_no_answer(self) -> None:
        assert _trying(load_config(None), voice_id=None, goose_voice=0.0).tts.goose_voice == 0.0

    @pytest.mark.parametrize("goose_voice", [-0.1, 1.5])
    def test_a_goose_voice_out_of_range_is_refused(self, goose_voice: float) -> None:
        with pytest.raises(ConfigError, match="between 0"):
            _trying(load_config(None), voice_id=None, goose_voice=goose_voice)
