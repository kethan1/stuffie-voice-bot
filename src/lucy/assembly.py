"""Assembling Lucy's parts from her configuration.

This is the one place that turns settings into concrete adapters, so ``lucy run``
(:mod:`lucy.app`), the other commands (:mod:`lucy.cli`), ``lucy doctor``, and setup mode
all build a part the same way:

* **Her brain** (:func:`build_cloud`): Groq, with Whisper for speech, gpt-oss for replies
  (the 120B model as a rate-limit fallback), and a third model that writes her notes on an
  allowance of its own.
* **Her voice** (:func:`open_voice`): Speechify in the cloud, with Piper on the Pi standing
  in whenever the cloud voice cannot speak (no network, no free characters left, a failing
  service), and as her only voice when no Speechify key is set up. Each voice is brought to
  her usual loudness (:mod:`lucy.core.levelling`), either one goes through her goose voice
  (:mod:`lucy.core.goose_voice`), an interjected "Honk!" becomes a goose call
  (:mod:`lucy.core.honk`), and a move written among her words ("*bob*") becomes a pause in
  which she makes it (:mod:`lucy.core.moves`). The cloud voice streams at Piper's sample
  rate, so one speaker stream plays either voice without resampling.
* **Her ears and mouth** (:func:`open_microphone`, :func:`open_speaker`).
* **Her body** (:func:`start_motion`): the L293D motor driver and the Puppeteer that moves
  it in time with everything she says (:mod:`lucy.core.motion`). If the motors are not
  fitted, or cannot be opened (no PWM overlay, a line in use), she keeps still and goes on
  talking: a toy that cannot move is far better than a toy that cannot talk.
* **Her wing button, power profiles, and logbook.**
"""

import asyncio
import logging
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass

from lucy.adapters.cloud import ChatModelSpec, FallbackChat, StreamingChat, WhisperTranscriber
from lucy.adapters.console import KeyboardButton
from lucy.adapters.logbook import Logbook
from lucy.adapters.motors import L293d, open_l293d
from lucy.adapters.openai_api import ApiClient
from lucy.adapters.piper_tts import PiperSpeech
from lucy.adapters.power import CpuGovernor, NoPowerControl, PowerKnob, PowerManager, WifiPowerSave
from lucy.adapters.sound import SoundDeviceMicrophone, SoundDeviceSpeaker
from lucy.adapters.speechify_tts import SpeechifySpeech
from lucy.config import Config, device, read_api_key
from lucy.core.errors import ConfigError
from lucy.core.goose_voice import GooseVoice, pitch_ratio
from lucy.core.honk import GooseCalls, HonkingVoice
from lucy.core.levelling import LevelledVoice
from lucy.core.motion import Puppeteer
from lucy.core.moves import MovingVoice
from lucy.core.ports import (
    Button,
    ChatModel,
    PlaybackListener,
    PowerControl,
    Prewarmable,
    TextToSpeech,
)
from lucy.core.speech import FallbackVoice
from lucy.core.types import Motor, PowerMode

log = logging.getLogger(__name__)


# -- her brain ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Cloud:
    api: ApiClient
    stt: WhisperTranscriber
    chat: ChatModel
    notes: ChatModel
    """Writes Lucy's notes (lucy.core.notes)."""

    async def aclose(self) -> None:
        await self.api.aclose()


def build_cloud(config: Config) -> Cloud:
    api_key = read_api_key(config.api)
    if not api_key:
        log.error(
            "no API key: install it as the systemd credential %r or set %s (or put it in .env); "
            "Lucy will ask for a grown-up's help until then",
            config.api.api_key_credential,
            config.api.api_key_env,
        )
    api = ApiClient(
        config.api.base_url,
        api_key,
        connect_timeout_s=config.api.connect_timeout_s,
        keepalive_s=config.api.keepalive_s,
    )
    stt = WhisperTranscriber(
        api,
        model=config.stt.model,
        language=config.stt.language,
        prompt=config.stt.prompt,
        timeout_s=config.stt.timeout_s,
        no_speech_threshold=config.stt.no_speech_threshold,
    )
    llm = config.llm
    chat: ChatModel = StreamingChat(
        api, ChatModelSpec(llm.model, llm.params), timeout_s=llm.timeout_s
    )
    if llm.fallback_model:
        fallback = StreamingChat(
            api, ChatModelSpec(llm.fallback_model, llm.fallback_params), timeout_s=llm.timeout_s
        )
        chat = FallbackChat(chat, fallback)
    memory = config.memory
    # No fallback model for the notes: they can wait, and children's answers cannot.
    notes = StreamingChat(
        api, ChatModelSpec(memory.model, memory.params), timeout_s=memory.timeout_s
    )
    return Cloud(api, stt, chat, notes)


# -- her voice ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Voice:
    tts: TextToSpeech
    """What Lucy speaks (and honks) with: the cloud voice backed by the on-device one, or the
    on-device one alone."""
    on_device: PiperSpeech
    name: str
    cloud: SpeechifySpeech | None = None
    api: ApiClient | None = None
    fallback: FallbackVoice | None = None

    @property
    def warmers(self) -> tuple[Prewarmable, ...]:
        """The cloud voice's connection, to pre-warm while the child talks."""
        return () if self.api is None else (self.api,)

    def on_recovery(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` whenever the cloud voice speaks again after failing."""
        if self.fallback is not None:
            self.fallback.on_recovery(callback)

    async def aclose(self) -> None:
        if self.api is not None:
            await self.api.aclose()
        self.on_device.close()


def load_on_device_voice(config: Config) -> PiperSpeech:
    """Load Piper (blocking: reads the model and builds the onnxruntime session).

    It speaks more slowly by as much as the goose voice will speed it up, so Lucy keeps her
    usual pace. Its loudness is set afterwards (:class:`~lucy.core.levelling.LevelledVoice`).
    """
    return PiperSpeech(
        config.tts.voice,
        threads=config.tts.threads,
        length_scale=config.tts.length_scale,
        slower=pitch_ratio(config.tts.goose_voice),
        speaker_id=config.tts.speaker_id,
    )


def as_goose(tts: TextToSpeech, *, goose_voice: float, honk_volume: float) -> TextToSpeech:
    """``tts`` (at Lucy's usual loudness: :class:`~lucy.core.levelling.LevelledVoice`)
    through her goose voice, calling each interjected "Honk!" as a goose would."""
    if goose_voice > 0:
        tts = GooseVoice(tts, goose_voice)
    return HonkingVoice(tts, GooseCalls(tts.sample_rate, volume=honk_volume))


def connect_cloud_voice(config: Config) -> ApiClient | None:
    """A client for the cloud voice service, or None when it has no API key."""
    settings = config.tts.cloud
    api_key = read_api_key(settings)
    if not api_key:
        log.warning(
            "no Speechify API key (systemd credential %r or %s), so Lucy speaks with her "
            "on-device voice; see README.md for her natural voice",
            settings.api_key_credential,
            settings.api_key_env,
        )
        return None
    return ApiClient(
        settings.base_url,
        api_key,
        connect_timeout_s=config.api.connect_timeout_s,
        keepalive_s=config.api.keepalive_s,
        warm_path="audio/models",
    )


def build_voice(
    config: Config, on_device: PiperSpeech, *, cloud: bool = True, moving: bool = False
) -> Voice:
    """Lucy's voice around ``on_device`` (loaded for ``tts.goose_voice``): the cloud voice in
    front, unless ``cloud`` is False or it has no key.

    ``moving``: whether she has motors, so a move among her words gets a pause to be made in.
    """

    def finished(tts: TextToSpeech) -> TextToSpeech:
        goose = as_goose(
            tts, goose_voice=config.tts.goose_voice, honk_volume=config.tts.honk_volume
        )
        return MovingVoice(goose, moving=moving)

    name = config.tts.voice.stem
    backup = LevelledVoice(on_device, volume=config.tts.volume)
    api = connect_cloud_voice(config) if cloud else None
    if api is None:
        return Voice(finished(backup), on_device, name)
    settings = config.tts.cloud
    speechify = SpeechifySpeech(
        api,
        voice_id=settings.voice_id,
        model=settings.model,
        sample_rate=on_device.sample_rate,
        slower=pitch_ratio(config.tts.goose_voice),  # as the on-device voice is
        timeout_s=settings.timeout_s,
    )
    fallback = FallbackVoice(
        LevelledVoice(speechify, volume=settings.volume),
        backup,
        available=api.reachable,
        rest_s=settings.rest_s,
    )
    name = f"Speechify {settings.voice_id}, backed by {name}"
    return Voice(finished(fallback), on_device, name, speechify, api, fallback)


async def open_voice(
    config: Config, stack: AsyncExitStack, *, cloud: bool = True, moving: bool = False
) -> Voice:
    """Load and warm up the on-device voice, then put the cloud voice (if set up) in front.

    ``moving``: whether she has motors to make moves with (:func:`start_motion`). Closed
    with ``stack``.
    """
    on_device = await asyncio.to_thread(load_on_device_voice, config)
    stack.callback(on_device.close)
    await asyncio.to_thread(on_device.warm_up)
    voice = build_voice(config, on_device, cloud=cloud, moving=moving)
    if voice.api is not None:
        stack.push_async_callback(voice.api.aclose)
    return voice


# -- her ears and mouth ------------------------------------------------------------------


def open_speaker(
    config: Config, sample_rate: int, listener: PlaybackListener | None = None
) -> SoundDeviceSpeaker:
    """Her speaker. It opens the sound card itself, when there is something to play."""
    audio = config.audio
    return SoundDeviceSpeaker(
        sample_rate=sample_rate,
        device=device(audio.output_device),
        card=audio.speaker_card,
        latency_s=audio.output_latency_s,
        volume=config.volume,
        blocksize=audio.output_blocksize,
        listener=listener,
    )


def open_microphone(config: Config, *, max_seconds: float) -> SoundDeviceMicrophone:
    audio = config.audio
    return SoundDeviceMicrophone(
        sample_rate=audio.input_sample_rate,
        device=device(audio.input_device),
        card=audio.microphone_card,
        max_seconds=max_seconds,
    )


# -- her body ----------------------------------------------------------------------------


def open_motors(config: Config) -> L293d:
    """Claim the motor driver's PWM channels and GPIO lines, with both motors still.

    Blocking: it may wait a moment for udev to make a newly exported PWM channel writable.
    """
    settings = config.motors
    return open_l293d(
        pwm_chip=settings.pwm_chip,
        frequency_hz=settings.pwm_frequency_hz,
        gpio_chip=settings.gpio_chip,
        channels={
            Motor.BEAK: (
                settings.beak_pwm_channel,
                settings.beak_forward_line,
                settings.beak_backward_line,
            ),
            Motor.BODY: (
                settings.body_pwm_channel,
                settings.body_forward_line,
                settings.body_backward_line,
            ),
        },
    )


async def start_motion(config: Config, stack: AsyncExitStack) -> Puppeteer | None:
    """Lucy's Puppeteer, or None if she has no working motors. Closed with ``stack``."""
    if not config.motors.enabled:
        return None
    try:
        driver = await asyncio.to_thread(open_motors, config)
    except (ConfigError, OSError, ImportError) as error:
        log.warning("Lucy will keep still: her motors are not working (%s)", error)
        return None
    stack.callback(driver.close)
    puppeteer = Puppeteer(driver, config.motors.motion)
    stack.callback(puppeteer.close)  # runs first: stop moving, then release the lines
    return puppeteer


def build_button(config: Config, *, keyboard: bool = False) -> Button:
    if keyboard or config.button.backend == "keyboard":
        return KeyboardButton()
    from lucy.adapters.gpio import GpioButton

    b = config.button
    return GpioButton(b.chip, b.line, active_low=b.active_low, debounce_ms=b.debounce_ms)


# -- her power profiles and logbook ------------------------------------------------------


def build_power(config: Config) -> PowerControl:
    settings = config.power
    knobs: list[PowerKnob] = []
    if settings.manage_cpu_governor:
        governors = {
            PowerMode.ACTIVE: settings.active_governor,
            PowerMode.STANDBY: settings.standby_governor,
            PowerMode.DORMANT: settings.dormant_governor,
        }
        try:
            knobs.append(CpuGovernor(governors))
        except (OSError, RuntimeError) as error:
            log.warning("CPU governor control unavailable: %s", error)
    if settings.manage_wifi:
        try:
            knobs.append(WifiPowerSave(settings.wifi_interface))
        except RuntimeError as error:
            log.warning("Wi-Fi power-save control unavailable: %s", error)
    return PowerManager(knobs) if knobs else NoPowerControl()


def open_logbook(config: Config, stack: AsyncExitStack) -> Logbook:
    """Lucy's logbook. Nothing is read or written until a turn ends. Closed with ``stack``."""
    logbook = Logbook(config.logbook.database, keep_days=config.logbook.keep_days)
    stack.callback(logbook.close)
    return logbook
