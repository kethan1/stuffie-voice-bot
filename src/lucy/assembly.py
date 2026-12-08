"""Builds Lucy's adapters from her config: the one place every command builds parts.

* Brain: Groq Whisper, gpt-oss (120B as rate-limit fallback), and a separate notes model
  with its own rate limit.
* Voice: Speechify, with Piper standing in on any failure. Both are levelled, then go
  through the goose voice, honks, and moves. Speechify streams at Piper's sample rate, so
  one speaker stream plays either.
* Music: songs from Audius, which needs no key.
* Motors that fail to open are skipped: a toy that cannot move beats one that cannot talk.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass

from lucy.adapters.audius import AudiusLibrary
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
from lucy.core.music import Jukebox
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
    # No fallback for notes: they can wait; answers cannot.
    notes = StreamingChat(
        api, ChatModelSpec(memory.model, memory.params), timeout_s=memory.timeout_s
    )
    return Cloud(api, stt, chat, notes)


# -- her voice ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Voice:
    tts: TextToSpeech
    """Cloud voice backed by the on-device one, or the on-device one alone."""
    name: str
    api: ApiClient | None = None
    fallback: FallbackVoice | None = None

    @property
    def warmers(self) -> tuple[Prewarmable, ...]:
        """Connections to pre-warm while the child talks."""
        return () if self.api is None else (self.api,)

    def on_recovery(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` whenever the cloud voice speaks again after failing."""
        if self.fallback is not None:
            self.fallback.on_recovery(callback)


def load_on_device_voice(config: Config) -> PiperSpeech:
    """Load Piper (blocking). Slowed by as much as the goose voice speeds it up."""
    return PiperSpeech(
        config.tts.voice,
        threads=config.tts.threads,
        length_scale=config.tts.length_scale,
        slower=pitch_ratio(config.tts.goose_voice),
        speaker_id=config.tts.speaker_id,
    )


def as_goose(tts: TextToSpeech, *, goose_voice: float, honk_volume: float) -> TextToSpeech:
    """``tts`` (already levelled) through the goose voice, with "Honk!" as a goose call."""
    if goose_voice > 0:
        tts = GooseVoice(tts, goose_voice)
    return HonkingVoice(tts, GooseCalls(tts.sample_rate, volume=honk_volume))


def connect_cloud_voice(config: Config) -> ApiClient | None:
    """Cloud voice client, or None without an API key."""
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
    """Lucy's voice: the cloud voice (if ``cloud`` and keyed) in front of ``on_device``.

    ``moving``: she has motors, so moves among her words get a pause.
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
        return Voice(finished(backup), name)
    settings = config.tts.cloud
    speechify = SpeechifySpeech(
        api,
        voice_id=settings.voice_id,
        model=settings.model,
        sample_rate=on_device.sample_rate,
        slower=pitch_ratio(config.tts.goose_voice),  # matches the on-device voice
        timeout_s=settings.timeout_s,
    )
    fallback = FallbackVoice(
        LevelledVoice(speechify, volume=settings.volume),
        backup,
        available=api.reachable,
        rest_s=settings.rest_s,
    )
    name = f"Speechify {settings.voice_id}, backed by {name}"
    return Voice(finished(fallback), name, api, fallback)


async def open_voice(
    config: Config, stack: AsyncExitStack, *, cloud: bool = True, moving: bool = False
) -> Voice:
    """Load and warm up the on-device voice, then :func:`build_voice`. Closed with ``stack``."""
    on_device = await asyncio.to_thread(load_on_device_voice, config)
    stack.callback(on_device.close)
    await asyncio.to_thread(on_device.warm_up)
    voice = build_voice(config, on_device, cloud=cloud, moving=moving)
    if voice.api is not None:
        stack.push_async_callback(voice.api.aclose)
    return voice


# -- her music ---------------------------------------------------------------------------


def open_jukebox(config: Config, stack: AsyncExitStack, intros: Sequence[str]) -> Jukebox:
    """Songs from Audius, introduced with ``intros``. Closed with ``stack``."""
    settings = config.music
    api = ApiClient(
        settings.base_url,
        "",  # Audius needs no key
        connect_timeout_s=config.api.connect_timeout_s,
        keepalive_s=config.api.keepalive_s,
    )
    stack.push_async_callback(api.aclose)
    return Jukebox(
        AudiusLibrary(api, timeout_s=settings.timeout_s),
        intros,
        volume=settings.volume,
        max_song_s=settings.max_song_s,
    )


# -- her ears and mouth ------------------------------------------------------------------


def open_speaker(
    config: Config, sample_rate: int, listener: PlaybackListener | None = None
) -> SoundDeviceSpeaker:
    """The speaker opens the sound card lazily, when there is something to play."""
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
    """Claim the PWM channels and GPIO lines, motors still. Blocking: may wait for udev."""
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
    """Puppeteer, or None without working motors. Closed with ``stack``."""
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
    """Opened lazily, when a turn ends. Closed with ``stack``."""
    logbook = Logbook(config.logbook.database, keep_days=config.logbook.keep_days)
    stack.callback(logbook.close)
    return logbook
