"""Configuration: one strictly validated TOML file, with secrets kept out of it.

* Every setting has a default; unknown keys are errors, so typos fail at start-up.
* Relative paths are relative to the config file.
* API keys come from systemd credentials (``LoadCredential=``, readable only by the
  service), or for development from the environment or a ``.env`` file.
"""

import dataclasses
import logging
import math
import os
import tomllib
import types
import typing
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

import tomlkit

from lucy.core.controller import SessionSettings
from lucy.core.errors import ConfigError
from lucy.core.motion import MotionSettings
from lucy.core.pipeline import TurnSettings
from lucy.core.types import RANGE, ranged
from lucy.core.volume import VolumeSettings

log = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("/etc/lucy/config.toml")
EXIT_CONFIG = 78  # EX_CONFIG: lucy.service does not restart on this

RETIRED = frozenset(
    {
        "led",
        "local",
        "logbook.enabled",
        "memory.notes",
        "safety.screen",
        "session.earcons",
        "session.greet_on_start",
        "setup.voice_command",
        "tts.cloud.enabled",
        "tts.honks",
        "volume.commands",
    }
)
"""Removed settings: ignored with a warning in older files, and deleted by ``install.sh``
(:func:`without_retired`)."""


def _gpt_oss_params(max_completion_tokens: int) -> dict[str, Any]:
    return {
        "reasoning_effort": "low",  # a few dozen reasoning tokens, not hundreds
        "include_reasoning": False,  # do not stream reasoning we would discard
        "max_completion_tokens": max_completion_tokens,  # includes reasoning tokens
        "temperature": 0.8,
    }


@dataclass(frozen=True, slots=True)
class ApiSettings:
    base_url: str = "https://api.groq.com/openai/v1"
    api_key_credential: str = "groq_api_key"
    api_key_env: str = "GROQ_API_KEY"
    connect_timeout_s: float = 3.0
    keepalive_s: float = 120.0


@dataclass(frozen=True, slots=True)
class SttSettings:
    model: str = "whisper-large-v3-turbo"
    language: str = "en"
    prompt: str = ""
    timeout_s: float = 8.0
    no_speech_threshold: float = 0.6


@dataclass(frozen=True, slots=True)
class LlmSettings:
    model: str = "openai/gpt-oss-20b"
    params: dict[str, Any] = field(default_factory=lambda: _gpt_oss_params(512))
    fallback_model: str = "openai/gpt-oss-120b"
    """Used when the primary model is rate-limited or failing; "" disables fallback."""
    fallback_params: dict[str, Any] = field(default_factory=lambda: _gpt_oss_params(512))
    timeout_s: float = 10.0
    history_exchanges: int = ranged(6, 0)
    """Most recent exchanges sent word for word; older ones become notes (``memory``)."""


@dataclass(frozen=True, slots=True)
class MemorySettings:
    """Notes on a conversation beyond its last few exchanges (lucy.core.notes)."""

    max_words: int = ranged(60, 10, 200)
    """Upper limit on the notes' length."""
    model: str = "qwen/qwen3.8-27b"
    """Writes the notes. Not ``llm.model``: it has its own rate limit, and it keeps to what
    may be noted (no school names, no made-up "rules") where gpt-oss did not."""
    params: dict[str, Any] = field(
        default_factory=lambda: {
            "reasoning_effort": "none",  # quick and cheap
            "max_completion_tokens": 160,
            "temperature": 0.2,
        }
    )
    timeout_s: float = 10.0


@dataclass(frozen=True, slots=True)
class LogbookSettings:
    """Every conversation, kept for grown-ups to read (lucy.adapters.logbook)."""

    database: Path = Path("/var/lib/lucy/logbook.db")
    """SQLite file (in lucy.service's ``StateDirectory=``)."""
    keep_days: int = ranged(30, 0, 3650)
    """Rows older than this are deleted; 0 keeps them until deleted by hand."""


@dataclass(frozen=True, slots=True)
class SafetySettings:
    extra_patterns: tuple[str, ...] = ()
    """Extra case-insensitive regexes that route to a trusted grown-up."""


@dataclass(frozen=True, slots=True)
class CloudVoiceSettings:
    """Speechify cloud voice; the on-device voice stands in when it fails."""

    base_url: str = "https://api.speechify.ai/v1"
    api_key_credential: str = "speechify_api_key"
    api_key_env: str = "SPEECHIFY_API_KEY"
    model: str = "simba-3.2"
    voice_id: str = "carly"
    """List with `lucy voices`; try with `lucy say --voice`."""
    volume: float = ranged(1.0, 0, 2)
    """1.0 = Lucy's usual loudness, whichever voice (lucy.core.levelling)."""
    timeout_s: float = 2.0
    """Max wait for first audio (or a stall later); then the on-device voice says the sentence."""
    rest_s: float = ranged(60.0, 0)
    """After a failure, seconds on the on-device voice before retrying the cloud."""


@dataclass(frozen=True, slots=True)
class TtsSettings:
    voice: Path = Path("/opt/lucy/voices/en_US-lessac-medium.onnx")
    """On-device Piper voice: the fallback, and the only voice without a Speechify key."""
    threads: int = ranged(3, 1)
    length_scale: float = 1.0
    """> 1.0 speaks more slowly."""
    volume: float = ranged(1.0, 0, 2)
    """1.0 = Lucy's usual loudness, same as the cloud voice (lucy.core.levelling)."""
    speaker_id: int | None = None
    goose_voice: float = ranged(0.4, 0, 1)
    """0 (plain voice) to 1 (honky, raspy, higher, smaller): lucy.core.goose_voice."""
    honk_volume: float = ranged(1.0, 0, 2)
    """1.0 = about as loud as her voice."""
    cloud: CloudVoiceSettings = field(default_factory=CloudVoiceSettings)


@dataclass(frozen=True, slots=True)
class MusicSettings:
    """Songs on request, streamed from Audius (lucy.core.music, lucy.adapters.audius)."""

    base_url: str = "https://api.audius.co/v1"
    timeout_s: float = 10.0
    """Max wait for a search, or for a song to start or keep coming."""
    volume: float = ranged(0.5, 0, 2)
    """1.0 plays songs as recorded, usually louder than her voice; 0.5 is about as loud."""
    max_song_s: float = ranged(480.0, 30, 3600)
    """Longer tracks are skipped."""


@dataclass(frozen=True, slots=True)
class AudioSettings:
    input_device: str = ""
    """PortAudio device name (substring) or index; empty means the ALSA default."""
    output_device: str = ""
    speaker_card: str = ""
    """ALSA card id (``aplay -l``, in brackets), used when ``output_device`` is empty. If
    unplugged or "", any plugged-in USB speaker is used."""
    microphone_card: str = ""
    """Same, for the microphone (``arecord -l``)."""
    input_sample_rate: int = 16_000
    output_latency_s: float = 0.08
    output_blocksize: int = 1024


@dataclass(frozen=True, slots=True)
class ButtonSettings:
    backend: str = "gpio"
    """``gpio`` (wing button) or ``keyboard`` (Enter to talk, for bring-up)."""
    chip: str = "/dev/gpiochip0"
    line: int = 17
    active_low: bool = True
    debounce_ms: int = 15


@dataclass(frozen=True, slots=True)
class MotorSettings:
    """Lucy's beak and body motors on an L293D driver (docs/HARDWARE.md)."""

    enabled: bool = False
    pwm_chip: Path = Path("/sys/class/pwm/pwmchip0")
    """From ``dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4``."""
    pwm_frequency_hz: int = ranged(20_000, 1_000, 50_000)
    """Above hearing, so the motors do not whine."""
    gpio_chip: str = "/dev/gpiochip0"
    beak_pwm_channel: int = 0
    """GPIO12 (pin 32) -> 1,2EN."""
    beak_forward_line: int = 22
    """GPIO22 (pin 15) -> 1A; high opens the beak."""
    beak_backward_line: int = 23
    """GPIO23 (pin 16) -> 2A."""
    body_pwm_channel: int = 1
    """GPIO13 (pin 33) -> 3,4EN."""
    body_forward_line: int = 24
    """GPIO24 (pin 18) -> 3A."""
    body_backward_line: int = 25
    """GPIO25 (pin 22) -> 4A."""
    motion: MotionSettings = field(default_factory=MotionSettings)

    def lines(self) -> dict[str, int]:
        """The four direction lines, by setting name."""
        return {
            "beak_forward_line": self.beak_forward_line,
            "beak_backward_line": self.beak_backward_line,
            "body_forward_line": self.body_forward_line,
            "body_backward_line": self.body_backward_line,
        }


@dataclass(frozen=True, slots=True)
class PowerSettings:
    manage_cpu_governor: bool = True
    active_governor: str = "performance"
    standby_governor: str = "ondemand"
    dormant_governor: str = "powersave"
    manage_wifi: bool = True
    wifi_interface: str = "wlan0"


@dataclass(frozen=True, slots=True)
class SetupSettings:
    """Setup mode: Lucy's own hotspot and a settings page for a phone (lucy.setup)."""

    enabled: bool = True
    hold_to_start_s: float = ranged(3.0, 0)
    """Seconds to hold her wing at wake-up to start setup mode; 0 disables."""
    when_offline: bool = True
    """Start setup mode if no network connects within ``offline_wait_s`` of boot."""
    offline_wait_s: float = 90.0
    idle_timeout_s: float = ranged(600.0, 60)
    """Leave setup mode after this many idle seconds."""
    interface: str = "wlan0"
    hotspot_file: Path = Path("/etc/lucy/setup-hotspot.toml")
    """Hotspot name and password (root-only), made by ``lucy setup-card``."""
    credentials_dir: Path = Path("/etc/lucy/credentials")
    """Where the settings page saves API keys (lucy.service's credentials)."""


@dataclass(frozen=True, slots=True)
class Config:
    log_level: str = "info"
    system_prompt_file: Path | None = None
    """Replaces Lucy's built-in system prompt."""
    api: ApiSettings = field(default_factory=ApiSettings)
    stt: SttSettings = field(default_factory=SttSettings)
    llm: LlmSettings = field(default_factory=LlmSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    logbook: LogbookSettings = field(default_factory=LogbookSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)
    tts: TtsSettings = field(default_factory=TtsSettings)
    music: MusicSettings = field(default_factory=MusicSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    button: ButtonSettings = field(default_factory=ButtonSettings)
    motors: MotorSettings = field(default_factory=MotorSettings)
    power: PowerSettings = field(default_factory=PowerSettings)
    turn: TurnSettings = field(default_factory=TurnSettings)
    session: SessionSettings = field(default_factory=SessionSettings)
    volume: VolumeSettings = field(default_factory=VolumeSettings)
    setup: SetupSettings = field(default_factory=SetupSettings)


def load_config(path: Path | None) -> Config:
    """Load ``path``, or the defaults when it is None."""
    if path is None:
        return Config()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    return parse_config(text, path)


def parse_config(text: str, path: Path) -> Config:
    """Parse ``text`` as the config file at ``path`` (for relative paths) without reading it."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from error
    config = _build(Config, data, "", path.parent)
    _validate(config)
    return config


def default_config_path(environ: Mapping[str, str] = os.environ) -> Path | None:
    if override := environ.get("LUCY_CONFIG"):
        return Path(override)
    return DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.is_file() else None


class KeySource(Protocol):
    """Settings naming where an API key comes from."""

    @property
    def api_key_credential(self) -> str: ...

    @property
    def api_key_env(self) -> str: ...


def read_api_key(
    settings: KeySource,
    environ: Mapping[str, str] = os.environ,
    env_file: Path = Path(".env"),
) -> str:
    """API key from a systemd credential, then the environment, then ``env_file``; or ""."""
    if credentials := environ.get("CREDENTIALS_DIRECTORY"):
        path = Path(credentials) / settings.api_key_credential
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    if key := environ.get(settings.api_key_env, "").strip():
        return key
    return _read_env_file(env_file).get(settings.api_key_env, "")


def _read_env_file(path: Path) -> dict[str, str]:
    """``NAME=value`` lines, optionally quoted or after ``export``."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:  # a key problem must never stop Lucy from starting
        return {}
    values = {}
    for line in lines:
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if not sep or name.startswith("#"):
            continue
        value = value.strip()
        quote = value[:1]
        if quote in ("'", '"'):
            value = value[1:].partition(quote)[0]
        else:
            value = value.partition(" #")[0].rstrip()
        values[name.strip()] = value
    return values


def read_system_prompt(config: Config, default: str) -> str:
    if config.system_prompt_file is None:
        return default
    try:
        prompt = config.system_prompt_file.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ConfigError(f"cannot read system_prompt_file: {error}") from error
    if not prompt:
        raise ConfigError(f"{config.system_prompt_file} is empty")
    return prompt


def device(name: str) -> int | str | None:
    """Config device string -> PortAudio device (index, name, or None for default)."""
    name = name.strip()
    if not name:
        return None
    return int(name) if name.isdigit() else name


def setting_range(path: str) -> tuple[float, float]:
    """The ``(low, high)`` of the numeric config key at dotted ``path``."""
    owner: Any = Config
    *tables, key = path.split(".")
    for name in tables:
        owner = typing.get_type_hints(owner)[name]
    (found,) = [f for f in dataclasses.fields(owner) if f.name == key]
    low, high = found.metadata[RANGE]
    return low, high


def _range_problems(settings: Any, where: str, skip: frozenset[str]) -> list[str]:
    problems = []
    for found in dataclasses.fields(settings):
        name = _dotted(where, found.name)
        value = getattr(settings, found.name)
        if name in skip:
            continue
        if dataclasses.is_dataclass(value):
            problems += _range_problems(value, name, skip)
        elif RANGE in found.metadata:
            low, high = found.metadata[RANGE]
            if not low <= value <= high:
                limit = f"at least {low:g}" if high == math.inf else f"between {low:g} and {high:g}"
                problems.append(f"{name} must be {limit}")
    return problems


def _validate(config: Config) -> None:
    cloud, volume = config.tts.cloud, config.volume
    # Motor settings matter only with motors fitted.
    skip = frozenset() if config.motors.enabled else frozenset({"motors"})
    problems = _range_problems(config, "", skip)
    if config.button.backend not in ("gpio", "keyboard"):
        problems.append("button.backend must be 'gpio' or 'keyboard'")
    if not 0 < volume.step_db <= 12:
        problems.append("volume.step_db must be above 0 and at most 12")
    if not -60 <= volume.speaker_db <= volume.speaker_max_db <= 12:
        problems.append(
            "volume.speaker_db must be between -60 and volume.speaker_max_db, "
            "and volume.speaker_max_db at most 12"
        )
    if cloud.timeout_s <= 0:
        problems.append("tts.cloud.timeout_s must be positive")
    if config.music.timeout_s <= 0:
        problems.append("music.timeout_s must be positive")
    if config.audio.input_sample_rate not in (8_000, 16_000, 22_050, 24_000, 44_100, 48_000):
        problems.append("audio.input_sample_rate must be a standard rate (16000 recommended)")
    problems += _conversation_problems(config)
    if config.motors.enabled:
        problems += _motor_problems(config)
    if problems:
        raise ConfigError("invalid configuration: " + "; ".join(problems))


def _conversation_problems(config: Config) -> list[str]:
    session, setup = config.session, config.setup
    problems = []
    if not config.memory.model.strip():
        problems.append("memory.model must name a model")
    if config.memory.timeout_s <= 0:
        problems.append("memory.timeout_s must be positive")
    if session.tap_max_s >= session.max_record_s:
        problems.append("session.tap_max_s must be shorter than session.max_record_s")
    if not 0 < session.tap_gap_s <= 3:
        problems.append("session.tap_gap_s must be above 0 and at most 3 (seconds)")
    if session.forget_after_s <= 0:
        problems.append("session.forget_after_s must be positive")
    if setup.offline_wait_s <= 0:
        problems.append("setup.offline_wait_s must be positive")
    return problems


def _motor_problems(config: Config) -> list[str]:
    motors, motion = config.motors, config.motors.motion
    problems = []
    if motors.beak_pwm_channel == motors.body_pwm_channel:
        problems.append("motors.beak_pwm_channel and motors.body_pwm_channel must differ")
    taken = {}
    if config.button.chip == motors.gpio_chip and config.button.backend == "gpio":
        taken[config.button.line] = "button.line"
    for setting, line in motors.lines().items():
        name = f"motors.{setting}"
        if line < 0:
            problems.append(f"{name} must be a GPIO line number")
        elif line in taken:
            problems.append(f"{name} {line} is already used by {taken[line]}")
        taken[line] = name
    if motion.beak_min_power > motion.beak_max_power:
        problems.append("motors.motion.beak_min_power must not be above beak_max_power")
    if motion.max_hold_s <= 0:
        problems.append("motors.motion.max_hold_s must be positive")
    return problems


def without_retired(text: str) -> str:
    """Config file ``text`` with every :data:`RETIRED` setting removed."""
    document = tomlkit.parse(text)
    for path in sorted(RETIRED):
        *tables, key = path.split(".")
        node: Any = document
        for name in tables:
            node = node.get(name) if isinstance(node, Mapping) else None
        if isinstance(node, MutableMapping) and key in node:
            del node[key]
    return tomlkit.dumps(document)


# -- strict TOML -> dataclass conversion ---------------------------------------------------

T = TypeVar("T")


def _build(cls: type[T], table: Any, where: str, base: Path) -> T:
    label = f"[{where}]" if where else "the top level"
    if not isinstance(table, Mapping):
        raise ConfigError(f"{label} must be a table")
    fields = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    retired = [name for name in table if _dotted(where, name) in RETIRED]
    if retired:
        log.warning(
            "ignoring setting(s) Lucy no longer has in %s: %s (delete them)",
            label,
            ", ".join(retired),
        )
        table = {name: value for name, value in table.items() if name not in retired}
    unknown = sorted(set(table) - fields)
    if unknown:
        raise ConfigError(f"unknown setting(s) in {label}: {', '.join(unknown)}")
    hints = typing.get_type_hints(cls)
    values = {
        name: _coerce(hints[name], value, _dotted(where, name), base)
        for name, value in table.items()
    }
    return cls(**values)


def _dotted(where: str, name: str) -> str:
    return f"{where}.{name}" if where else name


def _coerce(kind: Any, value: Any, where: str, base: Path) -> Any:
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if dataclasses.is_dataclass(kind):
        return _build(kind, value, where, base)  # type: ignore[arg-type]
    if origin in (typing.Union, types.UnionType):
        (inner,) = [arg for arg in args if arg is not type(None)]
        return _coerce(inner, value, where, base)
    if kind is Any:
        return value
    if kind is bool and isinstance(value, bool):
        return value
    if kind is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if kind is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if kind is str and isinstance(value, str):
        return value
    if kind is Path and isinstance(value, str):
        return base / value  # an absolute value ignores base
    if origin is tuple and isinstance(value, list):
        return tuple(_coerce(args[0], item, f"{where}[]", base) for item in value)
    if origin is dict and isinstance(value, Mapping):
        return dict(value)
    expected = getattr(kind, "__name__", str(kind))
    raise ConfigError(f"{where} should be {expected}, not {type(value).__name__} ({value!r})")
