"""The settings page's fields, and saving them to config.toml and the credential files.

- :data:`SECTIONS` is a hand-picked subset of config keys (a test checks each against
  :class:`lucy.config.Config`). Safety settings are deliberately only in the Advanced view.
- Saving edits config.toml in place with tomlkit (comments survive), validates it with Lucy's
  own loader before writing, and keeps the previous file for Undo.
- API keys go to root-only files that lucy.service loads as systemd credentials.
"""

import math
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomlkit
import tomlkit.exceptions

from lucy.config import Config, parse_config, setting_range
from lucy.core.errors import ConfigError
from lucy.setup.files import write_atomically


@dataclass(frozen=True, slots=True)
class Field:
    path: str
    """Dotted key in config.toml, such as ``tts.cloud.volume``."""
    label: str
    kind: type
    help: str = ""
    step: float = 0.0

    @property
    def low(self) -> float:
        return setting_range(self.path)[0]

    @property
    def high(self) -> float:
        return setting_range(self.path)[1]


@dataclass(frozen=True, slots=True)
class Section:
    key: str
    title: str
    intro: str
    fields: tuple[Field, ...]


SECTIONS = (
    Section(
        "lucy",
        "Lucy",
        "How she sounds and behaves.",
        (
            Field(
                "tts.cloud.voice_id",
                "Natural voice",
                str,
                "A Speechify voice, such as carly (sudo lucy voices lists them). "
                "Bright, high voices suit her best.",
            ),
            Field(
                "tts.cloud.volume",
                "Natural voice loudness",
                float,
                "1 is her usual loudness, whichever voice it is.",
                step=0.05,
            ),
            Field(
                "tts.volume",
                "Backup voice loudness",
                float,
                "Her voice on the Pi, used when the natural voice can't speak. 1 is as loud.",
                step=0.05,
            ),
            Field(
                "tts.goose_voice",
                "Goose voice",
                float,
                "How much like a goose she sounds: 0 is her plain voice. Try it with Hear her.",
                step=0.05,
            ),
            Field(
                "tts.honk_volume", "Honk loudness", float, "1 is as loud as her voice.", step=0.05
            ),
            Field(
                "music.volume",
                "Song loudness",
                float,
                "0.5 plays most songs about as loud as her voice.",
                step=0.05,
            ),
            Field(
                "session.earcon_volume",
                "Chime loudness",
                float,
                "1 is a little louder than her voice.",
                step=0.05,
            ),
            Field(
                "session.awake_s",
                "Stay quick to answer for (seconds)",
                float,
                "After this long with nobody talking, she saves power.",
                step=5,
            ),
            Field(
                "session.max_turns_per_hour",
                "Most questions per hour",
                int,
                "Protects the free API allowance. 0 means no limit.",
                step=1,
            ),
            Field(
                "turn.speech_threshold_dbfs",
                "Quietest voice she hears (dBFS)",
                float,
                "Lower hears quieter voices, and more noise. -50 suits most rooms.",
                step=1,
            ),
        ),
    ),
    Section(
        "motors",
        "Motors",
        "Her beak and body. Try the numbers with Test motors before saving.",
        (
            Field("motors.enabled", "Beak and body motors are fitted", bool),
            Field(
                "motors.motion.beak_min_power",
                "Smallest beak power",
                float,
                "Just enough to start the beak moving against its spring.",
                step=0.05,
            ),
            Field(
                "motors.motion.beak_max_power",
                "Largest beak power",
                float,
                "Opens the beak wide without slamming it.",
                step=0.05,
            ),
            Field("motors.motion.body_power", "Body power", float, step=0.05),
            Field(
                "motors.motion.body_two_way",
                "Body motor may run both ways",
                bool,
                "Off if it may only run forward, against a spring.",
            ),
            Field(
                "motors.motion.lead_s",
                "Move ahead of her voice by (seconds)",
                float,
                "Larger moves the beak sooner. Try 0.03 to 0.1.",
                step=0.01,
            ),
            Field(
                "motors.motion.bob_every_s",
                "Bob at most every (seconds)",
                float,
                "0: only flap on honks.",
                step=0.5,
            ),
        ),
    ),
    # Rendered by pages._logbook, beside the link to the conversations.
    Section(
        "logbook",
        "Conversations",
        "Lucy writes down what is said to her and what she answers, on her memory card, for "
        "grown-ups to read here. She never reads it back herself.",
        (
            Field(
                "logbook.keep_days",
                "Keep them for (days)",
                int,
                "Older ones are deleted by themselves. 0 keeps them until you delete them.",
                step=1,
            ),
        ),
    ),
)

SECTION = {section.key: section for section in SECTIONS}
MAX_TEXT = 200


def current(config: Any, path: str) -> Any:
    """The value at a dotted ``path`` in a :class:`Config`."""
    for name in path.split("."):
        config = getattr(config, name)
    return config


def parse_section(section: Section, form: Mapping[str, str]) -> tuple[dict[str, Any], list[str]]:
    """The changes a posted section asks for, and anything wrong with them."""
    changes: dict[str, Any] = {}
    problems = []
    for field in section.fields:
        raw = form.get(field.path)
        if field.kind is bool:
            changes[field.path] = raw is not None  # an unticked box is not sent at all
            continue
        text = (raw or "").strip()
        if field.kind is str:
            if not text or len(text) > MAX_TEXT or not text.isprintable():
                problems.append(f"{field.label}: type a value (letters, numbers, and symbols).")
            else:
                changes[field.path] = text
            continue
        try:
            number = int(text) if field.kind is int else float(text)
        except ValueError:
            problems.append(f"{field.label}: type a number.")
            continue
        if not math.isfinite(number) or not field.low <= number <= field.high:
            problems.append(f"{field.label}: use a number from {field.low:g} to {field.high:g}.")
            continue
        changes[field.path] = number
    return changes, problems


def key_problem(key: str) -> str | None:
    """What is wrong with a pasted API key, if anything."""
    key = key.strip()
    if 16 <= len(key) <= 512 and key.isascii() and key.isprintable() and " " not in key:
        return None
    return "That doesn't look like an API key: paste the whole key, and only the key."


@dataclass(frozen=True, slots=True)
class KeyStatus:
    present: bool
    ending: str = ""
    """Last four characters, to tell keys apart."""


class SettingsStore:
    """Lucy's config file and API keys, as setup mode changes them."""

    def __init__(self, path: Path, credentials_dir: Path) -> None:
        self.path = path
        self.credentials_dir = credentials_dir
        self.backup = path.with_name(f"{path.name}.previous")

    def text(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def load(self) -> Config:
        return parse_config(self.text(), self.path)

    @property
    def can_undo(self) -> bool:
        return self.backup.is_file()

    def update(self, changes: Mapping[str, Any]) -> None:
        """Set each dotted key, keeping the rest of the file as is."""
        try:
            document = tomlkit.parse(self.text())
        except tomlkit.exceptions.TOMLKitError as error:
            raise ConfigError(f"{self.path} cannot be edited: {error}") from error
        for path, value in changes.items():
            *tables, key = path.split(".")
            node: Any = document
            for name in tables:
                if name not in node:
                    node[name] = tomlkit.table()
                node = node[name]
            node[key] = value
        self.replace(tomlkit.dumps(document))

    def replace(self, text: str) -> None:
        """Save ``text`` as the whole config file, if Lucy would accept it. Raises ConfigError."""
        parse_config(text, self.path)
        previous = self.text()
        if text == previous:
            return
        mode = self._mode()
        if previous:
            write_atomically(self.backup, previous, mode)
        write_atomically(self.path, text, mode)

    def undo(self) -> None:
        """Restore the file from before the last change (once)."""
        previous = self.backup.read_text(encoding="utf-8")
        parse_config(previous, self.path)
        write_atomically(self.path, previous, self._mode())
        self.backup.unlink()

    def _mode(self) -> int:
        try:
            return stat.S_IMODE(self.path.stat().st_mode)
        except FileNotFoundError:
            return 0o644

    # -- API keys ------------------------------------------------------------------------

    def key_status(self, credential: str) -> KeyStatus:
        try:
            key = (self.credentials_dir / credential).read_text(encoding="utf-8").strip()
        except OSError:
            return KeyStatus(False)
        return KeyStatus(bool(key), key[-4:] if len(key) >= 12 else "")

    def set_key(self, credential: str, key: str) -> None:
        """Store an API key (empty: remove it). Raises ConfigError if it cannot be a key."""
        key = key.strip()
        if key and (problem := key_problem(key)):
            raise ConfigError(problem)
        self.credentials_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.credentials_dir, 0o700)
        # Kept even when empty: lucy.service loads it as a credential.
        write_atomically(self.credentials_dir / credential, key, 0o600)
