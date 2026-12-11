"""Retired settings in an older config file."""

import logging
from pathlib import Path

import pytest

from lucy.config import RETIRED, ConfigError, load_config, parse_config, without_retired

OLDER = """\
log_level = "info"

[safety]
screen = true                  # on-device screens; keep on
extra_patterns = []

[tts]
honks = true
goose_voice = 0.5

[tts.cloud]
enabled = true
voice_id = "harper_32"

[led]
enabled = false
line = 27

[local]
enabled = false
model = "gemma3:1b"

[local.params]
max_tokens = 100

[session]
greet_on_start = true
earcons = true
awake_s = 30.0
"""


def test_an_older_config_still_loads_without_what_lucy_no_longer_has(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(OLDER)
    with caplog.at_level(logging.WARNING, logger="lucy.config"):
        config = load_config(path)
    assert config.tts.goose_voice == 0.5  # everything else is still read
    assert config.tts.cloud.voice_id == "harper_32"
    assert config.session.awake_s == 30.0
    assert "honks" in caplog.text
    assert "led" in caplog.text


def test_they_can_be_taken_out_of_the_file(tmp_path: Path) -> None:
    tidied = without_retired(OLDER)
    for gone in ("honks", "screen", "[led]", "[local", "greet_on_start", "earcons", "enabled"):
        assert gone not in tidied
    assert "goose_voice = 0.5" in tidied
    assert "extra_patterns = []" in tidied
    assert without_retired(tidied) == tidied
    path = tmp_path / "config.toml"
    path.write_text(tidied)
    load_config(path)


def test_other_unknown_settings_are_still_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown setting"):
        parse_config("[tts]\nhonkz = true\n", tmp_path / "config.toml")
    with pytest.raises(ConfigError, match="unknown setting"):
        parse_config("[motors]\nenabled = true\n[motors.led]\nline = 1\n", tmp_path / "c.toml")


def test_the_template_has_none_of_them() -> None:
    template = (Path(__file__).resolve().parent.parent / "deploy" / "config.toml").read_text()
    assert without_retired(template) == template
    assert "led" in RETIRED


AUDIUS = """
[music]
base_url = "https://api.audius.co/v1"
timeout_s = 10.0
volume = 0.5
max_song_s = 480.0
"""


def test_a_config_from_when_songs_came_from_audius_still_loads(tmp_path: Path) -> None:
    config = parse_config(AUDIUS, tmp_path / "config.toml")
    assert config.music.song_volume == 1.0  # the old volume of 0.5 meant something else
    assert config.music.timeout_s == 10.0
    tidied = without_retired(AUDIUS)
    for gone in ("audius", "volume", "max_song_s"):
        assert gone not in tidied
    assert "timeout_s = 10.0" in tidied
