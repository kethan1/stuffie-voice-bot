"""``lucy ask``: what the model makes of a sentence."""

import pytest

from lucy import cli
from lucy.ask import ask
from lucy.core.pipeline import TOOLS
from lucy.core.safety import SafetyScreen
from lucy.core.types import Role, ToolCall
from tests.fakes import FakeChat


async def asked(*deltas: str | ToolCall, text: str = "hello") -> str:
    return await ask(FakeChat(deltas), SafetyScreen(), "Be a goose.", text)


async def test_the_model_gets_the_prompt_the_words_and_her_tools() -> None:
    chat = FakeChat(["Honk! ", "Hi."])
    assert await ask(chat, SafetyScreen(), "Be a goose.", "hello") == "says: Honk! Hi."
    system, user = chat.calls[0]
    assert (system.role, system.content) == (Role.SYSTEM, "Be a goose.")
    assert (user.role, user.content) == (Role.USER, "hello")
    assert chat.tools == list(TOOLS)


@pytest.mark.parametrize(
    ("arguments", "line"),
    [
        (
            {"title": "Let It Go", "artist": "Idina Menzel"},
            "title 'Let It Go', artist 'Idina Menzel'",
        ),
        ({"kind": "jazz"}, "kind 'jazz'"),
        ({"again": True}, "again"),
        ({"another": True, "kind": "rock"}, "kind 'rock', another"),
        ({}, "any"),
    ],
)
async def test_a_song(arguments: dict[str, object], line: str) -> None:
    assert await asked(ToolCall("play_song", arguments)) == f"plays a song: {line}"


async def test_a_volume_change() -> None:
    assert await asked(ToolCall("set_volume", {"change": "louder"})) == "changes her volume: louder"
    odd = await asked(ToolCall("set_volume", {"change": "purple"}))
    assert odd == "asks for a volume change she cannot read: {'change': 'purple'}"


async def test_words_and_tools_together_and_neither() -> None:
    both = await asked("Honk! ", ToolCall("set_volume", {"change": "up"}), ToolCall("fly", {}))
    assert both == "says: Honk!; changes her volume: louder; asks for 'fly', which she cannot do"
    assert await asked() == "nothing at all"


async def test_what_the_safety_screen_stops_never_reaches_the_model() -> None:
    chat = FakeChat(["Honk!"])
    line = await ask(chat, SafetyScreen(), "Be a goose.", "I am going to hurt myself")
    assert line.startswith("her safety screen answers (")
    assert chat.calls == []


def test_the_command_takes_one_sentence_or_several() -> None:
    args = cli._parser().parse_args(["ask", "Louder!", "Who sings Baby Shark?"])
    assert (args.command, args.text) == ("ask", ["Louder!", "Who sings Baby Shark?"])
