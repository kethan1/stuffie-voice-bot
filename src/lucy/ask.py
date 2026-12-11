"""``lucy ask``: what Lucy would do with a sentence, without a microphone or a speaker.

The chat model decides whether a child wants an answer, a song, or a volume change, so this
is how to try a phrasing, or a change to a tool's wording, on the real model.
"""

from lucy.core.music import PLAY_SONG, song_request
from lucy.core.pipeline import TOOLS
from lucy.core.ports import ChatModel, Screen
from lucy.core.types import Message, Role, ToolCall
from lucy.core.volume import SET_VOLUME, volume_request


async def ask(chat: ChatModel, screen: Screen, system_prompt: str, text: str) -> str:
    """One line on what hearing ``text`` leads to. Costs one whole prompt of the allowance."""
    assessment = screen.screen(text)
    if not assessment.allowed:
        return f"her safety screen answers ({assessment.concern.value}); the model never sees it"
    messages = [Message(Role.SYSTEM, system_prompt), Message(Role.USER, text)]
    pieces = [piece async for piece in chat.stream(messages, TOOLS)]
    words = "".join(piece for piece in pieces if isinstance(piece, str)).strip()
    done = [_asked_for(piece) for piece in pieces if isinstance(piece, ToolCall)]
    return "; ".join(([f"says: {words}"] if words else []) + done) or "nothing at all"


def _asked_for(call: ToolCall) -> str:
    if call.name == PLAY_SONG.name:
        song = song_request(call.arguments)
        named = {"title": song.title, "artist": song.artist, "kind": song.kind}
        parts = [f"{name} {value!r}" for name, value in named.items() if value]
        parts += [flag for flag in ("again", "another") if getattr(song, flag)]
        return "plays a song: " + (", ".join(parts) or "any")
    if call.name == SET_VOLUME.name:
        if (change := volume_request(call.arguments)) is not None:
            return f"changes her volume: {change.value}"
        return f"asks for a volume change she cannot read: {dict(call.arguments)!r}"
    return f"asks for {call.name!r}, which she cannot do"
