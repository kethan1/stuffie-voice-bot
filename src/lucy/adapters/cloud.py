"""Speech-to-text and chat over an OpenAI-compatible API (GroqCloud by default)."""

import json
import logging
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from lucy.adapters.openai_api import ApiClient
from lucy.core.audio import Pcm
from lucy.core.errors import AuthenticationError, ServiceError, ServiceUnreachable
from lucy.core.ports import ChatModel
from lucy.core.types import Message, Tool, ToolCall

log = logging.getLogger(__name__)


class WhisperTranscriber:
    """``POST /audio/transcriptions`` with ``whisper-large-v3-turbo``.

    * 16 kHz mono WAV: Whisper's native format, no resampling or encoding cost.
    * Pinned ``language`` skips detection: faster, and better on short child utterances.
    * ``verbose_json`` gives ``no_speech_prob``, to drop non-speech segments (Whisper's
      classic "Thank you." on background noise).
    """

    def __init__(
        self,
        api: ApiClient,
        *,
        model: str,
        language: str,
        prompt: str = "",
        timeout_s: float = 8.0,
        no_speech_threshold: float = 0.6,
    ) -> None:
        self._api = api
        self._form = {
            "model": model,
            "language": language,
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if prompt:
            self._form["prompt"] = prompt
        self._timeout_s = timeout_s
        self._no_speech_threshold = no_speech_threshold

    async def transcribe(self, speech: Pcm) -> str:
        body = await self._api.post_form(
            "audio/transcriptions",
            data=self._form,
            files={"file": ("speech.wav", speech.to_wav(), "audio/wav")},
            timeout_s=self._timeout_s,
        )
        segments = body.get("segments")
        if not isinstance(segments, list) or not segments:
            return str(body.get("text", "")).strip()
        kept = [
            str(segment.get("text", ""))
            for segment in segments
            if isinstance(segment, dict)
            and float(segment.get("no_speech_prob", 0.0)) < self._no_speech_threshold
        ]
        if len(kept) < len(segments):
            log.debug("dropped %d non-speech segment(s)", len(segments) - len(kept))
        return " ".join(part.strip() for part in kept).strip()


@dataclass(frozen=True, slots=True)
class ChatModelSpec:
    model: str
    params: Mapping[str, Any] = field(default_factory=dict)
    """Model-specific request fields, e.g. ``reasoning_effort`` for gpt-oss."""


class StreamingChat:
    """``POST /chat/completions`` with ``stream: true``, yielding content deltas.

    A tool the model asks for arrives in pieces too; it is yielded whole, after the words.
    """

    def __init__(self, api: ApiClient, spec: ChatModelSpec, *, timeout_s: float = 10.0) -> None:
        self._api = api
        self._spec = spec
        self._timeout_s = timeout_s

    @property
    def model(self) -> str:
        return self._spec.model

    async def stream(
        self, messages: Sequence[Message], tools: Sequence[Tool] = ()
    ) -> AsyncGenerator[str | ToolCall, None]:
        payload = {
            **self._spec.params,
            "model": self._spec.model,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
            "stream": True,
        }
        if tools:
            payload["tools"] = [_described(tool) for tool in tools]
        asked: dict[int, list[str]] = {}  # by index: a tool's name, then its arguments as JSON
        async with self._api.stream_events(
            "chat/completions", payload, timeout_s=self._timeout_s
        ) as events:
            async for event in events:
                for choice in event.get("choices") or ():
                    delta = choice.get("delta") or {}
                    # Streamed reasoning arrives in delta.reasoning; never speak it.
                    content = delta.get("content")
                    if content:
                        yield content
                    for piece in delta.get("tool_calls") or ():
                        function = piece.get("function") or {}
                        parts = asked.setdefault(piece.get("index") or 0, ["", ""])
                        parts[0] += function.get("name") or ""
                        parts[1] += function.get("arguments") or ""
        for name, arguments in asked.values():
            yield ToolCall(name, _arguments(arguments))


def _described(tool: Tool) -> dict[str, Any]:
    function = {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    }
    return {"type": "function", "function": function}


def _arguments(written: str) -> Mapping[str, Any]:
    """A tool call's arguments; none if the model wrote something other than a JSON object."""
    try:
        arguments = json.loads(written or "{}")
    except ValueError:
        arguments = None
    if not isinstance(arguments, dict):
        log.warning("the model asked for a tool with unreadable arguments: %.80r", written)
        return {}
    return arguments


class FallbackChat:
    """Use a second model when the first is rate-limited or failing.

    * Groq's free-tier limits are per model, so a fallback doubles the daily quota.
    * Only before the first word: a reply is never stitched from two models.
    * Offline or bad-key errors are raised at once; another model can't fix them.
    """

    def __init__(self, primary: ChatModel, fallback: ChatModel) -> None:
        self._primary = primary
        self._fallback = fallback

    async def stream(
        self, messages: Sequence[Message], tools: Sequence[Tool] = ()
    ) -> AsyncGenerator[str | ToolCall, None]:
        produced = False
        try:
            async with aclosing(self._primary.stream(messages, tools)) as deltas:
                async for delta in deltas:
                    produced = True
                    yield delta
        except ServiceError as error:
            if produced or isinstance(error, ServiceUnreachable | AuthenticationError):
                raise
            log.warning("primary model failed (%s); using the fallback model", error)
        else:
            return
        async with aclosing(self._fallback.stream(messages, tools)) as deltas:
            async for delta in deltas:
                yield delta
