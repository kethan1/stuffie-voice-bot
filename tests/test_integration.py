"""Real Piper voice + real HTTP client (against a mocked Groq) through the real pipeline.

Needs a downloaded voice, so it only runs when ``LUCY_TEST_VOICE`` points at one::

    LUCY_TEST_VOICE=voices/en_US-lessac-medium.onnx pytest tests/test_integration.py
"""

import json
import os
from pathlib import Path

import httpx
import pytest

from lucy.adapters.cloud import ChatModelSpec, StreamingChat, WhisperTranscriber
from lucy.adapters.openai_api import ApiClient
from lucy.adapters.piper_tts import PiperSpeech
from lucy.core.goose_voice import GooseVoice, pitch_ratio
from lucy.core.metrics import TurnTimer
from lucy.core.pipeline import TurnSettings
from lucy.core.speech import render
from tests.fakes import FakeSpeaker, make_pipeline, tone

VOICE = os.environ.get("LUCY_TEST_VOICE")
pytestmark = pytest.mark.skipif(not VOICE, reason="set LUCY_TEST_VOICE to a Piper .onnx voice")

REPLY = ["Honk! Geese fly in a V", " because it saves energy.", " Isn't that neat?"]


def groq(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/audio/transcriptions"):
        return httpx.Response(200, json={"text": "Why do geese fly in a V?", "segments": []})
    events = [{"choices": [{"delta": {"content": piece}}]} for piece in REPLY]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode())


async def test_full_turn_with_real_voice() -> None:
    assert VOICE is not None
    tts = PiperSpeech(Path(VOICE), threads=2)
    api = ApiClient("https://api.test/openai/v1", "sk", transport=httpx.MockTransport(groq))
    speaker = FakeSpeaker()
    pipeline = make_pipeline(
        stt=WhisperTranscriber(api, model="whisper-large-v3-turbo", language="en"),
        chat=StreamingChat(api, ChatModelSpec("openai/gpt-oss-20b")),
        tts=tts,
        speaker=speaker,
        settings=TurnSettings(),
    )
    timer = TurnTimer()
    try:
        await pipeline.respond(tone(1.0), timer)
    finally:
        await api.aclose()
        tts.close()
    speech = [clip for clip in speaker.played if any(clip.data)]  # without the pauses
    assert len(speech) == 3  # "Honk!" | the V sentence | "Isn't that neat?"
    assert all(clip.sample_rate == tts.sample_rate for clip in speaker.played)
    assert sum(clip.duration for clip in speech) > 2.0
    first_audio = timer.get("first_audio")
    assert first_audio is not None
    assert first_audio < 2.0


async def test_the_goose_voice_keeps_her_pace() -> None:
    """Piper speaks more slowly by what the goose voice then speeds it up by, so the same
    sentences take as long as in her plain voice (and the slowed voice shares the model).

    Within 6%: Piper's timing varies a little from one rendering to the next, and from one
    voice to another (the pace is measured for the voice Lucy ships with).
    """
    assert VOICE is not None
    sentences = [
        "Geese fly in a V shape because it saves energy on long trips.",
        "A group of geese on the ground is called a gaggle.",
        "Octopuses have three hearts and blue blood.",
        "What has keys but can not open a single door? A piano!",
        "Honey never spoils. Jars found in ancient tombs were still good to eat.",
        "I can't see myself, so tell me, what color are my feathers?",
    ]
    plain = PiperSpeech(Path(VOICE), threads=2)
    try:
        for strength in (0.4, 0.7, 1.0):
            goose = GooseVoice(plain.slowed(pitch_ratio(strength)), strength)
            usual = sum([(await render(plain, text)).duration for text in sentences])
            as_a_goose = sum([(await render(goose, text)).duration for text in sentences])
            assert as_a_goose == pytest.approx(usual, rel=0.06)
    finally:
        plain.close()
