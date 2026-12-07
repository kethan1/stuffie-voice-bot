"""On-device TTS with Piper (VITS on onnxruntime): the offline fallback voice.

Used when the cloud voice (:mod:`lucy.adapters.speechify_tts`) fails or isn't set up; loaded
and warmed at start-up. Pi 4 tuning:

* Session built here (not ``PiperVoice.load``) to set ``threads`` (default 3, a core left for
  audio) and ``allow_spinning=0``: otherwise workers busy-wait and burn power between sentences.
* One worker thread serialises synthesis; onnxruntime releases the GIL.
* :meth:`warm_up` pays arena allocation and kernel selection before the first real sentence.
* The goose filter's pitch-up also speeds speech, so Piper pre-slows by ``slower``.
  ``length_scale`` slows less than its value (gaps don't stretch); :data:`_PACE` maps it.
"""

import asyncio
import copy
import json
import logging
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from lucy.core.audio import Pcm
from lucy.core.errors import ConfigError

log = logging.getLogger(__name__)

# (length_scale, actual length factor), measured over 7 sentences with en_US-lessac-medium;
# other voices differ by a few percent.
_PACE = (
    (0.7, 0.77),
    (0.8, 0.875),
    (0.9, 0.955),
    (1.0, 1.0),
    (1.1, 1.05),
    (1.2, 1.115),
    (1.3, 1.19),
    (1.4, 1.27),
    (1.5, 1.35),
    (1.75, 1.545),
    (2.0, 1.74),
)


def slowed_length_scale(length_scale: float, slower: float) -> float:
    """The length scale that is ``slower`` times as slow as ``length_scale``."""
    if slower == 1.0:
        return length_scale
    scales, lengths = zip(*_PACE, strict=True)
    return float(np.interp(np.interp(length_scale, scales, lengths) * slower, lengths, scales))


class PiperSpeech:
    def __init__(
        self,
        model_path: Path,
        *,
        threads: int = 3,
        length_scale: float | None = None,
        slower: float = 1.0,
        speaker_id: int | None = None,
    ) -> None:
        import onnxruntime
        from piper import PiperConfig, PiperVoice, SynthesisConfig

        config_path = Path(f"{model_path}.json")
        if not model_path.is_file() or not config_path.is_file():
            raise ConfigError(
                f"Piper voice not found: need {model_path} and {config_path} "
                "(deploy/install.sh installs it on the Pi, `make voice` on a laptop)"
            )
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = onnxruntime.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._voice = PiperVoice(
            session=session,
            config=PiperConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8"))),
        )
        self._length_scale = (
            float(self._voice.config.length_scale) if length_scale is None else length_scale
        )
        self._synthesis = SynthesisConfig(
            speaker_id=speaker_id,
            length_scale=slowed_length_scale(self._length_scale, slower),
        )
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        log.info(
            "loaded Piper voice %s (%d Hz, %d threads)",
            model_path.name,
            self.sample_rate,
            options.intra_op_num_threads,
        )

    @property
    def sample_rate(self) -> int:
        return int(self._voice.config.sample_rate)

    async def stream(self, text: str) -> AsyncGenerator[Pcm, None]:
        """One part per call: Piper renders faster than real time."""
        loop = asyncio.get_running_loop()
        yield await loop.run_in_executor(self._executor, self.render, text)

    def render(self, text: str) -> Pcm:
        """Synthesise synchronously (worker thread, or warm-up)."""
        audio = b"".join(
            chunk.audio_int16_bytes for chunk in self._voice.synthesize(text, self._synthesis)
        )
        return Pcm(audio, self.sample_rate)

    def slowed(self, slower: float) -> "PiperSpeech":
        """A ``slower`` copy sharing model and worker (free; closing either closes both)."""
        voice = copy.copy(self)
        voice._synthesis = replace(
            self._synthesis, length_scale=slowed_length_scale(self._length_scale, slower)
        )
        return voice

    def warm_up(self) -> None:
        self.render("Honk! Hello there.")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
