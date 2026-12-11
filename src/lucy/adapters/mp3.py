"""MP3 to Lucy's PCM; miniaudio decodes and resamples in C."""

import miniaudio

from lucy.core.audio import Pcm
from lucy.core.errors import ServiceError


def decode_mp3(data: bytes, sample_rate: int) -> Pcm:
    """``data`` as mono PCM at ``sample_rate``. Blocks while it decodes: call it from a thread."""
    try:
        sound = miniaudio.decode(
            data,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=sample_rate,
        )
    except miniaudio.MiniaudioError as error:
        raise ServiceError(f"the song is not an MP3 that can be played: {error}") from error
    if not len(sound.samples):
        raise ServiceError("the song has no sound in it")
    return Pcm(sound.samples.tobytes(), sample_rate)
