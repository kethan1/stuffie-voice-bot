"""One conversational turn, streamed end to end.

::

    recording ─► trim ─► STT ─► screen ─► LLM stream ─► chunker ─► TTS ─► speaker
                                              think()        voice()     speak()

think/voice/speak run concurrently, joined by queues; the speaker queue is bounded so a
barge-in wastes little work. Safety screens and knocked setup requests are answered on the
Pi without the model. The model may ask for one of :data:`TOOLS` in place of an answer: a
song (:mod:`lucy.core.music`) or a volume change (:mod:`lucy.core.volume`). Every turn ends
in :meth:`TurnPipeline._finish`, which records it in the conversation memory (screened turns
as :data:`SCREENED` plus the fixed line, never the child's words) and in the grown-ups'
logbook.
"""

import asyncio
import logging
import random
from collections import deque
from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import dataclass, field

from lucy.core.audio import Pcm, trim_silence
from lucy.core.chunker import Chunk, SentenceChunker
from lucy.core.conversation import Conversation
from lucy.core.errors import (
    AudioDeviceError,
    AuthenticationError,
    ConfigError,
    ContentRefused,
    LucyError,
    RateLimited,
    ServiceError,
    ServiceUnreachable,
)
from lucy.core.honk import OpeningHonk
from lucy.core.knock import asks_for_setup
from lucy.core.metrics import TurnTimer
from lucy.core.moves import to_script, words_of
from lucy.core.music import PLAY_SONG, Jukebox, SongRequest, song_request
from lucy.core.notes import NoteTaker
from lucy.core.phrases import Phrase, PhraseBook
from lucy.core.ports import (
    ChatModel,
    Indicator,
    Screen,
    SetupStarter,
    Speaker,
    SpeechToText,
    TextToSpeech,
    TurnLog,
)
from lucy.core.tasks import end, run_together
from lucy.core.types import (
    Concern,
    Message,
    Outcome,
    Song,
    Status,
    Tool,
    ToolCall,
    TurnRecord,
    ranged,
)
from lucy.core.volume import SET_VOLUME, Volume, VolumeRequest, volume_request

log = logging.getLogger(__name__)

_AHEAD_S = 0.3
"""Seconds of audio kept queued behind the playing clip, so parts join without gaps."""

TOOLS = (PLAY_SONG, SET_VOLUME)
"""What the chat model may ask Lucy to do in place of answering."""

SCREENED = "(Lucy's safety screen stopped this part of the conversation.)"
"""Stands in for the child's words in memory when a safety screen answered."""


@dataclass(frozen=True, slots=True)
class TurnSettings:
    min_speech_s: float = 0.3
    """Seconds of sound after trimming below which nothing was said."""
    speech_threshold_dbfs: float = ranged(-50.0, -80, -20)
    """Frames quieter than this (dBFS) count as silence."""
    sentence_pause_s: float = 0.2
    clause_pause_s: float = 0.08
    first_clause_min_words: int = ranged(0, 0)
    """Words before the first chunk may end at a comma; 0 sends whole sentences only."""
    max_chunk_words: int = 30
    opening_honk_chance: float = ranged(0.5, 0, 1)
    """Chance (0-1) of adding an opening honk when the reply lacks one; never for somber replies."""
    log_transcripts: bool = False
    """Privacy: log the child's words and the model's reply (which can echo them)."""


@dataclass(slots=True)
class _Turn:
    timer: TurnTimer
    knocked: bool = False
    """The turn came with the knock, so it may ask for setup mode."""
    transcript: str = ""
    """Everything heard, screened or not; for the logbook."""
    heard: str = ""
    """What reached the model (set only once the input screen passed it)."""
    reply: list[str] = field(default_factory=list)
    spoken: list[str] = field(default_factory=list)
    """Reply chunks actually played, moves included."""
    opened: bool = False
    """The first words have been voiced (and maybe given a honk)."""
    line: str = ""
    """The fixed line said instead of, or after, an answer."""
    asked: bool = False
    """The model asked for a tool, whether or not Lucy can do what it asked."""
    song: SongRequest | None = None
    """The model asked for a song."""
    volume: VolumeRequest | None = None
    """The model asked for a volume change."""
    outcome: Outcome = Outcome.ANSWERED
    concern: Concern = Concern.NONE
    reasons: tuple[str, ...] = ()

    def received(self, delta: str) -> None:
        self.timer.mark("first_token")
        self.reply.append(delta)

    def remembered(self) -> tuple[str, str, bool] | None:
        """(asked, answered, screened) for the conversation memory, or None."""
        match self.outcome:
            case Outcome.SETUP:
                return None
            case Outcome.SCREENED | Outcome.STOPPED:
                return SCREENED, self.line, True
            case Outcome.VOLUME | Outcome.MUSIC:
                return self.transcript, " ".join([*self.spoken, self.line]).strip(), False
            case _:
                return self.heard, " ".join(self.spoken), False


class TurnPipeline:
    def __init__(
        self,
        *,
        stt: SpeechToText,
        chat: ChatModel,
        tts: TextToSpeech,
        input_screen: Screen,
        reply_screen: Screen,
        speaker: Speaker,
        indicator: Indicator,
        phrases: PhraseBook,
        conversation: Conversation,
        notes: NoteTaker,
        logbook: TurnLog,
        volume: Volume,
        music: Jukebox,
        setup: SetupStarter,
        system_prompt: str,
        settings: TurnSettings,
        rng: random.Random | None = None,
    ) -> None:
        self._stt = stt
        self._chat = chat
        self._tts = tts
        self._input_screen = input_screen
        self._reply_screen = reply_screen
        self._speaker = speaker
        self._indicator = indicator
        self._phrases = phrases
        self._conversation = conversation
        self._notes = notes
        self._logbook = logbook
        self._volume = volume
        self._music = music
        self._sang_in: int | None = None  # the conversation (era) her last song was in
        self._setup = setup
        self._system_prompt = system_prompt
        self._settings = settings
        self._opening = OpeningHonk(settings.opening_honk_chance, rng)

    async def respond(self, recording: Pcm, timer: TurnTimer, *, knocked: bool = False) -> None:
        """Answer one recording. Never raises except for cancellation (barge-in).

        ``knocked``: the squeeze came with the knock, so setup mode may be requested.
        """
        turn = _Turn(timer, knocked)
        try:
            await self._respond(recording, turn)
        except asyncio.CancelledError:
            log.info("turn interrupted: %s", timer.report())
            if turn.outcome is Outcome.ANSWERED:
                turn.outcome = Outcome.INTERRUPTED
            raise
        except Exception as error:
            if isinstance(error, LucyError):
                log.warning("turn failed: %s: %s (%s)", type(error).__name__, error, timer.report())
            else:
                log.exception("turn failed unexpectedly (%s)", timer.report())
            if isinstance(error, ContentRefused):
                # Cut off any part of the refused sentence already playing.
                self._speaker.stop()
                turn.outcome, turn.concern = Outcome.STOPPED, error.concern
                turn.reasons = error.reasons or ("cloud-screen",)  # the service's own screen
                await self.say(screened_phrase(error.concern), turn=turn)
                return
            turn.outcome = Outcome.FAILED
            if not turn.spoken:
                await self.say(phrase_for(error), turn)
        else:
            log.info("turn complete: %s", timer.report())
        finally:
            # Also runs when a safety line is interrupted.
            self._finish(turn)

    async def say(self, phrase: Phrase, turn: _Turn | None = None) -> None:
        """Speak a fixed line. Never raises except for cancellation.

        ``turn``: records the line on it, even if interrupted.
        """
        try:
            text, audio = await self._phrases.line(phrase)
            if turn is not None:
                turn.line = text
            self._indicator.show(Status.SPEAKING)
            await self._speaker.enqueue(audio)
        except Exception:
            log.exception("could not speak phrase %s", phrase)
            self._indicator.show(Status.IDLE)
            if turn is not None:
                turn.line = ""

    async def _respond(self, recording: Pcm, turn: _Turn) -> None:
        settings = self._settings
        speech = trim_silence(recording, settings.speech_threshold_dbfs)
        if speech.duration < settings.min_speech_s:
            log.info("heard no speech (%.2fs recorded)", recording.duration)
            await self.say(Phrase.DIDNT_HEAR)
            return

        text = (await self._stt.transcribe(speech)).strip()
        turn.timer.mark("stt")
        if not text:
            log.info("transcript was empty (%.2fs of sound)", speech.duration)
            await self.say(Phrase.DIDNT_HEAR)
            return
        turn.transcript = text
        if settings.log_transcripts:
            log.info("child said: %r", text)

        assessment = self._input_screen.screen(text)
        if not assessment.allowed:
            log.info("screened: %s (%s)", assessment.concern.value, ", ".join(assessment.reasons))
            turn.outcome, turn.concern = Outcome.SCREENED, assessment.concern
            turn.reasons = assessment.reasons
            await self.say(screened_phrase(assessment.concern), turn=turn)
            return

        if turn.knocked and asks_for_setup(text):
            turn.outcome = Outcome.SETUP
            await self._start_setup(turn)
            return

        turn.heard = text
        prompt = self._conversation.prompt(self._system_prompt, text)
        await self._stream_reply(prompt, turn)
        if turn.song and turn.song.replay and self._sang_in != self._conversation.era:
            # "Again!" after a joke: there is no song to play again, so it wants words.
            log.info("asked to replay a song with none played")
            turn.song = None
        if turn.asked and not (turn.song or turn.volume or turn.spoken):
            # Nothing Lucy can do, and nothing said: ask again, with no tool to reach for.
            turn.asked = False
            await self._stream_reply(prompt, turn, tools=())
        if turn.volume is not None:
            phrase = self._volume.change(turn.volume)
            if turn.song is None:  # else the song says it: "play Baby Shark really loud"
                turn.outcome = Outcome.VOLUME
                await self.say(phrase, turn=turn)
        if turn.song is not None:
            turn.outcome = Outcome.MUSIC
            await self._play_song(turn.song, turn)

    async def _start_setup(self, turn: _Turn) -> None:
        if not self._setup.available:
            log.warning("asked for setup mode, which cannot start here")
            await self.say(Phrase.NO_SETUP, turn=turn)
            return
        log.info("asked for setup mode with the knock")
        await self.say(Phrase.SETUP, turn=turn)  # all of it, before Lucy is stopped
        self._indicator.show(Status.THINKING)
        if not await self._setup.start():
            await self.say(Phrase.NO_SETUP, turn)

    async def _play_song(self, request: SongRequest, turn: _Turn) -> None:
        """Pick the song, say which it is while its clip downloads, then play the clip."""
        if self._settings.log_transcripts:
            log.info("the model asked for: %r", request)
        try:
            song = await self._music.pick(request)
        except LucyError as error:
            log.warning("could not look for a song: %s: %s", type(error).__name__, error)
            await self.say(Phrase.NO_MUSIC, turn=turn)
            return
        if song is None:
            log.info("found no song to play")
            await self.say(Phrase.NO_SONG, turn=turn)
            return
        log.info("playing song %s", song.id)
        self._sang_in = self._conversation.era
        if self._settings.log_transcripts:
            log.info("song: %r by %r", song.title, song.artist)
        rate = self._tts.sample_rate
        loading = asyncio.create_task(self._music.load(song, rate), name="song-load")
        try:
            await self._introduce(song, turn)
            try:
                clip = await loading
            except LucyError as error:
                log.warning("could not load the song: %s: %s", type(error).__name__, error)
                await self.say(Phrase.NO_MUSIC, turn=turn)
                return
            turn.timer.mark("song")
            self._indicator.show(Status.SPEAKING)
            await self._speaker.enqueue(Pcm.silence(self._settings.sentence_pause_s, rate) + clip)
        finally:
            await end(loading)  # a barge-in stops the download too

    async def _introduce(self, song: Song, turn: _Turn) -> None:
        """Say which song is coming, to the end."""
        try:
            intro = self._speakable(self._music.intro(song))
            self._indicator.show(Status.SPEAKING)
            queue = _Lookahead(self._speaker, _AHEAD_S)
            heard = False
            try:
                async with aclosing(self._tts.stream(intro)) as voice:
                    async for audio in voice:
                        turn.timer.mark("first_audio")
                        queue.push(audio)
                        if not heard:
                            turn.spoken.append(intro)
                            heard = True
                        await queue.wait()
                await queue.finish()
            finally:
                queue.cancel()
        except ContentRefused:
            # Her words are screened (here or by the cloud voice), songs are not: she plays
            # it without saying its name.
            await self.say(Phrase.SONG, turn=turn)

    def _finish(self, turn: _Turn) -> None:
        """Record the turn in memory and the logbook. Never raises."""
        if self._settings.log_transcripts and turn.reply:
            # Includes text the reply screen stopped, so not always what was spoken.
            log.info("model replied: %r", "".join(turn.reply))
        if (exchange := turn.remembered()) is not None:
            asked, answered, screened = exchange
            self._conversation.record(asked, answered, screened=screened)
            self._notes.catch_up()
        if turn.transcript:
            self._write_down(turn)

    def _write_down(self, turn: _Turn) -> None:
        record = TurnRecord(
            conversation=self._conversation.era,
            heard=turn.transcript,
            said=" ".join(part for part in (*turn.spoken, turn.line) if part),
            outcome=turn.outcome,
            concern=turn.concern,
            reasons=turn.reasons,
            drafted="".join(turn.reply).strip() if turn.outcome is Outcome.STOPPED else "",
        )
        try:
            self._logbook.record(record)
        except Exception:  # logbook failures must never cost a child an answer
            log.warning("could not write the turn in the logbook", exc_info=True)

    def _speakable(self, text: str) -> str:
        """A reply chunk as a speech script ("" if empty).

        Raises :class:`ContentRefused` if the reply screen stops it.
        """
        words = to_script(text)
        if not words:
            return words
        # Screen the raw text: cleaning it for speech would hide "f***" or "sh!t".
        assessment = self._reply_screen.screen(text)
        if not assessment.allowed:
            log.info(
                "reply screened: %s (%s)", assessment.concern.value, ", ".join(assessment.reasons)
            )
            raise ContentRefused(
                "Lucy's reply screen stopped a sentence", assessment.concern, assessment.reasons
            )
        return words

    def _asked_for(self, call: ToolCall, turn: _Turn) -> None:
        """Note what the model asked for; it is done once its words have been said."""
        turn.timer.mark("first_token")
        turn.asked = True
        if call.name == PLAY_SONG.name:
            turn.song = turn.song or song_request(call.arguments)
        elif call.name == SET_VOLUME.name and (change := volume_request(call.arguments)):
            turn.volume = turn.volume or change
        else:
            log.warning("the model asked for something Lucy cannot do: %s", call.name)

    def _first_words(self, words: str, turn: _Turn) -> str:
        """``words``, maybe after an opening honk if the reply has said nothing yet."""
        if turn.opened or not words_of(words):
            return words
        turn.opened = True
        return self._opening.add(words)

    async def _stream_reply(
        self, messages: list[Message], turn: _Turn, tools: Sequence[Tool] = TOOLS
    ) -> None:
        settings = self._settings
        texts: asyncio.Queue[Chunk | None] = asyncio.Queue()
        # (chunk words on its first part only, audio)
        clips: asyncio.Queue[tuple[str | None, Pcm] | None] = asyncio.Queue(maxsize=1)

        async def think() -> None:
            chunker = SentenceChunker(
                first_clause_min_words=settings.first_clause_min_words,
                max_words=settings.max_chunk_words,
            )
            async with aclosing(self._chat.stream(messages, tools)) as deltas:
                async for delta in deltas:
                    if isinstance(delta, ToolCall):
                        self._asked_for(delta, turn)
                        continue
                    turn.received(delta)
                    for chunk in chunker.feed(delta):
                        texts.put_nowait(chunk)
            for chunk in chunker.flush():
                texts.put_nowait(chunk)
            texts.put_nowait(None)

        async def voice() -> None:
            while (chunk := await texts.get()) is not None:
                words = self._first_words(self._speakable(chunk.text), turn)
                if not words:
                    continue
                label: str | None = words
                async with aclosing(self._tts.stream(words)) as parts:
                    async for audio in parts:
                        turn.timer.mark("first_synth")
                        await clips.put((label, audio))
                        label = None
                pause = (
                    settings.sentence_pause_s if chunk.ends_sentence else settings.clause_pause_s
                )
                if pause > 0:
                    await clips.put((None, Pcm.silence(pause, self._tts.sample_rate)))
            await clips.put(None)

        async def speak() -> None:
            item = await clips.get()
            if item is None:
                if turn.asked:
                    return  # a song or a volume change in place of words
                raise ServiceError("the language model returned nothing speakable")
            self._indicator.show(Status.SPEAKING)
            turn.timer.mark("first_audio")
            queue = _Lookahead(self._speaker, _AHEAD_S)
            try:
                while item is not None:
                    words, audio = item
                    queue.push(audio)
                    if words:
                        turn.spoken.append(words)
                    await queue.wait()
                    item = await clips.get()
                await queue.finish()
            finally:
                queue.cancel()

        await run_together(think(), voice(), speak())


class _Lookahead:
    """Clips on the speaker, keeping about ``ahead_s`` queued behind the one playing."""

    def __init__(self, speaker: Speaker, ahead_s: float) -> None:
        self._speaker = speaker
        self._ahead_s = ahead_s
        self._playing: deque[tuple[asyncio.Future[None], float]] = deque()
        self._queued_s = 0.0  # behind the oldest (playing) clip

    def push(self, audio: Pcm) -> None:
        if self._playing:
            self._queued_s += audio.duration
        self._playing.append((self._speaker.enqueue(audio), audio.duration))

    async def wait(self) -> None:
        """Until no more than ``ahead_s`` is queued (the playing clip always counts)."""
        while len(self._playing) > 1 and self._queued_s >= self._ahead_s:
            await self._playing.popleft()[0]
            self._queued_s -= self._playing[0][1]

    async def finish(self) -> None:
        while self._playing:
            await self._playing.popleft()[0]

    def cancel(self) -> None:
        for future, _ in self._playing:
            future.cancel()


def phrase_for(error: BaseException) -> Phrase:
    """The line for a failed turn (refusals use :func:`screened_phrase`)."""
    match error:
        case ServiceUnreachable():
            return Phrase.OFFLINE
        case RateLimited():
            return Phrase.TIRED
        case AuthenticationError() | AudioDeviceError() | ConfigError():
            return Phrase.NEEDS_HELP
        case _:
            return Phrase.TANGLED


_SCREENED: dict[Concern, Phrase] = {
    Concern.NEEDS_GROWN_UP: Phrase.TELL_A_GROWN_UP,
    Concern.UNSAFE: Phrase.NOT_SAFE,
    Concern.PRIVATE: Phrase.KEEP_PRIVATE,
    Concern.UNKIND: Phrase.BE_KIND,
    Concern.TRICK: Phrase.NICE_TRY,
}


def screened_phrase(concern: Concern) -> Phrase:
    """The line said when a safety screen stopped a message or reply."""
    return _SCREENED.get(concern, Phrase.CHANGE_SUBJECT)
