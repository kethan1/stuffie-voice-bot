"""One conversational turn, streamed end to end.

::

    recording ─► trim ─► STT ─► screen ─► LLM stream ─► chunker ─► TTS ─► speaker
                                              think()        voice()     speak()

The three stages on the right run concurrently and are joined by queues, so
Lucy starts talking as soon as the first part of the first sentence has been
synthesised. The cloud voice streams each sentence, so its first audio plays
while the rest of the sentence is still arriving, the next sentence is
synthesised while this one plays, and the LLM is still writing. The queue to
the speaker is bounded, which keeps memory flat and limits wasted work when a
child interrupts.

Some turns never reach the model. A safety screen may answer instead
(:mod:`lucy.core.safety`). A child asking Lucy to talk louder or quieter
(:mod:`lucy.core.volume`) is answered on the Pi: the volume changes, and Lucy says so
at her new loudness. So is a grown-up asking for setup mode, which only counts in a turn
that came with the knock (:mod:`lucy.core.knock`): Lucy says so, and hands over.

Lucy is a goose, so she honks a lot. The prompt asks the model to, and when its reply does
not open with a honk, she adds one of her own to some replies (``opening_honk_chance``),
never to one that sounds sad or serious. The call is pre-rendered, so it plays the moment
the first sentence is ready, while the voice is still starting on the words.

A reply may also hold a move she was asked for, written as a stage direction (``*bob*``).
Each chunk becomes a script (:mod:`lucy.core.moves`): its words cleaned for speech, with
the moves she knows left among them for her voice to make. The script is what she
remembers saying, so she knows what she did.

However a turn ends, :meth:`TurnPipeline._finish` keeps it in two places:

* **Lucy's memory** (:mod:`lucy.core.conversation`): what she actually said, even if she
  was interrupted, so "why?" still works. When a safety screen answered, she remembers
  :data:`SCREENED` and the fixed line she said, never the child's words, so a follow-up
  such as "yes!" (to "Want a weird animal fact instead?") reaches a model that knows what
  she just said. When her short-term memory is full, her notes (:mod:`lucy.core.notes`)
  catch up in the background, so no reply ever waits for them.
* **Her logbook** (the ``TurnLog`` port; :mod:`lucy.adapters.logbook`), for every turn
  in which she heard words: what the child said as it was transcribed, what Lucy said out
  loud, and whether a safety screen stepped in. That is a record for the grown-ups who
  look after her. Lucy never reads it back, and it is written off the event loop.
"""

import asyncio
import logging
import random
import re
from collections import deque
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
from lucy.core.honk import starts_with_honk
from lucy.core.knock import asks_for_setup
from lucy.core.metrics import TurnTimer
from lucy.core.moves import to_script, words_of
from lucy.core.notes import NoteTaker
from lucy.core.phrases import Phrase, PhraseBook
from lucy.core.ports import (
    ChatModel,
    Indicator,
    Moderator,
    ReplyScreen,
    SetupStarter,
    Speaker,
    SpeechToText,
    TextToSpeech,
    TurnLog,
)
from lucy.core.tasks import run_together
from lucy.core.types import Concern, Message, Outcome, Status, TurnRecord
from lucy.core.volume import Volume, volume_request

log = logging.getLogger(__name__)

_AHEAD_S = 0.3
"""Keep at least this much audio queued behind the clip that is playing, so streamed parts
and sentences join without gaps even when the network hiccups."""

SCREENED = "(Lucy's safety screen stopped this part of the conversation.)"
"""What the conversation remembers a child saying when a safety screen answered for Lucy."""

_SOMBER = re.compile(
    r"\b(?:sorry|sad|sadly|died|dies|dead|death|hurt|hurts|pain|scared|afraid|sick|lonely|"
    r"cry|crying|upset|worried|bully|bullied|grown-?ups?|trust|safe|unsafe|danger|dangerous|"
    r"nurse|counselor|private|war|wars)\b",
    re.IGNORECASE,
)
"""Words in a reply's first sentence that make it no place for a playful honk."""


@dataclass(frozen=True, slots=True)
class TurnSettings:
    min_speech_s: float = 0.3
    """Less sound than this (after trimming silence) means nothing was said."""
    speech_threshold_dbfs: float = -50.0
    """Frames quieter than this count as silence."""
    sentence_pause_s: float = 0.2
    clause_pause_s: float = 0.08
    first_clause_min_words: int = 0
    """0 sends whole sentences only, which is what sounds natural. Above 0, the first chunk may
    end at a comma once it has this many words: a sooner first word from the on-device voice,
    at the cost of a seam in the first sentence."""
    max_chunk_words: int = 30
    opening_honk_chance: float = 0.5
    """How often Lucy opens a reply with a honk of her own, when the model's reply does not
    already start with one. Never for a reply that sounds sad or serious. 0 leaves honking
    to the model."""
    log_transcripts: bool = False
    """Privacy: what a child said and what the model replied (which can echo it) are kept out
    of the logs unless this is enabled."""


@dataclass(slots=True)
class _Turn:
    timer: TurnTimer
    knocked: bool = False
    """Whether the turn came with the knock, so it may ask for setup mode."""
    transcript: str = ""
    """What was heard, whether or not the input screen let it through. For the logbook."""
    heard: str = ""
    """What the child said, once the input screen has let it through to the model."""
    reply: list[str] = field(default_factory=list)
    """The model's reply as it streamed in."""
    spoken: list[str] = field(default_factory=list)
    """The parts of the reply Lucy has said out loud, with the moves she made among them."""
    opened: bool = False
    """Whether the reply's first words have been voiced (and maybe given a honk)."""
    line: str = ""
    """The fixed line Lucy said in place of an answer, or after one that went wrong."""
    outcome: Outcome = Outcome.ANSWERED
    concern: Concern = Concern.NONE
    """Why a safety screen stepped in, if one did, and which patterns matched."""
    reasons: tuple[str, ...] = ()

    def received(self, delta: str) -> None:
        """The next piece of the model's reply arrived."""
        self.timer.mark("first_token")
        self.reply.append(delta)

    def remembered(self) -> tuple[str, str, bool] | None:
        """What Lucy's memory keeps of this turn: (asked, answered, screened)."""
        match self.outcome:
            case Outcome.SETUP:
                return None
            case Outcome.SCREENED | Outcome.STOPPED:
                return SCREENED, self.line, True
            case Outcome.VOLUME:
                return self.transcript, self.line, False
            case _:
                return self.heard, " ".join(self.spoken), False


class TurnPipeline:
    def __init__(
        self,
        *,
        stt: SpeechToText,
        chat: ChatModel,
        tts: TextToSpeech,
        moderator: Moderator,
        reply_screen: ReplyScreen,
        speaker: Speaker,
        indicator: Indicator,
        phrases: PhraseBook,
        conversation: Conversation,
        notes: NoteTaker,
        logbook: TurnLog,
        volume: Volume,
        setup: SetupStarter,
        system_prompt: str,
        settings: TurnSettings,
        rng: random.Random | None = None,
    ) -> None:
        self._stt = stt
        self._chat = chat
        self._tts = tts
        self._moderator = moderator
        self._reply_screen = reply_screen
        self._speaker = speaker
        self._indicator = indicator
        self._phrases = phrases
        self._conversation = conversation
        self._notes = notes
        self._logbook = logbook
        self._volume = volume
        self._setup = setup
        self._system_prompt = system_prompt
        self._settings = settings
        self._rng = rng or random.Random()

    async def respond(self, recording: Pcm, timer: TurnTimer, *, knocked: bool = False) -> None:
        """Answer one recording. Never raises except for cancellation (barge-in).

        ``knocked``: the squeeze came with the knock (:mod:`lucy.core.knock`), so what was
        said may be a grown-up asking for setup mode.
        """
        turn = _Turn(timer, knocked)
        try:
            await self._answer(recording, turn)
        finally:
            # However the turn ended, an interruption half-way through a safety line included.
            self._finish(turn)

    async def say(self, phrase: Phrase, *, status: Status = Status.SPEAKING) -> None:
        """Speak one of Lucy's fixed lines. Never raises except for cancellation."""
        await self._say(phrase, status)

    async def _answer(self, recording: Pcm, turn: _Turn) -> None:
        """Answer, and if that goes wrong, say why. Raises only for cancellation."""
        try:
            await self._respond(recording, turn)
        except asyncio.CancelledError:
            log.info("turn interrupted: %s", turn.timer.report())
            if turn.outcome is Outcome.ANSWERED:
                turn.outcome = Outcome.INTERRUPTED
            raise
        except Exception as error:
            _log_failure(error, turn.timer)
            if isinstance(error, ContentRefused):
                # Not even part of a refused sentence should be heard: cut it off, move on.
                self._speaker.stop()
                turn.outcome, turn.concern = Outcome.STOPPED, error.concern
                turn.reasons = error.reasons or ("cloud-screen",)  # a service's own screen
                await self._say(screened_phrase(error.concern), turn=turn)
                return
            turn.outcome = Outcome.FAILED
            if not turn.spoken:
                await self._say(phrase_for(error), Status.ERROR, turn)
        else:
            log.info("turn complete: %s", turn.timer.report())

    async def _respond(self, recording: Pcm, turn: _Turn) -> None:
        settings = self._settings
        speech = trim_silence(recording, settings.speech_threshold_dbfs)
        if speech.duration < settings.min_speech_s:
            log.info("heard no speech (%.2fs recorded)", recording.duration)
            await self._say(Phrase.DIDNT_HEAR)
            return

        text = (await self._stt.transcribe(speech)).strip()
        turn.timer.mark("stt")
        if not text:
            log.info("transcript was empty (%.2fs of sound)", speech.duration)
            await self._say(Phrase.DIDNT_HEAR)
            return
        turn.transcript = text
        if settings.log_transcripts:
            log.info("child said: %r", text)

        assessment = await self._moderator.assess(text)
        if not assessment.allowed:
            log.info("screened: %s (%s)", assessment.concern.value, ", ".join(assessment.reasons))
            turn.outcome, turn.concern = Outcome.SCREENED, assessment.concern
            turn.reasons = assessment.reasons
            await self._say(screened_phrase(assessment.concern), turn=turn)
            return

        if turn.knocked and asks_for_setup(text):
            turn.outcome = Outcome.SETUP
            await self._start_setup(turn)
            return

        if (request := volume_request(text)) is not None:
            turn.outcome = Outcome.VOLUME
            phrase = self._volume.change(request)
            log.info("asked to be %s: volume now %+.0f dB", request.value, self._volume.db)
            await self._say(phrase, turn=turn)
            return

        turn.heard = text
        await self._stream_reply(self._conversation.prompt(self._system_prompt, text), turn)

    async def _start_setup(self, turn: _Turn) -> None:
        """A grown-up asked for setup mode with the knock: say so, then hand over to it."""
        if not self._setup.available:
            log.warning("asked for setup mode, which cannot start here")
            await self._say(Phrase.NO_SETUP, turn=turn)
            return
        log.info("asked for setup mode with the knock")
        await self._say(Phrase.SETUP, turn=turn)  # all of it, before Lucy is stopped
        self._indicator.show(Status.THINKING)
        if not await self._setup.start():
            await self._say(Phrase.NO_SETUP, Status.ERROR, turn)

    async def _say(
        self, phrase: Phrase, status: Status = Status.SPEAKING, turn: _Turn | None = None
    ) -> None:
        """Speak one of Lucy's fixed lines. Never raises except for cancellation.

        ``turn``: the turn it is said in, whose record then shows the line, even when the
        child interrupts it.
        """
        try:
            text, audio = await self._phrases.line(phrase)
            if turn is not None:
                turn.line = text
            self._indicator.show(status)
            await self._speaker.enqueue(audio)
        except Exception:
            # Nothing left to say it with: the indicator is the only way left to signal trouble.
            log.exception("could not speak phrase %s", phrase)
            self._indicator.show(Status.ERROR)
            if turn is not None:
                turn.line = ""

    def _finish(self, turn: _Turn) -> None:
        """Keep the turn in Lucy's memory and her logbook. Never raises."""
        if self._settings.log_transcripts and turn.reply:
            # The model's own words, as far as they got, including any the reply screen
            # stopped: not always what Lucy said out loud.
            log.info("model replied: %r", "".join(turn.reply))
        if (exchange := turn.remembered()) is not None:
            asked, answered, screened = exchange
            self._conversation.record(asked, answered, screened=screened)
            self._notes.catch_up()
        if turn.transcript:
            self._write_down(turn)

    def _write_down(self, turn: _Turn) -> None:
        stopped = turn.outcome is Outcome.STOPPED
        record = TurnRecord(
            conversation=self._conversation.era,
            heard=turn.transcript,
            said=" ".join(part for part in (*turn.spoken, turn.line) if part),
            outcome=turn.outcome,
            concern=turn.concern,
            reasons=turn.reasons,
            drafted="".join(turn.reply).strip() if stopped else "",
        )
        try:
            self._logbook.record(record)
        except Exception:  # a record that cannot be kept must never cost a child an answer
            log.warning("could not write the turn in the logbook", exc_info=True)

    def _speakable(self, text: str) -> str:
        """One chunk of the reply as a script for her voice: the words as Lucy will say
        them, and the moves she makes among them ("" if there is neither).

        Raises :class:`ContentRefused` if the reply screen stops them, which is handled like
        the cloud voice refusing a sentence: Lucy stops and says one of her fixed lines.
        """
        words = to_script(text)
        if not words:
            return words
        # The chunk as the model wrote it: cleaning it for speech would hide "f***" or "sh!t".
        assessment = self._reply_screen.screen(text)
        if not assessment.allowed:
            log.info(
                "reply screened: %s (%s)", assessment.concern.value, ", ".join(assessment.reasons)
            )
            raise ContentRefused(
                "Lucy's reply screen stopped a sentence", assessment.concern, assessment.reasons
            )
        return words

    def _with_opening_honk(self, words: str, turn: _Turn) -> str:
        """``words`` from the reply; the first of them sometimes get a honk of Lucy's own."""
        said = words_of(words)  # a move before her first words is not what she opens with
        if turn.opened or not said:
            return words
        turn.opened = True
        chance = self._settings.opening_honk_chance
        if chance <= 0 or starts_with_honk(said) or _SOMBER.search(said):
            return words
        if self._rng.random() >= chance:
            return words
        return ("Honk honk! " if self._rng.random() < 0.25 else "Honk! ") + words

    async def _stream_reply(self, messages: list[Message], turn: _Turn) -> None:
        settings = self._settings
        texts: asyncio.Queue[Chunk | None] = asyncio.Queue()
        # (the chunk's words, on its first part only; audio)
        clips: asyncio.Queue[tuple[str | None, Pcm] | None] = asyncio.Queue(maxsize=1)

        async def think() -> None:
            chunker = SentenceChunker(
                first_clause_min_words=settings.first_clause_min_words,
                max_words=settings.max_chunk_words,
            )
            async with aclosing(self._chat.stream(messages)) as deltas:
                async for delta in deltas:
                    turn.received(delta)
                    for chunk in chunker.feed(delta):
                        texts.put_nowait(chunk)
            for chunk in chunker.flush():
                texts.put_nowait(chunk)
            texts.put_nowait(None)

        async def voice() -> None:
            while (chunk := await texts.get()) is not None:
                words = self._with_opening_honk(self._speakable(chunk.text), turn)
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
                raise ServiceError("the language model returned nothing speakable")
            self._indicator.show(Status.SPEAKING)
            turn.timer.mark("first_audio")
            playing: deque[tuple[asyncio.Future[None], float]] = deque()
            queued_s = 0.0  # audio queued behind the oldest clip, which is (about to be) playing
            try:
                while item is not None:
                    words, audio = item
                    if playing:
                        queued_s += audio.duration
                    playing.append((self._speaker.enqueue(audio), audio.duration))
                    if words:
                        turn.spoken.append(words)
                    while len(playing) > 1 and queued_s >= _AHEAD_S:
                        await playing.popleft()[0]
                        queued_s -= playing[0][1]
                    item = await clips.get()
                while playing:
                    await playing.popleft()[0]
            finally:
                for future, _ in playing:
                    future.cancel()

        await run_together(think(), voice(), speak())


def _log_failure(error: Exception, timer: TurnTimer) -> None:
    if isinstance(error, LucyError):
        log.warning("turn failed: %s: %s (%s)", type(error).__name__, error, timer.report())
    else:
        log.exception("turn failed unexpectedly (%s)", timer.report())


def phrase_for(error: BaseException) -> Phrase:
    """What Lucy should say after a failed turn."""
    match error:
        case ServiceUnreachable():
            return Phrase.OFFLINE
        case RateLimited():
            return Phrase.TIRED
        case AuthenticationError() | AudioDeviceError() | ConfigError():
            return Phrase.NEEDS_HELP
        case ContentRefused():
            return screened_phrase(error.concern)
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
    """What Lucy says instead of answering, for a message or reply a safety screen stopped."""
    return _SCREENED.get(concern, Phrase.CHANGE_SUBJECT)
