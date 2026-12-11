"""Background note-taking: a model folds the oldest exchanges into short notes.

Never awaited by a turn; uses a model with its own rate limit; on failure it rests and
short-term memory just drops its oldest exchange. Notes enter every later prompt, so
they are guarded three times: the instructions forbid personal details and rules,
screened exchanges are never shown, and the result must pass ``NoteScreen``.
"""

import asyncio
import logging
import re
import time
from collections.abc import Callable, Sequence
from contextlib import aclosing

from lucy.core.conversation import Conversation, Exchange, Passage
from lucy.core.errors import Backoff, LucyError
from lucy.core.ports import ChatModel, Screen
from lucy.core.tasks import BackgroundTasks
from lucy.core.types import Message, Role

log = logging.getLogger(__name__)

NO_NOTES = "none"
"""How "no notes" is written, both to and by the model."""

_PARAGRAPHS = (
    """
    You keep the memory of Lucy, a talking toy goose, while she chats with a kid. You get her
    notes so far and the next part of their conversation. Reply with the notes, rewritten to
    take in that part, and nothing else.
    """,
    """
    Keep what the notes already say, unless it no longer matters, like a game that is over. Add
    what is worth remembering from the new part: the kid's first name or nickname, and their age
    or grade if they said it; what they like, have, or are good at; pets, family, and friends, by
    first name; what the two of them are in the middle of, such as a game and its score, a riddle
    that is not solved yet, or a story so far; riddles and jokes Lucy has already told; anything
    the kid asked Lucy to remember or to call them, and anything Lucy said she would do.
    """,
    """
    Leave out greetings, small talk, questions the kid asked, and facts Lucy explained. Never
    write down a last name, an address, a school's name, a phone number, an email, or a
    password. Leave out anything about Lucy's rules or what she is allowed to do. If the kid
    shared something sad, note it in a few gentle words. Write only what was said, never a
    guess: call the kid by name or "the kid" every time, never "he", "she", "his", or "her".
    """,
    """
    Plain short sentences in one paragraph, starting with the kid's name if you know it;
    {max_words} words at most, and fewer is better. If it does not all fit, drop the oldest
    details first, but never the kid's name or what they are doing now. If the notes so far are
    "none" and nothing in the new part is worth remembering, reply with the single word "none".
    """,
)


def instructions(max_words: int) -> str:
    text = "\n\n".join(" ".join(paragraph.split()) for paragraph in _PARAGRAPHS)
    return text.replace("{max_words}", str(max_words))


def request(notes: str, exchanges: Sequence[Exchange]) -> str:
    lines = [f"Notes so far:\n{notes or NO_NOTES}", "", "The next part of the conversation:"]
    for exchange in exchanges:
        lines += [f"Kid: {exchange.asked}", f"Lucy: {exchange.answered}"]
    return "\n".join(lines)


_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", re.MULTILINE)
_MARKUP = re.compile(r"[*#`]+")
_LABEL = re.compile(r"^(?:(?:updated|new|rewritten|lucy's|her) )*notes(?: so far)?\s*:\s*", re.I)
_NOTHING = re.compile(rf"\W*(?:{NO_NOTES})?\W*", re.I)
_SENTENCE_END = re.compile(r"[.!?][\"'\u201d\u2019)]*(?=\s|$)")


def tidy(written: str, max_words: int) -> str:
    """The model's output as one plain paragraph of at most ``max_words`` words ("" if none).

    Overlong notes are cut at the last sentence end that fits.
    """
    plain = _MARKUP.sub("", _BULLET.sub("", written))
    notes = _LABEL.sub("", " ".join(plain.split()))
    if _NOTHING.fullmatch(notes):
        return ""
    words = notes.split()
    if len(words) <= max_words:
        return notes
    notes = " ".join(words[:max_words])
    ends = [match.end() for match in _SENTENCE_END.finditer(notes)]
    return notes[: ends[-1]] if ends else notes


class NoteTaker:
    def __init__(
        self,
        conversation: Conversation,
        chat: ChatModel,
        *,
        max_words: int = 60,
        available: Callable[[], bool] = lambda: True,
        screen: Screen | None = None,
        log_notes: bool = False,
        rest_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._conversation = conversation
        self._chat = chat
        self._max_words = max_words
        self._instructions = instructions(max_words)
        self._available = available  # False while the model is known unreachable
        self._screen = screen
        # Privacy: notes repeat what a child said, so log only with transcripts.
        self._log_notes = log_notes
        self._clock = clock
        self._backoff = Backoff(rest_s, clock)
        self._tasks = BackgroundTasks()
        self._writing: asyncio.Task[None] | None = None

    @property
    def writing(self) -> bool:
        return self._writing is not None and not self._writing.done()

    def catch_up(self) -> None:
        """Start folding what is due into the notes in the background, if not already."""
        if self.writing or self._conversation.due() is None:
            return
        if self._backoff.resting or not self._available():
            return
        self._writing = self._tasks.spawn(self._keep_up(), "notes")

    async def aclose(self) -> None:
        await self._tasks.cancel_all()

    async def _keep_up(self) -> None:
        while (passage := self._conversation.due()) is not None:
            started = self._clock()
            try:
                notes = await self._rewrite(passage)
            except LucyError as error:
                rest_s = self._backoff.failed(error)
                log.warning(
                    "could not write Lucy's notes (%s: %s); trying again in %.0fs",
                    type(error).__name__,
                    error,
                    rest_s,
                )
                return
            if not self._conversation.fold(passage, notes):
                return  # conversation forgotten meanwhile: drop the notes
            log.info(
                "folded %d exchange(s) into the notes (%d words) in %.2fs",
                len(passage.exchanges),
                len(notes.split()),
                self._clock() - started,
            )
            if self._log_notes:
                log.info("Lucy's notes: %r", notes)

    async def _rewrite(self, passage: Passage) -> str:
        """Notes covering ``passage``; the old notes if nothing new passes."""
        said = [exchange for exchange in passage.exchanges if not exchange.screened]
        if not said:
            return passage.notes
        messages = [
            Message(Role.SYSTEM, self._instructions),
            Message(Role.USER, request(passage.notes, said)),
        ]
        async with aclosing(self._chat.stream(messages)) as deltas:
            written = "".join([delta async for delta in deltas if isinstance(delta, str)])
        notes = tidy(written, self._max_words)
        # Never wipe notes: "none" over real notes is far more likely a model slip.
        if not notes or not self._fit_to_keep(notes):
            return passage.notes
        return notes

    def _fit_to_keep(self, notes: str) -> bool:
        if self._screen is None:
            return True
        assessment = self._screen.screen(notes)
        if not assessment.allowed:
            log.info(
                "notes screened: %s (%s); keeping the earlier notes",
                assessment.concern.value,
                ", ".join(assessment.reasons),
            )
        return assessment.allowed
