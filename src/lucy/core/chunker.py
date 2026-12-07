"""Split a streaming LLM reply into speakable chunks.

Chunks end at sentence boundaries (whole sentences get natural intonation); optionally
the first may end at a clause; overlong runs are force-split. A boundary is confirmed
only once the next character arrives, so "3.14" and "Dr. Seuss" stay whole, and runs of
single letters ("S. H. I. T.") stay in one chunk so the reply screen sees the word.
"""

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"""[.!?…]+["')\]]*(?=\s)|\n\s*\n""")
_CLAUSE_END = re.compile(r"""(?:[,;:]|\s[-\u2013\u2014])(?=\s)""")
# A single letter just before a sentence end: "in a V." or the "S" of "S. H. I. T."
_SINGLE_LETTER = re.compile(r"(?:^|[^\w'])[A-Za-z]$")
_ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "etc", "e.g", "i.e", "mt", "no"}
)


@dataclass(frozen=True, slots=True)
class Chunk:
    text: str
    ends_sentence: bool


class SentenceChunker:
    def __init__(self, *, first_clause_min_words: int = 0, max_words: int = 30) -> None:
        self._first_clause_min_words = first_clause_min_words
        self._max_words = max_words
        self._buffer = ""
        self._emitted = 0

    def feed(self, delta: str) -> list[Chunk]:
        self._buffer += delta
        chunks: list[Chunk] = []
        while (chunk := self._next_chunk()) is not None:
            chunks.append(chunk)
        return chunks

    def flush(self) -> list[Chunk]:
        text, self._buffer = self._buffer.strip(), ""
        if not text:
            return []
        self._emitted += 1
        return [Chunk(text, ends_sentence=True)]

    def _next_chunk(self) -> Chunk | None:
        cut = self._sentence_cut()
        ends_sentence = cut is not None
        if cut is None and self._emitted == 0 and self._first_clause_min_words > 0:
            cut = self._clause_cut(self._first_clause_min_words)
        if cut is None and len(self._buffer.split()) > self._max_words:
            cut = self._clause_cut(1) or _word_cut(self._buffer, self._max_words)
        if cut is None:
            return None
        text, self._buffer = self._buffer[:cut].strip(), self._buffer[cut:].lstrip()
        if not text:  # the boundary was blank lines; look again
            return self._next_chunk()
        self._emitted += 1
        return Chunk(text, ends_sentence)

    def _sentence_cut(self) -> int | None:
        for match in _SENTENCE_END.finditer(self._buffer):
            if _is_abbreviation(self._buffer, match.start()):
                continue
            if _SINGLE_LETTER.search(self._buffer, 0, match.start()):
                following = self._buffer[match.end() :].lstrip()
                if len(following) < 2:
                    return None  # wait: another single letter may follow
                if following[0].isalpha() and not following[1].isalpha():
                    continue  # "S. H. ...": the run of letters goes on
            return match.end()
        return None

    def _clause_cut(self, min_words: int) -> int | None:
        for match in _CLAUSE_END.finditer(self._buffer):
            if len(self._buffer[: match.start()].split()) >= min_words:
                return match.end()
        return None


def _is_abbreviation(text: str, dot: int) -> bool:
    if text[dot] != ".":
        return False
    word = text[:dot].rsplit(maxsplit=1)[-1] if text[:dot].strip() else ""
    # Single letters are not abbreviations: "fly in a V. Then" ends a sentence.
    return word.lower().lstrip("(\"'") in _ABBREVIATIONS


def _word_cut(text: str, words: int) -> int:
    matches = list(re.finditer(r"\S+", text))
    return matches[words - 1].end()
