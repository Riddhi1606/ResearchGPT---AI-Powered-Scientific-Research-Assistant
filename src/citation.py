"""Citations are built ONLY from retrieved chunks, never from model output.
The model may reference sources as [S1], [S2]...; markers that do not correspond
to a retrieved chunk are removed and reported."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .retriever import RetrievedChunk

_MARKER = re.compile(r"\[S(\d+)\]")
_MULTI = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)+)\]")


@dataclass
class Citation:
    label: str  # "S1"
    doc_name: str
    page: int
    excerpt: str
    score: float
    cited: bool = False  # True if the answer text references this source

    @property
    def relevance(self) -> str:
        return relevance_band(self.score)

    def line(self) -> str:
        return f"[{self.label}] {self.doc_name}, p. {self.page}"


def relevance_band(score: float) -> str:
    """Coarse description of the raw cosine score; NOT a calibrated probability."""
    if score >= 0.60:
        return "very high similarity"
    if score >= 0.40:
        return "high similarity"
    if score >= 0.20:
        return "moderate similarity"
    return "low similarity"


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(label=f"S{i}", doc_name=c.doc_name, page=c.page, excerpt=c.text, score=c.score)
        for i, c in enumerate(chunks, start=1)
    ]


def normalize_markers(text: str) -> str:
    """Turn [S1, S2] into [S1][S2]."""
    return _MULTI.sub(lambda m: "".join(f"[{p.strip()}]" for p in m.group(1).split(",")), text)


def validate_markers(text: str, n_sources: int) -> tuple[str, set[int], set[int]]:
    """Return (text with invalid markers removed, valid numbers used, invalid numbers found)."""
    text = normalize_markers(text)
    valid, invalid = set(), set()

    def repl(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= n_sources:
            valid.add(n)
            return m.group(0)
        invalid.add(n)
        return ""

    return _MARKER.sub(repl, text), valid, invalid


def mark_cited(citations: list[Citation], used: set[int]) -> None:
    for i, c in enumerate(citations, start=1):
        c.cited = i in used
