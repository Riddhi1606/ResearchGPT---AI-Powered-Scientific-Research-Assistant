"""Sentence-aware chunking. Chunks never cross page or document boundaries,
so every chunk maps to exactly one (document, page) pair."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .pdf_processor import ExtractedDocument

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[“\"'])|\n{2,}")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    page: int
    index: int  # running index inside the document
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split_long(sentence: str, size: int) -> list[str]:
    words, parts, cur = sentence.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > size:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    return parts


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size // 2))
    sentences: list[str] = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if not s:
            continue
        sentences.extend(_split_long(s, chunk_size) if len(s) > chunk_size else [s])

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sentences:
        add = len(s) + (1 if cur else 0)
        if cur and cur_len + add > chunk_size:
            chunks.append(" ".join(cur))
            # carry trailing sentences as overlap
            carry: list[str] = []
            total = 0
            for prev in reversed(cur):
                if total + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                total += len(prev) + 1
            cur, cur_len = carry, sum(len(x) + 1 for x in carry)
            add = len(s) + (1 if cur else 0)
        cur.append(s)
        cur_len += add
    if cur:
        tail = " ".join(cur)
        # avoid a tail that is only overlap already contained in the previous chunk
        if not chunks or tail not in chunks[-1]:
            chunks.append(tail)
    return chunks


def chunk_document(doc: ExtractedDocument, chunk_size: int = 1000, overlap: int = 150) -> list[Chunk]:
    out: list[Chunk] = []
    idx = 0
    for page in doc.pages:
        for piece in split_text(page.text, chunk_size, overlap):
            out.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-p{page.page}-c{idx}",
                    doc_id=doc.doc_id,
                    doc_name=doc.name,
                    page=page.page,
                    index=idx,
                    text=piece,
                )
            )
            idx += 1
    return out
