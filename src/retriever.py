"""Top-k retrieval with similarity filtering."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .embeddings import BaseEmbedder, tokenize
from .vector_store import VectorStore


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    page: int
    index: int
    text: str
    score: float  # cosine similarity of query and chunk embeddings (NOT a probability)


def _to_rc(c: dict, s: float) -> RetrievedChunk:
    return RetrievedChunk(c["chunk_id"], c["doc_id"], c["doc_name"], c["page"], c["index"], c["text"], s)


class Retriever:
    COVERAGE_GATE = 0.4  # only used for lexical embedders

    def __init__(self, store: VectorStore, embedder: BaseEmbedder, min_similarity: float | None = None):
        self.store, self.embedder = store, embedder
        self.min_similarity = embedder.default_min_similarity if min_similarity is None else min_similarity
        self._df: dict[str, int] = {}
        self._df_size = -1

    def _doc_freq(self) -> dict[str, int]:
        if self._df_size != len(self.store.chunks):
            df: dict[str, int] = {}
            for c in self.store.chunks:
                for tok in set(tokenize(c["text"])):
                    df[tok] = df.get(tok, 0) + 1
            self._df, self._df_size = df, len(self.store.chunks)
        return self._df

    def coverage(self, query: str, text: str) -> float:
        """IDF-weighted fraction of the query's informative terms that occur in `text`.
        Terms absent from the whole corpus count as unmatched (they carry the highest weight)."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        df, n = self._doc_freq(), max(1, len(self.store.chunks))
        idf = {t: math.log((n + 1) / (df.get(t, 0) + 0.5)) for t in q}
        present = set(tokenize(text))
        total = sum(idf.values())
        return sum(w for t, w in idf.items() if t in present) / total if total > 0 else 0.0

    def search(
        self, query: str, top_k: int = 5, doc_ids: set[str] | None = None, min_similarity: float | None = None,
        use_gate: bool = True,
    ) -> list[RetrievedChunk]:
        if not query.strip() or len(self.store) == 0:
            return []
        floor = self.min_similarity if min_similarity is None else min_similarity
        qv = self.embedder.encode([query])[0]
        gate = use_gate and self.embedder.lexical
        hits = self.store.search(qv, top_k * 3 if gate else top_k, doc_ids)
        out = [_to_rc(c, s) for c, s in hits if s >= floor]
        if gate:
            out = [r for r in out if self.coverage(query, r.text) >= self.COVERAGE_GATE]
        return out[:top_k]

    def multi_search(
        self, queries: list[str], per_query_k: int, doc_ids: set[str] | None = None, floor_factor: float = 0.5
    ) -> list[RetrievedChunk]:
        """Union of several queries, de-duplicated (best score kept), in reading order."""
        best: dict[str, RetrievedChunk] = {}
        floor = self.min_similarity * floor_factor
        for q in queries:
            for rc in self.search(q, per_query_k, doc_ids, min_similarity=floor, use_gate=False):
                if rc.chunk_id not in best or rc.score > best[rc.chunk_id].score:
                    best[rc.chunk_id] = rc
        return sorted(best.values(), key=lambda r: (r.doc_name, r.page, r.index))
