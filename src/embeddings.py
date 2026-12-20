"""Embedding backends.

* SentenceTransformerEmbedder - the intended production backend.
* HashingEmbedder - a deterministic, dependency-free lexical embedding (signed feature
  hashing of stemmed unigrams/bigrams). It is a *lexical* method, not a semantic one:
  it is used automatically when sentence-transformers (or its model weights) are not
  available, and the UI always shows which backend is active.
"""
from __future__ import annotations

import re
import zlib
from abc import ABC, abstractmethod

import numpy as np

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers him his how i if in into is it its itself just me more most my no nor not
    of off on once only or other our out over own same she should so some such than that the their
    them then there these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your paper study using used use based""".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def stem(tok: str) -> str:
    for suf in ("ingly", "edly", "ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class EmbedderUnavailable(RuntimeError):
    pass


class BaseEmbedder(ABC):
    name: str
    dim: int
    default_min_similarity: float
    lexical: bool = False  # True -> retriever also applies an IDF-weighted term-coverage gate
    fallback_reason: str = ""

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised float32 array of shape (len(texts), dim)."""


class HashingEmbedder(BaseEmbedder):
    name = "hashing-lexical-v1"
    default_min_similarity = 0.05
    lexical = True

    def __init__(self, dim: int = 4096):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = [(t, 1.0) for t in toks] + [(f"{a}_{b}", 0.6) for a, b in zip(toks, toks[1:])]
        for feat, w in feats:
            h = zlib.crc32(feat.encode("utf-8"))
            sign = 1.0 if (h >> 31) & 1 else -1.0
            v[h % self.dim] += sign * w
        # sublinear scaling dampens very frequent terms
        v = np.sign(v) * np.log1p(np.abs(v))
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):
    default_min_similarity = 0.30

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise EmbedderUnavailable(f"sentence-transformers is not installed ({exc})") from exc
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbedderUnavailable(f"could not load model '{model_name}' ({exc})") from exc
        self.name = f"st:{model_name}"
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        arr = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
        return np.asarray(arr, dtype=np.float32)


def get_embedder(backend: str = "auto", model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> BaseEmbedder:
    backend = (backend or "auto").lower()
    if backend == "hashing":
        return HashingEmbedder()
    if backend in ("auto", "sentence-transformers"):
        try:
            return SentenceTransformerEmbedder(model_name)
        except EmbedderUnavailable as exc:
            if backend == "sentence-transformers":
                raise
            emb = HashingEmbedder()
            emb.fallback_reason = str(exc)
            return emb
    raise ValueError(f"Unknown EMBEDDING_BACKEND '{backend}' (use auto, sentence-transformers or hashing)")
