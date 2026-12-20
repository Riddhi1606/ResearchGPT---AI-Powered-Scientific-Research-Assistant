"""Persistent FAISS vector store with chunk + document metadata.

Layout inside `vector_dir`: index.faiss, vectors.npy, chunks.json, documents.json, meta.json.
Raw vectors are kept so the FAISS index can be rebuilt after removing a document
without re-running the embedding model.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from .chunking import Chunk


def _atomic_write(path: Path, writer) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


class VectorStore:
    def __init__(self, vector_dir: Path, embedder_name: str, dim: int):
        self.dir = Path(vector_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.embedder_name = embedder_name
        self.dim = dim
        self.chunks: list[dict] = []
        self.documents: dict[str, dict] = {}
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.index = faiss.IndexFlatIP(dim)
        self.needs_reembed = False
        self._load()

    # ---------- persistence ----------
    def _load(self) -> None:
        meta_p = self.dir / "meta.json"
        if not meta_p.exists():
            return
        try:
            meta = json.loads(meta_p.read_text())
            chunks = json.loads((self.dir / "chunks.json").read_text())
            docs = json.loads((self.dir / "documents.json").read_text())
            vecs = np.load(self.dir / "vectors.npy")
        except Exception:
            return  # corrupt store -> start empty rather than crash
        self.chunks, self.documents = chunks, docs
        if meta.get("embedder") != self.embedder_name or meta.get("dim") != self.dim:
            self.needs_reembed = bool(chunks)
            self.vectors = np.zeros((0, self.dim), dtype=np.float32)
            return
        self.vectors = vecs.astype(np.float32)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self.index = faiss.IndexFlatIP(self.dim)
        if len(self.vectors):
            self.index.add(self.vectors)

    def save(self) -> None:
        d = self.dir
        _atomic_write(d / "chunks.json", lambda p: Path(p).write_text(json.dumps(self.chunks)))
        _atomic_write(d / "documents.json", lambda p: Path(p).write_text(json.dumps(self.documents, indent=1)))
        _atomic_write(d / "vectors.npy", lambda p: np.save(open(p, "wb"), self.vectors))
        _atomic_write(d / "index.faiss", lambda p: faiss.write_index(self.index, p))
        _atomic_write(
            d / "meta.json",
            lambda p: Path(p).write_text(json.dumps({"embedder": self.embedder_name, "dim": self.dim})),
        )

    # ---------- mutation ----------
    def has_document(self, doc_id: str) -> bool:
        return doc_id in self.documents

    def add_document(self, info: dict, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks/vectors length mismatch")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"vector dim {vectors.shape[1]} != store dim {self.dim}")
        info = dict(info, chunks=len(chunks), added=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.documents[info["doc_id"]] = info
        self.chunks.extend(c.to_dict() for c in chunks)
        self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])
        self.index.add(vectors.astype(np.float32))
        self.save()

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), dtype=np.float32)
        del self.documents[doc_id]
        self._rebuild_index()
        self.save()
        return True

    def clear(self) -> None:
        self.chunks, self.documents = [], {}
        self.vectors = np.zeros((0, self.dim), dtype=np.float32)
        self._rebuild_index()
        self.save()

    def reembed(self, embedder, batch: int = 64) -> None:
        """Recompute all vectors with a (new) embedder from the stored chunk text."""
        self.embedder_name, self.dim = embedder.name, embedder.dim
        texts = [c["text"] for c in self.chunks]
        parts = [embedder.encode(texts[i : i + batch]) for i in range(0, len(texts), batch)]
        self.vectors = np.vstack(parts).astype(np.float32) if parts else np.zeros((0, self.dim), np.float32)
        self._rebuild_index()
        self.needs_reembed = False
        self.save()

    # ---------- query ----------
    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vec: np.ndarray, k: int, doc_ids: set[str] | None = None) -> list[tuple[dict, float]]:
        if not self.chunks or k <= 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        fetch = len(self.chunks) if doc_ids else min(k, len(self.chunks))
        scores, ids = self.index.search(q, fetch)
        out: list[tuple[dict, float]] = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = self.chunks[int(i)]
            if doc_ids and c["doc_id"] not in doc_ids:
                continue
            out.append((c, float(s)))
            if len(out) >= k:
                break
        return out

    def stats(self) -> dict:
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "pages": sum(d.get("indexed_pages", 0) for d in self.documents.values()),
        }
