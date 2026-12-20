"""Ties the components together; one Workspace per running app/process."""
from __future__ import annotations

from dataclasses import dataclass, field

from .chunking import chunk_document
from .config import Settings
from .embeddings import BaseEmbedder, get_embedder
from .llm_provider import BaseProvider, get_provider
from .pdf_processor import PDFError, extract_pdf
from .rag_pipeline import RAGPipeline
from .retriever import Retriever
from .summarizer import Summarizer
from .vector_store import VectorStore


@dataclass
class ProcessResult:
    name: str
    status: str  # added | duplicate | rejected
    message: str
    warnings: list[str] = field(default_factory=list)
    pages: int = 0
    chunks: int = 0


class Workspace:
    def __init__(self, settings: Settings | None = None, embedder: BaseEmbedder | None = None,
                 provider: BaseProvider | None = None):
        self.settings = settings or Settings.from_env()
        self.embedder = embedder or get_embedder(self.settings.embedding_backend, self.settings.embedding_model)
        self.provider = provider or get_provider(self.settings)
        self.store = VectorStore(self.settings.vector_dir, self.embedder.name, self.embedder.dim)
        if self.store.needs_reembed:  # embedding backend changed since the index was built
            self.store.reembed(self.embedder)
        self.retriever = Retriever(self.store, self.embedder, self.settings.min_similarity)
        self.rag = RAGPipeline(self.retriever, self.provider, self.settings.top_k)
        self.summarizer = Summarizer(self.retriever, self.provider)

    def add_pdf(self, name: str, data: bytes) -> ProcessResult:
        try:
            doc = extract_pdf(name, data, self.settings.max_upload_mb)
        except PDFError as exc:
            return ProcessResult(name, "rejected", str(exc))
        if self.store.has_document(doc.doc_id):
            return ProcessResult(doc.name, "duplicate", f"'{doc.name}' is already in your library.")
        if doc.needs_ocr:
            return ProcessResult(doc.name, "rejected", doc.warnings[0], pages=doc.total_pages)
        chunks = chunk_document(doc, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            return ProcessResult(doc.name, "rejected", "No usable text chunks could be created.")
        vectors = self.embedder.encode([c.text for c in chunks])
        info = {"doc_id": doc.doc_id, "name": doc.name, "total_pages": doc.total_pages,
                "indexed_pages": len(doc.pages), "scanned_pages": doc.scanned_pages}
        self.store.add_document(info, chunks, vectors)
        return ProcessResult(doc.name, "added", f"Indexed {len(chunks)} chunks from {len(doc.pages)} pages.",
                             doc.warnings, doc.total_pages, len(chunks))

    def remove(self, doc_id: str) -> bool:
        return self.store.remove_document(doc_id)

    def documents(self) -> list[dict]:
        return sorted(self.store.documents.values(), key=lambda d: d["name"].lower())

    def doc_options(self) -> dict[str, str]:
        """doc_id -> display name"""
        return {d["doc_id"]: d["name"] for d in self.documents()}
