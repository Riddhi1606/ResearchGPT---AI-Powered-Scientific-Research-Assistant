"""Central configuration. Everything is read from environment variables (or .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
NO_EVIDENCE_MESSAGE = "I could not find sufficient evidence in the uploaded documents."

_SECRET_KEYS = ("GROQ_API_KEY", "LLM_PROVIDER", "GROQ_MODEL", "OLLAMA_URL", "OLLAMA_MODEL", "WORKSPACE_MODE",
                "EMBEDDING_BACKEND", "MAX_UPLOAD_MB")


def _load_streamlit_secrets() -> None:
    """On Streamlit Community Cloud, secrets live in st.secrets; mirror them into env."""
    try:
        import streamlit as st

        for key in _SECRET_KEYS:
            if key not in os.environ and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:  # no secrets file / not running under streamlit
        pass


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float | None) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity: float | None  # None -> use the embedder's own default
    embedding_backend: str  # auto | sentence-transformers | hashing
    embedding_model: str
    llm_provider: str  # groq | ollama | none
    groq_api_key: str
    groq_model: str
    ollama_url: str
    ollama_model: str
    max_upload_mb: int
    workspace_mode: str  # shared (one library for the whole app) | session (private library per browser session)
    data_dir: Path
    vector_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env", override=False)
        _load_streamlit_secrets()
        size = max(200, _int("CHUNK_SIZE", 1000))
        overlap = min(max(0, _int("CHUNK_OVERLAP", 150)), size // 2)
        return cls(
            chunk_size=size,
            chunk_overlap=overlap,
            top_k=max(1, _int("TOP_K", 5)),
            min_similarity=_float("MIN_SIMILARITY", None),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "auto").strip().lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            llm_provider=os.getenv("LLM_PROVIDER", "groq").strip().lower(),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            max_upload_mb=max(1, _int("MAX_UPLOAD_MB", 25)),
            workspace_mode=os.getenv("WORKSPACE_MODE", "shared").strip().lower(),
            data_dir=Path(os.getenv("RESEARCHGPT_DATA_DIR", ROOT / "data")),
            vector_dir=Path(os.getenv("RESEARCHGPT_VECTOR_DIR", ROOT / "vector_store")),
        )
