"""Shared Streamlit helpers."""
from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import streamlit as st

from .citation import Citation
from .config import Settings
from .embeddings import get_embedder
from .workspace import Workspace

CSS = """
<style>
.block-container {max-width: 1150px; padding-top: 2rem;}
h1, h2, h3 {font-family: Georgia, 'Times New Roman', serif; letter-spacing: -0.01em;}
div[data-testid="stMetric"] {background: rgba(120,130,160,0.08); border: 1px solid rgba(120,130,160,0.25);
  border-radius: 10px; padding: 0.6rem 0.9rem;}
.rg-badge {display:inline-block; padding:2px 10px; border-radius:12px; font-size:0.8rem;
  background:rgba(60,110,200,0.15); border:1px solid rgba(60,110,200,0.35);}
</style>
"""


@st.cache_resource(show_spinner="Loading embedding model...")
def _shared_embedder():
    s = Settings.from_env()
    return get_embedder(s.embedding_backend, s.embedding_model)


@st.cache_resource(show_spinner="Loading vector store...")
def _shared_workspace() -> Workspace:
    return Workspace(embedder=_shared_embedder())


def get_workspace() -> Workspace:
    """WORKSPACE_MODE=shared: one persistent library for the whole app (local use).
    WORKSPACE_MODE=session: a private, temporary library per browser session (public hosting)."""
    settings = Settings.from_env()
    if settings.workspace_mode == "session":
        if "_workspace" not in st.session_state:
            vdir = Path(tempfile.mkdtemp(prefix="researchgpt_"))
            st.session_state["_workspace"] = Workspace(dataclasses.replace(settings, vector_dir=vdir),
                                                       embedder=_shared_embedder())
        return st.session_state["_workspace"]
    return _shared_workspace()


def _clear_caches() -> None:
    _shared_workspace.clear()
    _shared_embedder.clear()


get_workspace.clear = _clear_caches  # type: ignore[attr-defined]


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def empty_state(message: str = "Your library is empty.") -> None:
    st.info(f"{message} Add papers on the **Upload Research Papers** page (or load the bundled sample papers there).")
    st.page_link("pages/upload.py", label="Go to Upload Research Papers", icon=":material/upload_file:")


def llm_banner(ws: Workspace) -> None:
    if not ws.provider.is_configured():
        st.warning(ws.provider.setup_message())


def render_citations(citations: list[Citation], key_prefix: str = "") -> None:
    if not citations:
        return
    st.markdown("**Sources**")
    for c in citations:
        tag = " | cited in answer" if c.cited else ""
        with st.expander(f"[{c.label}] {c.doc_name} - page {c.page}{tag}"):
            st.caption(
                f"Retrieval similarity {c.score:.2f} ({c.relevance}). This is a cosine similarity score "
                "between the question and the passage, not a probability that the answer is correct."
            )
            st.write(c.excerpt)
