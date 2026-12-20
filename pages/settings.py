import streamlit as st

from src.llm_provider import LLMError
from src.ui import get_workspace, page_header

ws = get_workspace()
s = ws.settings
page_header("Settings / About", "Configuration is read from environment variables (.env locally, secrets on the host).")

st.subheader("Status")
c1, c2 = st.columns(2)
c1.metric("Embedding backend", ws.embedder.name)
c2.metric("LLM provider", ws.provider.name if ws.provider.is_configured() else f"{s.llm_provider} (not configured)")
if ws.embedder.fallback_reason:
    st.warning(f"Sentence Transformers unavailable, using lexical fallback: {ws.embedder.fallback_reason}")
st.write("API key present:", "yes" if s.groq_api_key else "no", "(the key is never displayed)")
if not ws.provider.is_configured():
    st.info(ws.provider.setup_message())

st.subheader("Active parameters")
st.dataframe(
    [{"Setting": k, "Value": str(v)} for k, v in {
        "CHUNK_SIZE (chars)": s.chunk_size, "CHUNK_OVERLAP (chars)": s.chunk_overlap, "TOP_K": s.top_k,
        "Similarity threshold": ws.retriever.min_similarity, "EMBEDDING_BACKEND": s.embedding_backend,
        "EMBEDDING_MODEL": s.embedding_model, "LLM_PROVIDER": s.llm_provider, "GROQ_MODEL": s.groq_model,
        "OLLAMA_URL": s.ollama_url, "OLLAMA_MODEL": s.ollama_model, "MAX_UPLOAD_MB": s.max_upload_mb, "WORKSPACE_MODE": s.workspace_mode,
        "Vector store dir": s.vector_dir}.items()],
    hide_index=True, use_container_width=True)
st.caption("Change these in your .env file (or host secrets) and restart the app.")

st.subheader("Actions")
a, b = st.columns(2)
if a.button("Test LLM connection"):
    if not ws.provider.is_configured():
        st.error(ws.provider.setup_message())
    else:
        try:
            with st.spinner("Calling provider..."):
                out = ws.provider.generate("Reply with the single word OK.", "ping", max_tokens=5)
            st.success(f"Provider responded: {out[:60]}")
        except LLMError as exc:
            st.error(str(exc))
if b.button("Rebuild vector index"):
    with st.spinner("Re-embedding all chunks..."):
        ws.store.reembed(ws.embedder)
    st.success(f"Rebuilt index with {len(ws.store)} chunks.")

st.subheader("About")
st.markdown(
    """
**ResearchGPT** answers questions about your PDFs using retrieval-augmented generation: it embeds text chunks,
retrieves the most similar passages with FAISS, and asks an LLM to answer *only* from those passages.
Citations are built from the retrieved chunks themselves (document, page, excerpt), never from model output.

**Known limitations**
- RAG reduces, but does not eliminate, hallucination. Always check the cited excerpts.
- Scanned/image-only PDFs need OCR first. Tables, equations and figures are not parsed.
- Similarity scores are raw cosine values, not probabilities.
- The lexical fallback embedder matches words, not meaning. Install `sentence-transformers` for semantic search.
- PDF exports use a Latin-1 font; other scripts are replaced with `?`.
"""
)
