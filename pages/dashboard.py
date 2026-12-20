import streamlit as st

from src.ui import get_workspace, page_header

ws = get_workspace()
page_header("ResearchGPT", "Ask questions about your research papers and get answers with page-level citations.")
s = ws.store.stats()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Papers", s["documents"])
c2.metric("Indexed pages", s["pages"])
c3.metric("Text chunks", s["chunks"])
c4.metric("Answer mode", "LLM + RAG" if ws.provider.is_configured() else "Retrieval-only")

if ws.embedder.fallback_reason:
    st.warning(
        f"Using the lexical fallback embedder ({ws.embedder.fallback_reason}). Install `sentence-transformers` "
        "for semantic search."
    )
if not ws.provider.is_configured():
    st.warning(ws.provider.setup_message())

st.subheader("Get started")
if s["documents"] == 0:
    st.info("Your library is empty. Upload PDFs to begin.")
cols = st.columns(3)
cols[0].page_link("pages/upload.py", label="1. Upload papers", icon=":material/upload_file:")
cols[1].page_link("pages/chat.py", label="2. Chat with papers", icon=":material/chat:")
cols[2].page_link("pages/summarizer.py", label="3. Summarize a paper", icon=":material/summarize:")
cols = st.columns(3)
cols[0].page_link("pages/library.py", label="My Research Library", icon=":material/library_books:")
cols[1].page_link("pages/compare.py", label="Compare papers", icon=":material/compare:")
cols[2].page_link("pages/insights.py", label="Research insights", icon=":material/insights:")

if ws.documents():
    st.subheader("Your library")
    st.dataframe(
        [{"Paper": d["name"], "Pages": d["total_pages"], "Chunks": d["chunks"], "Added (UTC)": d["added"]}
         for d in ws.documents()],
        use_container_width=True, hide_index=True,
    )
st.caption(f"Chat messages this session: {len(st.session_state.get('chat', []))}")
