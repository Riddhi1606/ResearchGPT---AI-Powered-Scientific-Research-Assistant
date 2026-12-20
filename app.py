"""ResearchGPT entry point: `streamlit run app.py`."""
import streamlit as st

st.set_page_config(page_title="ResearchGPT", page_icon=":material/biotech:", layout="wide")

from src.ui import get_workspace  # noqa: E402

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/upload.py", title="Upload Research Papers", icon=":material/upload_file:"),
    st.Page("pages/library.py", title="My Research Library", icon=":material/library_books:"),
    st.Page("pages/chat.py", title="Chat with Papers", icon=":material/chat:"),
    st.Page("pages/summarizer.py", title="Paper Summarizer", icon=":material/summarize:"),
    st.Page("pages/compare.py", title="Compare Research Papers", icon=":material/compare:"),
    st.Page("pages/insights.py", title="Research Insights", icon=":material/insights:"),
    st.Page("pages/settings.py", title="Settings / About", icon=":material/settings:"),
]
nav = st.navigation(pages)

ws = get_workspace()
with st.sidebar:
    st.markdown("### ResearchGPT")
    st.caption("AI-powered scientific research assistant")
    s = ws.store.stats()
    st.caption(f"Library: {s['documents']} papers | {s['chunks']} chunks")
    st.caption(f"Embeddings: `{ws.embedder.name}`")
    st.caption("LLM: " + (f"`{ws.provider.name}`" if ws.provider.is_configured() else "none (retrieval-only mode)"))

nav.run()
