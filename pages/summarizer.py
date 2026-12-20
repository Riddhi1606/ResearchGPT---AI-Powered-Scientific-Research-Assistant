import streamlit as st

from src.summarizer import TASKS, to_pdf_bytes, to_text
from src.ui import empty_state, get_workspace, llm_banner, page_header, render_citations

ws = get_workspace()
page_header("Paper Summarizer", "Summaries, key findings, methodology and limitations from a single paper.")
docs = ws.doc_options()
if not docs:
    empty_state()
    st.stop()
llm_banner(ws)

doc_id = st.selectbox("Paper", list(docs), format_func=docs.get)
task = st.selectbox("What do you need?", list(TASKS), format_func=lambda k: TASKS[k]["title"])
if st.button("Generate", type="primary"):
    with st.spinner("Retrieving passages and generating..."):
        st.session_state["sum_result"] = ws.summarizer.run_task(task, doc_id)

r = st.session_state.get("sum_result")
if r:
    st.subheader(r.title)
    for w in r.warnings:
        st.warning(w)
    (st.warning if r.mode == "no_evidence" else st.markdown)(r.text)
    render_citations(r.citations)
    c1, c2 = st.columns(2)
    c1.download_button("Download TXT", to_text(r), "summary.txt", "text/plain")
    c2.download_button("Download PDF", to_pdf_bytes(r), "summary.pdf", "application/pdf")
