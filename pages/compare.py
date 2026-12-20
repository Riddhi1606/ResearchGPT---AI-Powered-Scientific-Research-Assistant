import streamlit as st

from src.summarizer import COMPARE_ASPECTS, to_pdf_bytes, to_text
from src.ui import empty_state, get_workspace, llm_banner, page_header, render_citations

ws = get_workspace()
page_header("Compare Research Papers", "Side-by-side comparison grounded in retrieved passages from each paper.")
docs = ws.doc_options()
if len(docs) < 2:
    empty_state("You need at least two papers in your library to compare.")
    st.stop()
llm_banner(ws)

chosen = st.multiselect("Papers to compare (2 or more)", list(docs), default=list(docs)[:2], format_func=docs.get)
aspect = st.selectbox("Aspect", list(COMPARE_ASPECTS))
custom = st.text_input("...or a custom focus (optional, overrides the aspect)", placeholder="e.g. evaluation metrics")
if st.button("Compare", type="primary", disabled=len(chosen) < 2):
    with st.spinner("Retrieving passages from each paper..."):
        st.session_state["cmp_result"] = ws.summarizer.compare(chosen, aspect, custom)
if len(chosen) < 2:
    st.caption("Select at least two papers.")

r = st.session_state.get("cmp_result")
if r:
    st.subheader(r.title)
    for w in r.warnings:
        st.warning(w)
    (st.warning if r.mode == "no_evidence" else st.markdown)(r.text)
    render_citations(r.citations)
    c1, c2 = st.columns(2)
    c1.download_button("Download TXT", to_text(r), "comparison.txt", "text/plain")
    c2.download_button("Download PDF", to_pdf_bytes(r), "comparison.pdf", "application/pdf")
