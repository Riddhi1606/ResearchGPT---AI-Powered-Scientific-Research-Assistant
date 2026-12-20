from collections import Counter

import streamlit as st

from src.embeddings import tokenize
from src.summarizer import TASKS
from src.ui import empty_state, get_workspace, llm_banner, page_header, render_citations

ws = get_workspace()
page_header("Research Insights", "Statistics computed from your indexed papers, plus generated findings and questions.")
docs = ws.doc_options()
if not docs:
    empty_state()
    st.stop()

tab1, tab2, tab3 = st.tabs(["Library overview", "Frequent terms", "Findings, limitations & questions"])
with tab1:
    st.caption("Number of indexed text chunks per paper")
    st.bar_chart({d["name"]: d["chunks"] for d in ws.documents()})
    st.dataframe([{"Paper": d["name"], "Total pages": d["total_pages"], "Indexed pages": d["indexed_pages"],
                   "Chunks": d["chunks"]} for d in ws.documents()], hide_index=True, use_container_width=True)
with tab2:
    pick = st.selectbox("Paper", list(docs), format_func=docs.get, key="kw_doc")
    toks = Counter()
    for c in ws.store.chunks:
        if c["doc_id"] == pick:
            toks.update(t for t in tokenize(c["text"]) if len(t) > 3 and not t.isdigit())
    st.caption("Most frequent content terms (stemmed, stop-words removed)")
    st.dataframe([{"Term": t, "Count": n} for t, n in toks.most_common(20)], hide_index=True)
with tab3:
    llm_banner(ws)
    pick = st.selectbox("Paper", list(docs), format_func=docs.get, key="ins_doc")
    which = st.radio("Generate", ["key_findings", "limitations", "research_questions"],
                     format_func=lambda k: TASKS[k]["title"], horizontal=True)
    if st.button("Generate insight", type="primary"):
        with st.spinner("Working..."):
            st.session_state["ins_result"] = ws.summarizer.run_task(which, pick)
    r = st.session_state.get("ins_result")
    if r:
        st.subheader(r.title)
        for w in r.warnings:
            st.warning(w)
        (st.warning if r.mode == "no_evidence" else st.markdown)(r.text)
        render_citations(r.citations)
