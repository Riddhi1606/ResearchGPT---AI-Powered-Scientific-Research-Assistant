import streamlit as st

from src.ui import empty_state, get_workspace, llm_banner, page_header, render_citations

ws = get_workspace()
page_header("Chat with Papers", "Answers are generated only from retrieved passages of your uploaded papers.")
docs = ws.doc_options()
if not docs:
    empty_state()
    st.stop()
llm_banner(ws)

st.session_state.setdefault("chat", [])
if "chat_scope" in st.session_state:
    st.session_state["chat_scope"] = [d for d in st.session_state["chat_scope"] if d in docs]
with st.expander("Search settings", expanded=False):
    scope = st.multiselect("Search in", options=list(docs), default=list(docs), format_func=docs.get, key="chat_scope")
    top_k = st.slider("Passages to retrieve (top-k)", 1, 10, ws.settings.top_k)

c1, c2 = st.columns([1, 5])
if c1.button("Clear chat", disabled=not st.session_state["chat"]):
    st.session_state["chat"] = []
    st.rerun()
if st.session_state["chat"]:
    transcript = "\n\n".join(
        f"Q: {m['content']}" if m["role"] == "user" else
        f"A: {m['answer'].answer}\n" + "\n".join(c.line() for c in m["answer"].citations)
        for m in st.session_state["chat"])
    c2.download_button("Download chat (TXT)", transcript, "researchgpt_chat.txt", "text/plain")


def show_answer(a):
    left, right = st.columns([3, 2])
    with left:
        if a.insufficient:
            st.warning(a.answer)
        else:
            st.markdown(a.answer)
        for w in a.warnings:
            st.caption(f":material/warning: {w}")
        st.caption(f"Mode: {a.mode.replace('_', ' ')}")
    with right:
        render_citations(a.citations)


for m in st.session_state["chat"]:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.write(m["content"])
        else:
            show_answer(m["answer"])

if q := st.chat_input("Ask a question about your papers"):
    st.session_state["chat"].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence..."):
            ans = ws.rag.answer(q, set(scope) if scope else None, top_k)
        show_answer(ans)
    st.session_state["chat"].append({"role": "assistant", "answer": ans})
