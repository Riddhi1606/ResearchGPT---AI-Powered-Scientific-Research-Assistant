import streamlit as st

from src.ui import empty_state, get_workspace, page_header

ws = get_workspace()
page_header("My Research Library", "Papers currently indexed in your workspace.")
docs = ws.documents()
if not docs:
    empty_state()
    st.stop()

h = st.columns([4, 1, 1, 2, 1])
for col, label in zip(h, ["Paper", "Pages", "Chunks", "Status", ""]):
    col.markdown(f"**{label}**")
for d in docs:
    c = st.columns([4, 1, 1, 2, 1])
    c[0].write(d["name"])
    c[1].write(d["total_pages"])
    c[2].write(d["chunks"])
    c[3].write("Indexed" if not d.get("scanned_pages") else f"Partial ({len(d['scanned_pages'])} image-only pages skipped)")
    if c[4].button("Remove", key=f"rm_{d['doc_id']}"):
        ws.remove(d["doc_id"])
        st.rerun()

st.divider()
confirm = st.checkbox("I want to remove ALL papers from the library")
if st.button("Clear library", disabled=not confirm):
    ws.store.clear()
    st.rerun()
