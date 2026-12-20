from pathlib import Path

import streamlit as st

from src.ui import get_workspace, page_header

ws = get_workspace()
page_header("Upload Research Papers", f"Text-based PDFs only, up to {ws.settings.max_upload_mb} MB each. Scanned PDFs need OCR first.")

files = st.file_uploader("Select one or more PDF files", type=["pdf"], accept_multiple_files=True)
col_a, col_b = st.columns([1, 1])
process = col_a.button(f"Process {len(files)} file(s)" if files else "Process files", type="primary", disabled=not files)
samples = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.pdf"))
load_samples = col_b.button("Load bundled sample papers", disabled=not samples,
                            help="Two small synthetic papers with fictional results, for trying the app.")


def run(items: list[tuple[str, bytes]]) -> None:
    bar = st.progress(0.0, text="Starting...")
    for i, (name, data) in enumerate(items):
        bar.progress(i / len(items), text=f"Extracting, chunking and embedding {name} ({i + 1}/{len(items)})")
        res = ws.add_pdf(name, data)
        if res.status == "added":
            st.success(f"{res.name}: {res.message}")
        elif res.status == "duplicate":
            st.info(res.message)
        else:
            st.error(f"{res.name}: {res.message}")
        for w in res.warnings:
            st.warning(f"{res.name}: {w}")
    bar.progress(1.0, text="Done")


if process and files:
    run([(f.name, f.getvalue()) for f in files])
if load_samples:
    run([(p.name, p.read_bytes()) for p in samples])

s = ws.store.stats()
st.caption(f"Library now holds {s['documents']} paper(s) and {s['chunks']} chunks.")
