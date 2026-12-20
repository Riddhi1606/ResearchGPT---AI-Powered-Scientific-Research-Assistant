"""Small retrieval evaluation on the bundled synthetic papers.

Reports hit@1 (right paper ranked first), hit@3 (right paper AND page in the top 3) and the
refusal rate on questions the papers cannot answer. This is a regression/smoke metric on a tiny
hand-written set, NOT a general benchmark.   Usage: python scripts/evaluate_retrieval.py
"""
from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.workspace import Workspace  # noqa: E402

ANSWERABLE = [
    ("What mean absolute error did MolMP reach?", "sample_gnn_molecules.pdf", 1),
    ("How many molecules does QM-Lite contain?", "sample_gnn_molecules.pdf", 2),
    ("Which optimizer and learning rate were used for training?", "sample_gnn_molecules.pdf", 2),
    ("What happened in the ablation without bond-type features?", "sample_gnn_molecules.pdf", 3),
    ("What are the limitations of the molecular property study?", "sample_gnn_molecules.pdf", 3),
    ("Which satellite imagery was used for the wheat yield forecasts?", "sample_crop_yield.pdf", 1),
    ("What R squared did the LSTM achieve?", "sample_crop_yield.pdf", 1),
    ("How were districts split between training and test?", "sample_crop_yield.pdf", 2),
    ("How was cloud cover handled in the time series?", "sample_crop_yield.pdf", 3),
    ("How many seasons and districts were used in the wheat study?", "sample_crop_yield.pdf", 2),
]
UNANSWERABLE = [
    "What is the capital of France?", "How do I bake sourdough bread?", "Explain quantum entanglement",
    "Who won the 2018 football world cup?", "What is the boiling point of water?",
    "Describe the plot of Hamlet", "What is the stock price of Apple?", "How do vaccines work?",
]


def main() -> None:
    s = dataclasses.replace(Settings.from_env(), vector_dir=Path(tempfile.mkdtemp()), llm_provider="none")
    ws = Workspace(s)
    for p in sorted((ROOT / "data" / "samples").glob("*.pdf")):
        ws.add_pdf(p.name, p.read_bytes())
    print(f"embedder: {ws.embedder.name} | threshold: {ws.retriever.min_similarity} | chunks: {len(ws.store)}")
    h1 = h3 = 0
    for q, doc, page in ANSWERABLE:
        top = ws.retriever.search(q, 3)
        ok1 = bool(top) and top[0].doc_name == doc
        ok3 = any((c.doc_name, c.page) == (doc, page) for c in top)
        h1 += ok1
        h3 += ok3
        print(f"  {'OK ' if ok3 else 'MISS'} doc@1={'Y' if ok1 else 'N'} | {q}")
    refused = sum(not ws.retriever.search(q, 3) for q in UNANSWERABLE)
    for q in UNANSWERABLE:
        if ws.retriever.search(q, 3):
            print("  NOT REFUSED:", q)
    n = len(ANSWERABLE)
    print(f"doc hit@1: {h1}/{n} | doc+page hit@3: {h3}/{n} | refused unanswerable: {refused}/{len(UNANSWERABLE)}")


if __name__ == "__main__":
    main()
