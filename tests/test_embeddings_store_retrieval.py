import json

import numpy as np
import pytest

from src.chunking import chunk_document
from src.citation import build_citations, mark_cited, validate_markers
from src.embeddings import EmbedderUnavailable, HashingEmbedder, get_embedder
from src.pdf_processor import extract_pdf
from src.vector_store import VectorStore


def test_embeddings_shape_norm_determinism():
    e = HashingEmbedder()
    a = e.encode(["graph neural network energy", "wheat yield satellite"])
    assert a.shape == (2, e.dim) and a.dtype == np.float32
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a, e.encode(["graph neural network energy", "wheat yield satellite"]))
    q = e.encode(["neural network"])[0]
    assert q @ a[0] > q @ a[1]
    assert e.encode([]).shape == (0, e.dim)


def test_embedder_fallback_and_errors(monkeypatch):
    import src.embeddings as emb

    def boom(*a, **k):
        raise EmbedderUnavailable("no torch")

    monkeypatch.setattr(emb, "SentenceTransformerEmbedder", boom)
    e = get_embedder("auto")
    assert e.name.startswith("hashing") and "no torch" in e.fallback_reason
    with pytest.raises(EmbedderUnavailable):
        get_embedder("sentence-transformers")
    with pytest.raises(ValueError):
        get_embedder("nonsense")


def _index(tmp_path, sample_pdfs):
    e = HashingEmbedder()
    vs = VectorStore(tmp_path, e.name, e.dim)
    ids = {}
    for n, b in sample_pdfs.items():
        d = extract_pdf(n, b)
        ch = chunk_document(d, 400, 60)
        vs.add_document({"doc_id": d.doc_id, "name": d.name, "total_pages": d.total_pages,
                         "indexed_pages": len(d.pages)}, ch, e.encode([c.text for c in ch]))
        ids[n] = d.doc_id
    return e, vs, ids


def test_vector_index_persistence_and_removal(tmp_path, sample_pdfs):
    e, vs, ids = _index(tmp_path, sample_pdfs)
    n = len(vs)
    assert vs.index.ntotal == n == len(vs.vectors)
    assert (tmp_path / "index.faiss").exists()
    vs2 = VectorStore(tmp_path, e.name, e.dim)  # reload from disk
    assert len(vs2) == n and vs2.index.ntotal == n and set(vs2.documents) == set(ids.values())
    hit = vs2.search(e.encode(["Sentinel-2 vegetation index"])[0], 1)[0][0]
    assert hit["doc_name"] == "sample_crop_yield.pdf"
    assert vs2.remove_document(ids["sample_crop_yield.pdf"])
    assert vs2.index.ntotal == len(vs2) < n and all(c["doc_name"] != "sample_crop_yield.pdf" for c in vs2.chunks)
    assert not vs2.remove_document("nope")
    assert len(VectorStore(tmp_path, e.name, e.dim)) == len(vs2)


def test_scope_filter_dimension_and_corruption(tmp_path, sample_pdfs):
    e, vs, ids = _index(tmp_path, sample_pdfs)
    res = vs.search(e.encode(["wheat yield"])[0], 3, {ids["sample_gnn_molecules.pdf"]})
    assert res and all(c["doc_name"] == "sample_gnn_molecules.pdf" for c, _ in res)
    one = chunk_document(extract_pdf("a.pdf", sample_pdfs["sample_crop_yield.pdf"]))[:1]
    with pytest.raises(ValueError):
        vs.add_document({"doc_id": "x", "name": "x"}, one, np.zeros((1, 7), np.float32))
    (tmp_path / "chunks.json").write_text("{not json")
    assert len(VectorStore(tmp_path, e.name, e.dim)) == 0  # corrupt store -> empty, no crash


def test_reembed_when_backend_changes(tmp_path, sample_pdfs):
    e, vs, _ = _index(tmp_path, sample_pdfs)
    n = len(vs)
    other = HashingEmbedder(dim=512)
    other.name = "hashing-512"
    vs2 = VectorStore(tmp_path, other.name, other.dim)
    assert vs2.needs_reembed and len(vs2.vectors) == 0
    vs2.reembed(other)
    assert vs2.index.ntotal == n and vs2.vectors.shape == (n, 512)
    assert json.loads((tmp_path / "meta.json").read_text())["embedder"] == "hashing-512"


QA = [
    ("What mean absolute error did MolMP reach?", "sample_gnn_molecules.pdf", 1),
    ("How many molecules does QM-Lite contain?", "sample_gnn_molecules.pdf", 2),
    ("Which optimizer and learning rate were used for training?", "sample_gnn_molecules.pdf", 2),
    ("Which satellite imagery was used for the wheat yield forecasts?", "sample_crop_yield.pdf", 1),
    ("How were districts split between training and test?", "sample_crop_yield.pdf", 2),
    ("How was cloud cover handled in the time series?", "sample_crop_yield.pdf", 3),
]


@pytest.mark.parametrize("q,doc,page", QA)
def test_retrieval_relevance(loaded_ws, q, doc, page):
    top = loaded_ws.retriever.search(q, 3)
    assert top, "nothing retrieved"
    assert top[0].doc_name == doc  # right paper ranked first
    assert (doc, page) in [(c.doc_name, c.page) for c in top]  # right page within top-3 (hit@3)


@pytest.mark.parametrize("q", ["What is the capital of France?", "How do I bake sourdough bread?",
                               "Explain quantum entanglement", "Who won the 2018 football world cup?"])
def test_unrelated_questions_retrieve_nothing(loaded_ws, q):
    assert loaded_ws.retriever.search(q, 5) == []


def test_empty_store_and_blank_query(ws):
    assert ws.retriever.search("anything", 5) == []
    assert ws.retriever.search("   ", 5) == []


def test_citations_come_from_chunks_only(loaded_ws):
    chunks = loaded_ws.retriever.search("mean absolute error MolMP", 3)
    cits = build_citations(chunks)
    assert [(c.doc_name, c.page, c.excerpt) for c in cits] == [(c.doc_name, c.page, c.text) for c in chunks]
    text, used, invalid = validate_markers("A [S1]. B [S2, S9]. C [S0].", len(cits))
    assert 9 not in used and invalid == {9, 0} and "[S9]" not in text and "[S0]" not in text
    mark_cited(cits, used)
    assert cits[0].cited
