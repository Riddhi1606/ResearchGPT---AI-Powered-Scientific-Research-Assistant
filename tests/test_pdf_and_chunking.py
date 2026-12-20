import pymupdf
import pytest

from src.chunking import chunk_document, split_text
from src.pdf_processor import FileTooLargeError, InvalidPDFError, clean_text, extract_pdf, validate_upload


def test_extraction_text_and_pages(sample_pdfs):
    d = extract_pdf("sample_gnn_molecules.pdf", sample_pdfs["sample_gnn_molecules.pdf"])
    assert d.total_pages == 3 and [p.page for p in d.pages] == [1, 2, 3]
    assert "0.42 eV" in d.pages[0].text and "12,000 molecules" in d.pages[1].text
    assert not d.needs_ocr and not d.warnings


def test_scanned_pdf_flagged_for_ocr(scanned_pdf):
    d = extract_pdf("scan.pdf", scanned_pdf)
    assert d.needs_ocr and d.pages == [] and "OCR" in d.warnings[0]


def test_invalid_inputs():
    with pytest.raises(InvalidPDFError):
        extract_pdf("broken.pdf", b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(InvalidPDFError):
        validate_upload("notes.txt", b"%PDF-1.4", 5)
    with pytest.raises(InvalidPDFError):
        validate_upload("a.pdf", b"", 5)
    with pytest.raises(InvalidPDFError):
        validate_upload("a.pdf", b"hello world", 5)
    with pytest.raises(FileTooLargeError):
        validate_upload("a.pdf", b"%PDF" + b"0" * (2 * 1024 * 1024), 1)


def test_encrypted_pdf_rejected():
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret text " * 10)
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(InvalidPDFError, match="password"):
        extract_pdf("enc.pdf", data)


def test_path_is_stripped_from_name(sample_pdfs):
    d = extract_pdf("../../etc/evil.pdf", sample_pdfs["sample_crop_yield.pdf"])
    assert d.name == "evil.pdf"


def test_clean_text():
    out = clean_text("A meth-\nod works.\nNext line.\n\n12\n\nNew   para\x00.")
    assert "method works. Next line." in out and "\n\n" in out and "12" not in out and "\x00" not in out


def test_chunks_respect_size_and_metadata(sample_pdfs):
    d = extract_pdf("sample_gnn_molecules.pdf", sample_pdfs["sample_gnn_molecules.pdf"])
    ch = chunk_document(d, 300, 60)
    assert len(ch) > 3
    assert all(len(c.text) <= 300 for c in ch)
    assert {c.doc_id for c in ch} == {d.doc_id} and all(c.doc_name == d.name for c in ch)
    page_text = {p.page: " ".join(p.text.split()) for p in d.pages}
    for c in ch:  # each chunk must come from exactly the page it claims
        assert c.page in page_text
        assert c.text[:40] in page_text[c.page]
    assert len({c.chunk_id for c in ch}) == len(ch)


def test_overlap_and_long_sentence():
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    ch = split_text(text, 200, 60)
    assert any(ch[i].split(". ")[-1][:15] in ch[i + 1] for i in range(len(ch) - 1))
    long = "word " * 500
    assert all(len(c) <= 200 for c in split_text(long, 200, 20))
    with pytest.raises(ValueError):
        split_text("x", 0, 0)


def test_no_mixing_between_documents(sample_pdfs):
    docs = [extract_pdf(n, b) for n, b in sample_pdfs.items()]
    all_chunks = [c for d in docs for c in chunk_document(d)]
    for c in all_chunks:
        other = [d for d in docs if d.doc_id != c.doc_id]
        for o in other:
            assert c.text not in " ".join(p.text for p in o.pages)
