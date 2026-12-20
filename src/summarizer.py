"""Summaries, key findings, methodology, limitations, research questions, comparison, exports."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime
from xml.sax.saxutils import escape

from .citation import Citation, build_citations
from .config import NO_EVIDENCE_MESSAGE
from .llm_provider import BaseProvider, LLMError
from .rag_pipeline import generate_grounded, injection_warnings, key_sentences
from .retriever import RetrievedChunk, Retriever

TASKS: dict[str, dict] = {
    "summary": {
        "title": "Summary",
        "queries": ["abstract overview of the paper", "introduction motivation problem", "main results conclusion", "proposed method approach"],
        "instruction": "Write a structured summary (purpose, method, main results, conclusion) of the paper described by the sources.",
    },
    "key_findings": {
        "title": "Key findings",
        "queries": ["results show that we found", "experiments performance accuracy improvement", "conclusion we conclude findings"],
        "instruction": "List the key findings as short bullet points. Include numbers only if they appear in the sources.",
    },
    "methodology": {
        "title": "Research methodology",
        "queries": ["methodology method approach", "dataset data collection participants", "experimental setup procedure training evaluation"],
        "instruction": "Describe the research methodology: data, approach/model, experimental setup and evaluation measures.",
    },
    "limitations": {
        "title": "Limitations",
        "queries": ["limitations of this study", "future work weaknesses threats to validity", "however caveat assumption restricted"],
        "instruction": "Identify the limitations stated or clearly implied by the sources. If none are stated, say that explicitly.",
    },
    "research_questions": {
        "title": "Suggested research questions",
        "queries": ["future work open problems", "limitations of this study", "results show that we found", "methodology method approach"],
        "instruction": "Propose 5 new research questions that follow from the sources (gaps, limitations, future work). Each must be tied to a cited source.",
    },
}

COMPARE_ASPECTS = {
    "Overall": "main contribution results conclusion",
    "Methodology": "methodology method approach dataset experimental setup",
    "Results": "results performance accuracy findings",
    "Limitations": "limitations future work weaknesses",
}


@dataclass
class TaskResult:
    title: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    mode: str = "llm"  # llm | retrieval_only | no_evidence
    warnings: list[str] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)


class Summarizer:
    def __init__(self, retriever: Retriever, provider: BaseProvider, per_query_k: int = 4, max_chunks: int = 14):
        self.retriever, self.provider = retriever, provider
        self.per_query_k, self.max_chunks = per_query_k, max_chunks

    def _doc_name(self, doc_id: str) -> str:
        return self.retriever.store.documents[doc_id]["name"]

    def _finish(self, title: str, instruction: str, chunks: list[RetrievedChunk], docs: list[str],
                fallback_query: str) -> TaskResult:
        if not chunks:
            return TaskResult(title, NO_EVIDENCE_MESSAGE, mode="no_evidence", documents=docs)
        if self.provider.is_configured():
            try:
                text, cits, warns = generate_grounded(self.provider, instruction, chunks, max_tokens=1100)
                mode = "no_evidence" if text == NO_EVIDENCE_MESSAGE else "llm"
                return TaskResult(title, text, cits, mode, warns, docs)
            except LLMError as exc:
                prefix = [f"LLM call failed ({exc}). Showing retrieval-only output instead."]
            else:
                prefix = []
        else:
            prefix = [self.provider.setup_message()]
        cits = build_citations(chunks)
        lines = ["**Retrieval-only mode**: the most relevant passages for this task (no text was generated):"]
        for c, ch in zip(cits, chunks):
            for s in key_sentences(fallback_query, ch.text, n=3):
                lines.append(f"- {s} [{c.label}] ({ch.doc_name}, p. {ch.page})")
        return TaskResult(title, "\n".join(lines), cits, "retrieval_only",
                          [w for w in prefix if w] + injection_warnings(chunks), docs)

    def run_task(self, task: str, doc_id: str) -> TaskResult:
        spec = TASKS[task]
        chunks = self.retriever.multi_search(spec["queries"], self.per_query_k, {doc_id})[: self.max_chunks * 2]
        if len(chunks) > self.max_chunks:  # keep the best-scoring, restore reading order
            chunks = sorted(sorted(chunks, key=lambda r: -r.score)[: self.max_chunks],
                            key=lambda r: (r.page, r.index))
        name = self._doc_name(doc_id)
        return self._finish(f"{spec['title']}: {name}", spec["instruction"], chunks, [name], " ".join(spec["queries"]))

    def compare(self, doc_ids: list[str], aspect: str = "Overall", custom: str = "") -> TaskResult:
        if len(doc_ids) < 2:
            return TaskResult("Comparison", "Select at least two documents to compare.", mode="no_evidence")
        query = custom.strip() or COMPARE_ASPECTS.get(aspect, COMPARE_ASPECTS["Overall"])
        chunks: list[RetrievedChunk] = []
        for d in doc_ids:
            chunks += sorted(
                self.retriever.search(query, 4, {d}, min_similarity=self.retriever.min_similarity * 0.5, use_gate=False),
                key=lambda r: (r.page, r.index),
            )
        names = [self._doc_name(d) for d in doc_ids]
        missing = [n for n in names if n not in {c.doc_name for c in chunks}]
        if missing:
            return TaskResult(
                "Comparison", f"{NO_EVIDENCE_MESSAGE} (No relevant passages found in: {', '.join(missing)}.)",
                mode="no_evidence", documents=names,
            )
        label = custom.strip() or aspect
        instr = (
            f"Compare the papers ({'; '.join(names)}) on: {label}. Give (1) similarities, (2) differences, (3) a short "
            "conclusion. Attribute each statement to the paper it comes from by name and cite sources. "
            "Do not attribute a claim to a paper unless its own sources support it."
        )
        return self._finish(f"Comparison ({label})", instr, chunks, names, query)


# ------------------------------- export -------------------------------
def to_text(r: TaskResult) -> str:
    out = [r.title, "=" * len(r.title), f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
           f"Mode: {r.mode}", f"Documents: {', '.join(r.documents)}", "", r.text, "", "Sources", "-------"]
    for c in r.citations:
        out.append(f"[{c.label}] {c.doc_name}, p. {c.page}  (similarity {c.score:.2f}{', cited' if c.cited else ''})")
        out.append(f"    \"{c.excerpt[:300].strip()}{'...' if len(c.excerpt) > 300 else ''}\"")
    return "\n".join(out)


def to_pdf_bytes(r: TaskResult) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    def esc(s: str) -> str:  # base-14 fonts are Latin-1 only
        return escape(s.encode("latin-1", "replace").decode("latin-1"))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=esc(r.title))
    st = getSampleStyleSheet()
    flow = [Paragraph(esc(r.title), st["Title"]),
            Paragraph(esc(f"Generated {datetime.now():%Y-%m-%d %H:%M} | mode: {r.mode}"), st["Italic"]), Spacer(1, 12)]
    for para in r.text.replace("**", "").split("\n"):
        if para.strip():
            flow.append(Paragraph(esc(para), st["BodyText"]))
    flow += [Spacer(1, 12), Paragraph("Sources", st["Heading2"])]
    for c in r.citations:
        flow.append(Paragraph(esc(f"[{c.label}] {c.doc_name}, p. {c.page} (similarity {c.score:.2f})"), st["BodyText"]))
        flow.append(Paragraph(esc(c.excerpt[:300]), st["Italic"]))
    doc.build(flow)
    return buf.getvalue()
