# ResearchGPT - AI-Powered Scientific Research Assistant

Upload research papers (PDF), ask questions, summarise, compare and mine them for insights. Every answer is
grounded in retrieved passages and shown with **source PDF, page number, excerpt and a retrieval-similarity score**.

## 1. Problem statement
Reading many papers is slow, and general-purpose chatbots answer from memory and can invent citations.
ResearchGPT answers **only from the PDFs you upload**. If the documents lack the answer it says:
*"I could not find sufficient evidence in the uploaded documents."* Citations are built from the retrieved chunks'
metadata, never from model output, so a page number or file name cannot be fabricated by the LLM.
RAG reduces hallucination; it does **not** eliminate it - always read the cited excerpts.

## 2. RAG architecture
```mermaid
flowchart LR
  U[PDF upload] --> V[Validate type/size/header]
  V --> X[PyMuPDF text per page]
  X --> C[Clean + sentence-aware chunking<br/>per page, per document]
  C --> E[Embeddings<br/>Sentence Transformers or lexical fallback]
  E --> F[(FAISS index + chunk metadata<br/>persisted in vector_store/)]
  Q[Question] --> QE[Query embedding]
  QE --> R[Top-k retrieval + similarity filter]
  F --> R
  R -->|no chunk passes| N[Fixed 'insufficient evidence' reply]
  R --> P[Prompt: sources wrapped as untrusted data]
  P --> L{LLM configured?}
  L -->|yes: Groq / Ollama| G[Grounded answer with S1..Sn markers]
  L -->|no| T[Retrieval-only: key sentences + sources]
  G --> K[Validate markers, drop unknown ones]
  K --> A[Answer + citations: doc, page, excerpt, score]
  T --> A
```
Key design points
* Chunks never cross page or document boundaries, so each chunk maps to exactly one (PDF, page).
* Retrieval uses cosine similarity over L2-normalised vectors (FAISS `IndexFlatIP`), `top_k` and a similarity threshold.
* Uploaded text is placed inside `<source>` blocks; the system prompt says it is untrusted data, wrapper tags inside
  documents are neutralised, and instruction-like text in a source triggers a visible warning.
* The score shown is the raw cosine similarity. It is **not** a calibrated probability.

## 3. Technology stack
Python 3.10+ | Streamlit | PyMuPDF | Sentence Transformers (`all-MiniLM-L6-v2` by default) | FAISS (CPU) | NumPy |
Groq API (OpenAI-compatible) or local Ollama | ReportLab (PDF export) | pytest.

**Embedding backends** (`EMBEDDING_BACKEND`): `sentence-transformers` (semantic; the intended default),
`hashing` (a dependency-free *lexical* hashing embedder that matches words, not meaning), or `auto`
(sentence-transformers if it loads, otherwise hashing; the UI always shows which one is active).

## 4. Project structure
```
app.py                 entry point + navigation          pages/   the 8 Streamlit pages
src/config.py          env-based settings                src/pdf_processor.py  validation, PyMuPDF, cleaning, OCR detection
src/chunking.py        sentence-aware chunker            src/embeddings.py     embedding backends
src/vector_store.py    persistent FAISS store            src/retriever.py      top-k + similarity filter
src/rag_pipeline.py    Q&A, prompt-injection handling    src/llm_provider.py   Groq / Ollama / none
src/summarizer.py      summaries, compare, TXT/PDF       src/citation.py       citation building + validation
src/workspace.py       wires everything together         src/ui.py             Streamlit helpers
tests/                 pytest suite                      scripts/              sample-PDF generator, retrieval evaluation
data/samples/          2 synthetic sample papers         vector_store/         persisted index (git-ignored)
```

## 5. Setup
```bash
unzip ResearchGPT-Scientific-Assistant.zip && cd ResearchGPT-Scientific-Assistant
python3 -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Option A - full install (semantic search; downloads PyTorch + a ~90 MB model on first run)
pip install -r requirements.txt
# Option B - lightweight install (no PyTorch; lexical search only)
pip install -r requirements-lite.txt

cp .env.example .env            # then edit .env (see below)
streamlit run app.py            # opens http://localhost:8501
```
Without any API key the app still works in **retrieval-only mode**.

### API key configuration
1. Create a key at <https://console.groq.com>.
2. Put it in `.env`: `GROQ_API_KEY=...` (`.env` is git-ignored; never commit it, never paste it into code).
3. Check `GROQ_MODEL` against Groq's current model list; change it if the default has been retired.
4. In the app: **Settings / About -> Test LLM connection**.

Local alternative: install [Ollama](https://ollama.com), `ollama pull llama3.2`, then set `LLM_PROVIDER=ollama`.
Set `LLM_PROVIDER=none` to force retrieval-only mode.

## 6. Using the app
1. **Upload Research Papers** - choose PDFs (or click *Load bundled sample papers*) and press *Process*.
   Invalid, oversized, password-protected, duplicate and scanned PDFs are rejected with a reason.
2. **Chat with Papers** - ask a question; sources appear beside the answer. Use *Search settings* to restrict to chosen papers.
3. **Paper Summarizer** - summary, key findings, methodology, limitations or research questions; download as TXT/PDF.
4. **Compare Research Papers** - pick 2+ papers and an aspect (or custom focus).
5. **Research Insights** - chunk statistics, frequent terms, and generated findings/limitations/questions.
6. **My Research Library** - inspect and remove papers (the index is rebuilt automatically).

Example questions (for the bundled samples): *"What MAE did MolMP reach?"*, *"How many molecules does QM-Lite contain?"*,
*"Which satellite imagery was used for wheat yield?"*, *"What are the limitations of the wheat study?"*,
and an unanswerable one: *"What is the capital of France?"* -> returns the insufficient-evidence message.

## 7. Testing and evaluation
```bash
python -m pytest tests -q                    # full suite
EMBEDDING_BACKEND=hashing python scripts/evaluate_retrieval.py
```
Tests cover PDF extraction and page metadata, scanned/invalid/encrypted/oversized files, chunking, embeddings, FAISS
indexing/persistence/removal, retrieval relevance, citation validation, prompt-injection isolation, missing API key,
provider HTTP error paths (mocked), empty library, unanswerable questions, summaries/compare/exports, and every
Streamlit page via `streamlit.testing`. LLM tests use a deterministic fake provider; HTTP calls to Groq/Ollama are mocked.

**Evaluation methodology.** `scripts/evaluate_retrieval.py` indexes the two synthetic sample papers and asks 10
answerable questions (hand-labelled with the correct paper and page) plus 8 unanswerable ones. It reports
*doc hit@1*, *doc+page hit@3* and the *refusal rate*. With the lexical backend the measured result was:
doc hit@1 9/10, doc+page hit@3 7/10, refused 8/8. The thresholds were tuned on this same tiny set, so treat it as a
regression check, not evidence of general accuracy. Re-run it with the semantic backend and with your own papers.

## 8. Deployment
**Public hosting caution:** use `WORKSPACE_MODE=session` so each visitor gets a private, temporary library
(otherwise all visitors share one library). Hosted disks are usually ephemeral, so uploads do not persist across restarts.

* **Streamlit Community Cloud**: push the repo (without `.env`), create an app with main file `app.py`, and paste the
  contents of `.streamlit/secrets.toml.example` (with your real key) into *Secrets*. PyTorch is heavy for small free tiers; if the
  app runs out of memory, use the contents of `requirements-lite.txt` as `requirements.txt` and add `EMBEDDING_BACKEND = "hashing"` to Secrets.
* **Hugging Face Spaces**: create a Streamlit (or Docker) Space, push the repo, add `GROQ_API_KEY` and `WORKSPACE_MODE=session`
  as Space *secrets/variables*. HF Spaces can download the embedding model from the Hub.
* Neither deployment path was executed during development (see below). Verify on your first deploy.

## 9. Known limitations
* Scanned/image-only PDFs are detected and rejected; OCR is not built in (use `ocrmypdf`, then re-upload).
* Tables, equations and figures are not parsed; two-column layouts rely on PyMuPDF's reading order.
* The lexical fallback matches vocabulary, not meaning (e.g. "MAE" will not match "mean absolute error").
* Similarity scores are raw cosine values; thresholds differ per embedding model (`MIN_SIMILARITY` overrides).
* LLM output can still be wrong or mis-attributed even with citations. The model may cite a real source for an unsupported claim.
* PDF export uses a Latin-1 font; other scripts are replaced by `?`.
* Single-process app; no authentication. `session` mode leaves temp folders until the OS cleans them.
* The Sentence-Transformers backend, live Groq/Ollama calls, and real-browser rendering were **not** exercised in the
  build environment (no model-hub or API access, no browser); they are covered only by code review and mocks.

## 10. Future scope
OCR integration; hybrid BM25 + dense retrieval with a re-ranker; table/figure extraction; per-user accounts and
persistent storage; streaming answers; answer-faithfulness evaluation on a public benchmark; multilingual embeddings.
