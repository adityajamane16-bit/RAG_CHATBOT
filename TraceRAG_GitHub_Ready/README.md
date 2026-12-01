# TraceRAG

**TraceRAG** is a fast, lightweight document Q&A chatbot built with **FastAPI**, **Google Gemini**, **ChromaDB**, and **BM25**. Upload PDFs, Markdown, or text files and ask questions to get quick, grounded answers with clickable inline citations (`[filename, p. X]`) and automatic cross-document conflict warnings.

## Features

- **Clean Chatbot Interface:** Minimalist dark-mode chat UI with drag-and-drop file upload, slide-over document drawer, and expandable source previews (`k=3`).
- **Hybrid Search (RRF):** Combines dense semantic vector search (**ChromaDB** + `text-embedding-004`) and sparse keyword search (**BM25Okapi**) via Reciprocal Rank Fusion (`rrf_k=60`).
- **Fast Single-Pass Grounded Generation:** Synthesizes concise answers with inline page citations and detects cross-document discrepancies in one async Gemini call (`v1beta` endpoint with automatic model failover and an offline simulator fallback when no API key is configured).
- **Multi-Format Ingestion:** Parses page-numbered chunks from `.pdf` (PyMuPDF), `.md`, and `.txt` files with overlap.
- **Optional Full Pipeline Mode:** Backend also supports multi-step Corrective RAG (CRAG) query rewriting and claim-level faithfulness auditing (`fast_mode=false`).

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, Uvicorn
- **LLM & Embeddings:** Google Gemini API (`google-genai` SDK, `gemini-2.5-flash` default, `text-embedding-004`)
- **Retrieval & Parsing:** ChromaDB, `rank-bm25`, PyMuPDF (`pymupdf`)
- **Frontend:** HTML, Tailwind CSS (CDN), Vanilla JavaScript

## Quickstart

### 1. Setup Virtual Environment
```bash
python -m venv .venv

# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment (Optional)
```bash
cp .env.example .env
```
Set `GEMINI_API_KEY` in `.env` or enter your API key directly in the web UI **Settings** modal.

### 3. Run the App
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

## Project Structure

```
.
├── app/
│   ├── main.py                  # FastAPI routes, RAG pipeline, static serving
│   ├── config.py                # Environment & RAG defaults (k=3)
│   ├── models/
│   │   └── schemas.py           # Pydantic request/response models
│   ├── services/
│   │   ├── document_parser.py   # PDF (PyMuPDF), MD, TXT chunking
│   │   ├── hybrid_retriever.py  # ChromaDB + BM25 + RRF (k=3)
│   │   ├── gemini_client.py     # google-genai v1beta client, cache & failover
│   │   ├── crag_evaluator.py    # Optional CRAG grading & query rewriting
│   │   ├── contradiction.py     # Cross-document contradiction detection
│   │   └── verifier.py          # Single-pass fast synthesis & verification
│   └── samples/                 # Sample documents for quick testing
├── static/
│   ├── index.html               # Dark-mode Chatbot UI
│   ├── css/custom.css           # Styles & citation chip formatting
│   └── js/
│       ├── app.js               # Chat state, uploads, settings modal
│       └── components.js        # Message & source card renderers
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```
