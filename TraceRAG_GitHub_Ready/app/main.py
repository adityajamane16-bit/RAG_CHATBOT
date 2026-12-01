import asyncio
import io
import os
import shutil
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import (
    BASE_DIR, UPLOAD_DIR, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K, DEFAULT_RRF_K, GEMINI_GENERATION_MODEL
)
from app.models.schemas import (
    QueryRequest, QueryResponse, DocumentInfo, DocumentChunk,
    ApiKeyStatusResponse, TraceStep, ContradictionReport
)
from app.services.gemini_client import GeminiClient
from app.services.document_parser import DocumentParser
from app.services.hybrid_retriever import HybridRetriever
from app.services.crag_evaluator import CRAGEvaluator
from app.services.contradiction import ContradictionDetector
from app.services.verifier import GroundedGeneratorAndVerifier

app = FastAPI(
    title="TraceRAG Studio",
    description="Self-Correcting, Contradiction-Aware RAG Studio with Hybrid Search & Faithfulness Verification",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global services initialized with default config
gemini_client = GeminiClient()
doc_parser = DocumentParser(chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
retriever = HybridRetriever(gemini_client)
crag_evaluator = CRAGEvaluator(gemini_client)
contradiction_detector = ContradictionDetector(gemini_client)
generator_verifier = GroundedGeneratorAndVerifier(gemini_client)

STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "app" / "samples"


def get_active_services(custom_api_key: Optional[str] = None, custom_model: Optional[str] = None):
    """Returns services configured with custom API key and model if provided, else global."""
    api_key_str = custom_api_key.strip() if isinstance(custom_api_key, str) and custom_api_key.strip() else None
    model_name = custom_model if isinstance(custom_model, str) and custom_model.strip() else GEMINI_GENERATION_MODEL

    if api_key_str or model_name != GEMINI_GENERATION_MODEL:
        client = GeminiClient(api_key=api_key_str, model_name=model_name)
        r = HybridRetriever(client)
        # share the existing in-memory chunks and ChromaDB collection
        r.chunks_store = retriever.chunks_store
        r.documents_store = retriever.documents_store
        r.bm25 = retriever.bm25
        r.bm25_chunk_ids = retriever.bm25_chunk_ids
        return (
            client,
            r,
            CRAGEvaluator(client),
            ContradictionDetector(client),
            GroundedGeneratorAndVerifier(client)
        )
    return gemini_client, retriever, crag_evaluator, contradiction_detector, generator_verifier


@app.get("/api/status")
async def get_system_status():
    """Returns system status, active mode, and document statistics."""
    conn_info = gemini_client.test_connection()
    return {
        "status": "online",
        "live_gemini": gemini_client.is_live,
        "model": conn_info.get("model", GEMINI_GENERATION_MODEL) if gemini_client.is_live else "Simulation / Offline Fallback",
        "active_model": GEMINI_GENERATION_MODEL,
        "connection_test": conn_info,
        "total_documents": len(retriever.documents_store),
        "total_chunks": len(retriever.chunks_store),
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "default_top_k": DEFAULT_TOP_K,
        "default_rrf_k": DEFAULT_RRF_K
    }


@app.post("/api/settings/test-key", response_model=ApiKeyStatusResponse)
async def test_api_key(data: dict):
    key = data.get("api_key", "").strip()
    model = data.get("model", GEMINI_GENERATION_MODEL).strip()
    test_client = GeminiClient(api_key=key, model_name=model)
    res = test_client.test_connection()
    return ApiKeyStatusResponse(
        valid=res["valid"],
        message=res["message"],
        model=res["model"]
    )


@app.get("/api/documents", response_model=List[DocumentInfo])
async def list_documents():
    return list(retriever.documents_store.values())


@app.post("/api/documents/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    chunk_size: int = Form(DEFAULT_CHUNK_SIZE),
    chunk_overlap: int = Form(DEFAULT_CHUNK_OVERLAP)
):
    parser = DocumentParser(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    uploaded_docs = []

    for file in files:
        content = await file.read()
        size_kb = round(len(content) / 1024.0, 2)
        doc_id, total_pages, chunks = parser.parse_file(file.filename, content)

        ext = file.filename.split(".")[-1].upper() if "." in file.filename else "TXT"
        doc_info = DocumentInfo(
            doc_id=doc_id,
            filename=file.filename,
            file_type=ext,
            page_count=total_pages,
            chunk_count=len(chunks),
            file_size_kb=size_kb,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        retriever.index_documents(doc_info, chunks)
        uploaded_docs.append(doc_info)

    return {
        "message": f"Successfully indexed {len(uploaded_docs)} document(s).",
        "documents": uploaded_docs,
        "total_chunks_indexed": sum(d.chunk_count for d in uploaded_docs)
    }


@app.post("/api/documents/load-samples")
async def load_sample_documents():
    """Loads pre-built conflict and technical sample documents for instant testing."""
    if not SAMPLES_DIR.exists():
        raise HTTPException(status_code=404, detail="Samples directory not found")

    loaded = []
    for filepath in SAMPLES_DIR.glob("*.*"):
        if filepath.suffix.lower() not in [".md", ".txt", ".pdf"]:
            continue

        filename = filepath.name
        # Check if already indexed
        if any(d.filename == filename for d in retriever.documents_store.values()):
            continue

        with open(filepath, "rb") as f:
            content = f.read()

        size_kb = round(len(content) / 1024.0, 2)
        doc_id, total_pages, chunks = doc_parser.parse_file(filename, content)

        ext = filename.split(".")[-1].upper()
        doc_info = DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            file_type=ext,
            page_count=total_pages,
            chunk_count=len(chunks),
            file_size_kb=size_kb,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        retriever.index_documents(doc_info, chunks)
        loaded.append(doc_info)

    return {
        "message": f"Loaded {len(loaded)} sample document(s). Ready for conflict detection and CRAG testing!",
        "documents": list(retriever.documents_store.values()),
        "total_chunks": len(retriever.chunks_store)
    }


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    if doc_id not in retriever.documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    retriever.delete_document(doc_id)
    return {"message": "Document deleted successfully."}


@app.delete("/api/documents")
async def clear_all_documents():
    retriever.clear_all()
    return {"message": "All documents and indices cleared."}


@app.get("/api/chunks")
async def get_chunks(doc_id: Optional[str] = None):
    chunks = list(retriever.chunks_store.values())
    if doc_id:
        chunks = [c for c in chunks if c.doc_id == doc_id]
    return chunks


@app.post("/api/query", response_model=QueryResponse)
async def execute_rag_pipeline(
    req: QueryRequest,
    x_gemini_api_key: Optional[str] = Header(None)
):
    """
    Executes the complete TraceRAG pipeline:
    1. Hybrid Search (Dense ChromaDB + Sparse BM25 via Reciprocal Rank Fusion)
    2. Corrective RAG (CRAG) Relevance Grading
    3. CRAG Query Rewriting & Re-retrieval (if relevant chunks < 2)
    4. Contradiction & Temporal Conflict Detection
    5. Grounded Generation with Inline Citations [filename, p. X]
    6. Faithfulness Verification Pass (0-100% Score & Claims Breakdown)
    7. Telemetry Trace logging across all stages
    """
    total_start = time.time()
    header_key = x_gemini_api_key if isinstance(x_gemini_api_key, str) else None
    effective_api_key = req.api_key or header_key
    client, rtrv, crag, contra, gen_ver = get_active_services(effective_api_key, req.model)

    mode = "live_gemini" if client.is_live else "demo_fallback"
    trace: List[TraceStep] = []

    # Check if knowledge base is empty
    if not rtrv.chunks_store:
        raise HTTPException(
            status_code=400,
            detail="The knowledge base is empty. Please upload documents or click 'Load Sample Conflict Dataset' first!"
        )

    # -------------------------------------------------------------
    # STEP 1: Hybrid Retrieval (ChromaDB + BM25 with RRF)
    # -------------------------------------------------------------
    effective_top_k = req.top_k or 3
    chunks, stats = await rtrv.hybrid_search_async(req.query, top_k=effective_top_k, rrf_k=req.rrf_k)

    # -------------------------------------------------------------
    # FAST CHATBOT MODE (Single-pass lightning fast grounded response)
    # -------------------------------------------------------------
    if req.fast_mode:
        answer, contra_report, faith_report, gen_ms = await gen_ver.generate_fast_answer(req.query, chunks)
        
        trace.append(TraceStep(
            step_id=1,
            name="Hybrid Retrieval (RRF)",
            status="success",
            duration_ms=stats["duration_ms"],
            summary=f"Retrieved top {len(chunks)} chunks via RRF (Dense: {stats['dense_count']}, Sparse BM25: {stats['sparse_count']}).",
            details={"top_k": effective_top_k, "query": req.query}
        ))
        trace.append(TraceStep(
            step_id=2,
            name="Grounded Generation",
            status="success",
            duration_ms=gen_ms,
            summary=f"Generated grounded response in {gen_ms}ms with citations.",
            details={"sources_used": len(chunks)}
        ))

        total_duration_ms = int((time.time() - total_start) * 1000)
        return QueryResponse(
            query=req.query,
            rewritten_query=None,
            crag_triggered=False,
            answer=answer,
            faithfulness=faith_report,
            contradictions=contra_report,
            retrieved_chunks=chunks,
            crag_grades=[],
            trace=trace,
            mode=mode,
            execution_time_ms=total_duration_ms
        )

    trace.append(TraceStep(
        step_id=1,
        name="Hybrid Retrieval (RRF)",
        status="success",
        duration_ms=stats["duration_ms"],
        summary=f"Retrieved {len(chunks)} fused chunks via RRF (Dense: {stats['dense_count']}, Sparse BM25: {stats['sparse_count']}).",
        details={
            "query": req.query,
            "dense_results": stats["dense_count"],
            "sparse_results": stats["sparse_count"],
            "rrf_k": req.rrf_k,
            "top_k": req.top_k,
            "fused_chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "filename": c.filename,
                    "page": c.page_number,
                    "dense_rank": c.dense_rank,
                    "sparse_rank": c.sparse_rank,
                    "rrf_score": c.rrf_score
                }
                for c in chunks
            ]
        }
    ))

    # -------------------------------------------------------------
    # STEP 2: Corrective RAG (CRAG) Relevance Grading
    # -------------------------------------------------------------
    grades, relevant_count, grade_step = await crag.evaluate_chunks_async(req.query, chunks)
    trace.append(grade_step)

    rewritten_query = None
    crag_triggered = False

    # -------------------------------------------------------------
    # STEP 3: CRAG Self-Correction Loop (if relevant_count < 2)
    # -------------------------------------------------------------
    if req.enable_crag and relevant_count < 2 and len(rtrv.chunks_store) > 1:
        crag_triggered = True
        reason = f"Only {relevant_count} relevant chunk(s) identified (threshold: 2). Reformulating query to enhance retrieval recall."
        rewritten_query, rewrite_step = await crag.rewrite_query_async(req.query, chunks, reason)
        trace.append(rewrite_step)

        # Secondary Hybrid Retrieval Pass with rewritten query
        new_chunks, new_stats = await rtrv.hybrid_search_async(rewritten_query, top_k=req.top_k, rrf_k=req.rrf_k)
        new_grades, new_rel_count, new_grade_step = await crag.evaluate_chunks_async(rewritten_query, new_chunks)

        trace.append(TraceStep(
            step_id=31,
            name="Secondary Hybrid Retrieval (Post-CRAG)",
            status="success" if new_rel_count > 0 else "warning",
            duration_ms=new_stats["duration_ms"] + new_grade_step.duration_ms,
            summary=f"Re-retrieval yielded {len(new_chunks)} chunks ({new_rel_count} relevant).",
            details={
                "rewritten_query": rewritten_query,
                "new_chunks_count": len(new_chunks),
                "relevant_count": new_rel_count,
                "grades": [g.model_dump() for g in new_grades]
            }
        ))

        # Merge new relevant chunks with existing relevant chunks
        existing_relevant = [c for c, g in zip(chunks, grades) if g.is_relevant]
        new_relevant = [c for c, g in zip(new_chunks, new_grades) if g.is_relevant]

        # Combine uniquely by chunk_id
        seen_ids = set()
        merged_chunks = []
        for c in existing_relevant + new_relevant + new_chunks:
            if c.chunk_id not in seen_ids:
                seen_ids.add(c.chunk_id)
                merged_chunks.append(c)
            if len(merged_chunks) >= req.top_k:
                break

        if merged_chunks:
            chunks = merged_chunks
            grades = new_grades

    # Filter to most relevant chunks if we have plenty
    active_chunks = [c for c, g in zip(chunks, grades) if g.is_relevant] if any(g.is_relevant for g in grades) else chunks

    # -------------------------------------------------------------
    # STEPS 4 & 5: Parallel Contradiction Detection & Grounded Generation
    # Both tasks run concurrently via asyncio.gather to slash pipeline latency
    # -------------------------------------------------------------
    async def run_contradiction():
        if not req.enable_contradiction_detection:
            return ContradictionReport(
                detected=False,
                contradictions=[],
                summary="Contradiction detection disabled by user."
            ), None
        return await contra.detect_contradictions_async(req.query, active_chunks)

    async def run_generation():
        return await gen_ver.generate_answer_async(req.query, active_chunks)

    (contra_res, gen_res) = await asyncio.gather(
        run_contradiction(),
        run_generation()
    )

    contradiction_report, contra_step = contra_res
    if contra_step:
        trace.append(contra_step)

    answer, gen_step = gen_res
    trace.append(gen_step)

    # -------------------------------------------------------------
    # STEP 6: Faithfulness Verification Pass
    # -------------------------------------------------------------
    faithfulness_report, verif_step = await gen_ver.verify_faithfulness_async(req.query, answer, active_chunks)
    trace.append(verif_step)

    total_duration_ms = int((time.time() - total_start) * 1000)

    return QueryResponse(
        query=req.query,
        rewritten_query=rewritten_query,
        crag_triggered=crag_triggered,
        answer=answer,
        faithfulness=faithfulness_report,
        contradictions=contradiction_report,
        retrieved_chunks=active_chunks,
        crag_grades=grades,
        trace=trace,
        mode=mode,
        execution_time_ms=total_duration_ms
    )


@app.get("/api/download-project")
async def download_project_zip():
    """Packages the clean codebase (without .venv, data, or .env) as a downloadable ZIP for GitHub."""
    exclude_dirs = {".venv", "venv", "ENV", "__pycache__", ".git", "data"}
    exclude_files = {".env"}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(BASE_DIR):
            dirs[:] = [d for d in sorted(dirs) if d not in exclude_dirs]
            for f in sorted(files):
                if f in exclude_files or f.endswith((".pyc", ".zip")):
                    continue
                full_path = Path(root) / f
                rel_path = full_path.relative_to(BASE_DIR)
                zf.write(full_path, rel_path)

    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="TraceRAG_GitHub_Ready.zip"'
        }
    )


# Mount Static Files and root route
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>TraceRAG API running. Static UI files not yet generated.</h1>")
