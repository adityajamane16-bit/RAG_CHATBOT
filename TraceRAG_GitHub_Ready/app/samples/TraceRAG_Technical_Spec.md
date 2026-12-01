# TraceRAG Architecture & Technical Specification

## 1. Overview
TraceRAG is an enterprise-grade, self-correcting, contradiction-aware RAG studio. Unlike traditional black-box RAG pipelines, TraceRAG provides complete transparent observability across every phase of retrieval, evaluation, reasoning, and verification.

## 2. Hybrid Retrieval with Reciprocal Rank Fusion (RRF)
TraceRAG integrates dense semantic representations (generated using `text-embedding-004` and indexed into ChromaDB) with sparse keyword indices (using BM25Okapi).
To reconcile differing scale and distribution between dense cosine similarity and sparse BM25 scores, Reciprocal Rank Fusion (RRF) evaluates:

RRF_Score(d) = sum( 1 / (k + rank_m(d)) )

where k = 60 is the smoothing parameter preventing high-rank dominance.

## 3. Corrective RAG (CRAG) Self-Correction Loop
Before passing retrieved chunks into generation, TraceRAG activates a fast relevance grading pass using Gemini 3.8 Flash.
If the count of relevant chunks falls below the threshold (threshold = 2), the system dynamically reformulates the query by expanding synonyms and clarifying context, triggering a secondary hybrid retrieval pass.

## 4. Contradiction & Temporal Conflict Engine
When documents describe different policies (e.g. 2023 vs 2024 handbook) or financial states (preliminary draft vs audited financials), TraceRAG flags the discrepancy, identifying the conflicting claims, source files, page citations, and suggested precedence.

## 5. Grounded Generation & Faithfulness Verification
Every statement in the synthesized answer requires strict inline citations `[filename, p. X]`.
An independent verification pass breaks the answer into atomic factual claims, evaluates each against retrieved context chunks, and computes a 0-100% Faithfulness Score.
