import json
import logging
import re
import time
from typing import List, Tuple, Dict, Any, Optional
from app.models.schemas import DocumentChunk, CRAGGrade, TraceStep
from app.services.gemini_client import GeminiClient

logger = logging.getLogger("tracerag.crag")

class CRAGEvaluator:
    """
    Corrective RAG (CRAG) Evaluator:
    1. Grades the relevance of each retrieved chunk against the user query.
    2. If fewer than 2 chunks are relevant, triggers query rewriting and re-retrieval.
    """

    def __init__(self, gemini_client: GeminiClient):
        self.gemini_client = gemini_client

    def evaluate_chunks(self, query: str, chunks: List[DocumentChunk]) -> Tuple[List[CRAGGrade], int, TraceStep]:
        """
        Grades the relevance of each chunk.
        Returns (grades, relevant_count, trace_step).
        """
        start_time = time.time()
        if not chunks:
            trace_step = TraceStep(
                step_id=2,
                name="CRAG Relevance Grading",
                status="warning",
                duration_ms=0,
                summary="No chunks available to evaluate.",
                details={"grades": [], "relevant_count": 0}
            )
            return [], 0, trace_step

        grades: List[CRAGGrade] = []

        if self.gemini_client.is_live:
            grades = self._evaluate_with_gemini(query, chunks)
        else:
            grades = self._evaluate_with_heuristics(query, chunks)

        relevant_count = sum(1 for g in grades if g.is_relevant)
        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=2,
            name="CRAG Relevance Grading",
            status="success" if relevant_count >= 2 else "warning",
            duration_ms=duration_ms,
            summary=f"Graded {len(chunks)} chunks: {relevant_count} relevant, {len(chunks) - relevant_count} irrelevant.",
            details={
                "evaluated_count": len(chunks),
                "relevant_count": relevant_count,
                "irrelevant_count": len(chunks) - relevant_count,
                "grades": [g.model_dump() for g in grades]
            }
        )

        return grades, relevant_count, trace_step

    async def evaluate_chunks_async(self, query: str, chunks: List[DocumentChunk]) -> Tuple[List[CRAGGrade], int, TraceStep]:
        """
        High-performance asynchronous CRAG evaluator:
        Uses fast confidence gating (CRAG paper Correct/Ambiguous/Incorrect classification).
        If top chunks exhibit high retrieval confidence (keywords & dense match), evaluates in <2ms.
        If confidence is borderline/low, delegates to async Gemini with strict token limits.
        """
        start_time = time.time()
        if not chunks:
            trace_step = TraceStep(
                step_id=2,
                name="CRAG Relevance Grading",
                status="warning",
                duration_ms=0,
                summary="No chunks available to evaluate.",
                details={"grades": [], "relevant_count": 0}
            )
            return [], 0, trace_step

        # Fast confidence check (lexical overlap + retrieval rank)
        query_words = set(w.lower() for w in re.findall(r'\w+', query) if len(w) > 2)
        heuristic_grades = self._evaluate_with_heuristics(query, chunks)
        heuristic_rel_count = sum(1 for g in heuristic_grades if g.is_relevant)

        # High confidence band: if >= 2 chunks have high confidence (overlap with query keywords + strong RRF)
        is_high_confidence = heuristic_rel_count >= 2 and any(g.relevance_score >= 0.50 for g in heuristic_grades)

        if is_high_confidence or not self.gemini_client.is_live:
            grades = heuristic_grades
            duration_ms = int((time.time() - start_time) * 1000)
            trace_step = TraceStep(
                step_id=2,
                name="CRAG Relevance Grading (Fast-Path)",
                status="success",
                duration_ms=duration_ms,
                summary=f"High-confidence match: {heuristic_rel_count}/{len(chunks)} chunks verified relevant in {duration_ms}ms (Correct CRAG band).",
                details={
                    "mode": "fast_path_confidence_gate",
                    "evaluated_count": len(chunks),
                    "relevant_count": heuristic_rel_count,
                    "grades": [g.model_dump() for g in grades]
                }
            )
            return grades, heuristic_rel_count, trace_step

        # Ambiguous / Low confidence band: run async Gemini with token budgeting
        grades = await self._evaluate_with_gemini_async(query, chunks)
        relevant_count = sum(1 for g in grades if g.is_relevant)
        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=2,
            name="CRAG Relevance Grading",
            status="success" if relevant_count >= 2 else "warning",
            duration_ms=duration_ms,
            summary=f"Graded {len(chunks)} chunks: {relevant_count} relevant, {len(chunks) - relevant_count} irrelevant.",
            details={
                "mode": "gemini_async_grading",
                "evaluated_count": len(chunks),
                "relevant_count": relevant_count,
                "irrelevant_count": len(chunks) - relevant_count,
                "grades": [g.model_dump() for g in grades]
            }
        )
        return grades, relevant_count, trace_step

    async def rewrite_query_async(self, query: str, current_chunks: List[DocumentChunk], reason: str) -> Tuple[str, TraceStep]:
        """
        Asynchronously rewrites the query using Gemini with token budgeting.
        """
        start_time = time.time()
        rewritten_query = query

        if self.gemini_client.is_live:
            prompt = f"""You are a specialized query rewriter in a Corrective RAG (CRAG) pipeline.
The user query '{query}' failed to retrieve sufficient relevant context from the document knowledge base.
Reason for rewrite: {reason}

Analyze the query intent and produce an expanded, semantically rich query that includes key synonyms, alternate terms, and clear entity descriptions without boolean operators.
Output ONLY the rewritten search query text, max 10 words, nothing else."""

            rewritten = await self.gemini_client.generate_text_async(prompt, temperature=0.3, max_output_tokens=60)
            if rewritten and len(rewritten.strip()) > 3:
                rewritten_query = rewritten.strip().strip('"').strip("'")
        else:
            rewritten_query = f"{query} details overview specifications policy summary"

        duration_ms = int((time.time() - start_time) * 1000)
        trace_step = TraceStep(
            step_id=3,
            name="CRAG Query Reformulation",
            status="info",
            duration_ms=duration_ms,
            summary=f"Rewrote query: '{query}' -> '{rewritten_query}'",
            details={
                "original_query": query,
                "rewritten_query": rewritten_query,
                "trigger_reason": reason
            }
        )
        return rewritten_query, trace_step

    async def _evaluate_with_gemini_async(self, query: str, chunks: List[DocumentChunk]) -> List[CRAGGrade]:
        """Uses Gemini asynchronously with structured JSON output and tight token limits."""
        chunks_payload = [
            {
                "chunk_id": c.chunk_id,
                "filename": c.filename,
                "page": c.page_number,
                "text": c.text[:220] + "..." if len(c.text) > 220 else c.text
            }
            for c in chunks
        ]

        prompt = f"""You are a strict relevance evaluator in a Corrective RAG (CRAG) system.
User Query: "{query}"

Evaluate each retrieved document chunk below for direct factual relevance. Keep reasons under 10 words.

Document Chunks:
{json.dumps(chunks_payload, indent=2)}

Return JSON:
{{
  "evaluations": [
    {{
      "chunk_id": "...",
      "is_relevant": true or false,
      "relevance_score": 0.0 to 1.0,
      "reason": "short explanation"
    }}
  ]
}}"""

        res = await self.gemini_client.generate_json_async(prompt, max_output_tokens=350)
        evals = res.get("evaluations", []) if isinstance(res, dict) else []
        eval_map = {e.get("chunk_id"): e for e in evals if isinstance(e, dict)}

        grades: List[CRAGGrade] = []
        for c in chunks:
            e = eval_map.get(c.chunk_id)
            if e:
                is_rel = bool(e.get("is_relevant", False))
                score = float(e.get("relevance_score", 0.7 if is_rel else 0.2))
                reason = str(e.get("reason", f"Graded by {getattr(self.gemini_client, 'model_name', 'Gemini')}."))
            else:
                is_rel = True
                score = 0.6
                reason = "Presumed relevant by default."

            grades.append(CRAGGrade(
                chunk_id=c.chunk_id,
                filename=c.filename,
                page_number=c.page_number,
                is_relevant=is_rel,
                relevance_score=max(0.0, min(1.0, score)),
                reason=reason
            ))

        return grades

    def rewrite_query(self, query: str, current_chunks: List[DocumentChunk], reason: str) -> Tuple[str, TraceStep]:
        """
        Rewrites the query using Gemini to expand keywords, clarify intent, or resolve ambiguity.
        """
        start_time = time.time()
        rewritten_query = query

        if self.gemini_client.is_live:
            prompt = f"""You are a specialized query rewriter in a Corrective RAG (CRAG) pipeline.
The user query '{query}' failed to retrieve sufficient relevant context from the document knowledge base.
Reason for rewrite: {reason}

Analyze the query intent and produce an expanded, semantically rich query that includes key synonyms, alternate terms, and clear entity descriptions without boolean operators.
Output ONLY the rewritten search query text, nothing else."""

            rewritten = self.gemini_client.generate_text(prompt, temperature=0.3)
            if rewritten and len(rewritten.strip()) > 3:
                # Remove quotes if wrapped
                rewritten_query = rewritten.strip().strip('"').strip("'")
        else:
            # Heuristic rewrite: expand with contextual search terms
            words = [w for w in re.findall(r'\w+', query) if len(w) > 3]
            rewritten_query = f"{query} details overview specifications policy summary"

        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=3,
            name="CRAG Query Reformulation",
            status="info",
            duration_ms=duration_ms,
            summary=f"Rewrote query: '{query}' -> '{rewritten_query}'",
            details={
                "original_query": query,
                "rewritten_query": rewritten_query,
                "trigger_reason": reason
            }
        )

        return rewritten_query, trace_step

    def _evaluate_with_gemini(self, query: str, chunks: List[DocumentChunk]) -> List[CRAGGrade]:
        """Uses Gemini 2.5 Flash with structured JSON output to grade chunks."""
        chunks_payload = [
            {
                "chunk_id": c.chunk_id,
                "filename": c.filename,
                "page": c.page_number,
                "text": c.text[:300] + "..." if len(c.text) > 300 else c.text
            }
            for c in chunks
        ]

        prompt = f"""You are a strict relevance evaluator in a Corrective RAG (CRAG) system.
User Query: "{query}"

Evaluate each retrieved document chunk below. Decide whether it contains useful, directly relevant factual information to answer or clarify the user query.

Document Chunks:
{json.dumps(chunks_payload, indent=2)}

Return a JSON object in this exact schema:
{{
  "evaluations": [
    {{
      "chunk_id": "...",
      "is_relevant": true or false,
      "relevance_score": 0.0 to 1.0,
      "reason": "1-sentence explanation of why it is relevant or not"
    }}
  ]
}}"""

        res = self.gemini_client.generate_json(prompt)
        evals = res.get("evaluations", []) if isinstance(res, dict) else []
        eval_map = {e.get("chunk_id"): e for e in evals if isinstance(e, dict)}

        grades: List[CRAGGrade] = []
        for c in chunks:
            e = eval_map.get(c.chunk_id)
            if e:
                is_rel = bool(e.get("is_relevant", False))
                score = float(e.get("relevance_score", 0.7 if is_rel else 0.2))
                reason = str(e.get("reason", f"Graded by {getattr(self.gemini_client, 'model_name', 'Gemini 3.8 Flash')}."))
            else:
                # Fallback grade if omitted in JSON
                is_rel = True
                score = 0.6
                reason = "Presumed relevant by default."

            grades.append(CRAGGrade(
                chunk_id=c.chunk_id,
                filename=c.filename,
                page_number=c.page_number,
                is_relevant=is_rel,
                relevance_score=max(0.0, min(1.0, score)),
                reason=reason
            ))

        return grades

    def _evaluate_with_heuristics(self, query: str, chunks: List[DocumentChunk]) -> List[CRAGGrade]:
        """Heuristic relevance evaluation when in offline/demo mode."""
        query_words = set(w.lower() for w in re.findall(r'\w+', query) if len(w) > 2)
        grades: List[CRAGGrade] = []

        for c in chunks:
            text_lower = c.text.lower()
            matched_words = [w for w in query_words if w in text_lower]
            overlap_ratio = len(matched_words) / max(1, len(query_words))

            # Factor in RRF or dense score if available
            combined_metric = overlap_ratio * 0.7 + (c.dense_score or 0.5) * 0.3
            is_rel = combined_metric >= 0.25

            score = round(max(0.05, min(0.98, combined_metric)), 2)
            if is_rel:
                reason = f"Contains keywords ({', '.join(matched_words[:3])}) matching user query."
            else:
                reason = "Lacks key thematic terms from the user query."

            grades.append(CRAGGrade(
                chunk_id=c.chunk_id,
                filename=c.filename,
                page_number=c.page_number,
                is_relevant=is_rel,
                relevance_score=score,
                reason=reason
            ))

        return grades
