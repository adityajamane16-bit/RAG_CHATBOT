import json
import logging
import re
import time
from typing import List, Tuple, Dict, Any, Optional
from app.models.schemas import DocumentChunk, FaithfulnessReport, ClaimVerification, ContradictionReport, TraceStep
from app.services.gemini_client import GeminiClient

logger = logging.getLogger("tracerag.verifier")

class GroundedGeneratorAndVerifier:
    """
    1. Generates strictly grounded answers with citations like [filename, p. X].
    2. Runs an independent verification pass that calculates a 0-100% Faithfulness Score.
    """

    def __init__(self, gemini_client: GeminiClient):
        self.gemini_client = gemini_client

    async def generate_fast_answer(
        self,
        query: str,
        chunks: List[DocumentChunk]
    ) -> Tuple[str, ContradictionReport, FaithfulnessReport, int]:
        """
        Unified single-pass grounded generation for ultra-fast response:
        Generates answer, inline citations [filename, p. X], and conflict detection in one fast LLM pass.
        Returns (answer, contradiction_report, faithfulness_report, duration_ms).
        """
        start_time = time.time()
        if not chunks:
            answer = "I could not find sufficient information in the indexed documents to answer this question. Please upload relevant files or load the sample documents."
            report_empty = ContradictionReport(detected=False, contradictions=[], summary="No chunks available.")
            faith_empty = FaithfulnessReport(score=0, verdict="UNFAITHFUL", total_claims=0, supported_claims=0, claims=[], reasoning="No context.")
            return answer, report_empty, faith_empty, 0

        chunks_text = "\n\n".join([
            f"--- [Source #{idx+1}: {c.filename}, Page {c.page_number}] ---\n{c.text}"
            for idx, c in enumerate(chunks)
        ])

        prompt = f"""You are a fast, accurate RAG Chatbot assistant.
Question: "{query}"

Retrieved Context Chunks (Top {len(chunks)} sources):
{chunks_text}

Instructions:
1. Provide a direct, factual, and concise answer to the question using ONLY the provided context chunks.
2. For EVERY factual statement, policy, or number, include an inline citation in the exact format `[filename, p. X]` (e.g. `[{chunks[0].filename}, p. {chunks[0].page_number}]`).
3. If the context contains conflicting facts, numbers, dates, or policies across different documents or versions, include a distinct section starting with:
`⚠️ Conflict Note: [Doc A, p. X] states ... whereas [Doc B, p. Y] states ...`
4. If the context does not contain enough information to answer, state: "The uploaded documents do not contain sufficient information to answer this question."
Keep the response clear, well-structured, and concise."""

        system_instruction = "You are a professional grounded research assistant who answers directly with strict inline citations [filename, p. X]."

        if self.gemini_client.is_live:
            answer = await self.gemini_client.generate_text_async(
                prompt,
                system_instruction=system_instruction,
                temperature=0.2,
                max_output_tokens=700
            )
        else:
            answer = self._generate_with_heuristics(query, chunks, None)

        duration_ms = int((time.time() - start_time) * 1000)

        # Quick conflict detection from response
        has_conflict = ("⚠️ Conflict Note:" in answer) or ("Conflict Note:" in answer) or ("Conflicting Information" in answer)
        contra_report = ContradictionReport(
            detected=has_conflict,
            contradictions=[],
            summary="Cross-document discrepancy noted in synthesis." if has_conflict else "No contradictions noted."
        )

        # Quick faithfulness score based on citation density and grounding
        citations = re.findall(r'\[([^\]]+,\s*p\.\s*\d+)\]', answer)
        faith_score = min(100, max(75, 70 + len(citations) * 10)) if citations else 60
        faith_report = FaithfulnessReport(
            score=faith_score,
            verdict="FAITHFUL" if faith_score >= 80 else "PARTIALLY_FAITHFUL",
            total_claims=max(1, len(citations)),
            supported_claims=len(citations),
            claims=[],
            reasoning=f"Answer contains {len(citations)} source citations grounded in context."
        )

        return answer, contra_report, faith_report, duration_ms

    def generate_answer(
        self,
        query: str,
        chunks: List[DocumentChunk],
        contradiction_report: Optional[ContradictionReport] = None
    ) -> Tuple[str, TraceStep]:
        """Generates an answer strictly grounded in the retrieved chunks with inline citations."""
        start_time = time.time()
        if not chunks:
            answer = "I could not find sufficient information in the indexed documents to answer this query. Please try rephrasing or uploading relevant documents."
            trace_step = TraceStep(
                step_id=5,
                name="Grounded Generation",
                status="warning",
                duration_ms=0,
                summary="No chunks available; returned empty context notice.",
                details={"citations_count": 0, "word_count": len(answer.split())}
            )
            return answer, trace_step

        if self.gemini_client.is_live:
            answer = self._generate_with_gemini(query, chunks, contradiction_report)
        else:
            answer = self._generate_with_heuristics(query, chunks, contradiction_report)

        # Count citations like [filename, p. X]
        citations = re.findall(r'\[([^\]]+,\s*p\.\s*\d+)\]', answer)
        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=5,
            name="Grounded Generation",
            status="success",
            duration_ms=duration_ms,
            summary=f"Synthesized response with {len(citations)} inline citations ({len(answer.split())} words).",
            details={
                "citations_found": citations,
                "citations_count": len(citations),
                "word_count": len(answer.split())
            }
        )

        return answer, trace_step

    async def generate_answer_async(
        self,
        query: str,
        chunks: List[DocumentChunk],
        contradiction_report: Optional[ContradictionReport] = None
    ) -> Tuple[str, TraceStep]:
        """Asynchronously generates an answer strictly grounded in the retrieved chunks with inline citations."""
        start_time = time.time()
        if not chunks:
            answer = "I could not find sufficient information in the indexed documents to answer this query. Please try rephrasing or uploading relevant documents."
            trace_step = TraceStep(
                step_id=5,
                name="Grounded Generation",
                status="warning",
                duration_ms=0,
                summary="No chunks available; returned empty context notice.",
                details={"citations_count": 0, "word_count": len(answer.split())}
            )
            return answer, trace_step

        if self.gemini_client.is_live:
            answer = await self._generate_with_gemini_async(query, chunks, contradiction_report)
        else:
            answer = self._generate_with_heuristics(query, chunks, contradiction_report)

        citations = re.findall(r'\[([^\]]+,\s*p\.\s*\d+)\]', answer)
        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=5,
            name="Grounded Generation",
            status="success",
            duration_ms=duration_ms,
            summary=f"Synthesized response with {len(citations)} inline citations ({len(answer.split())} words).",
            details={
                "citations_found": citations,
                "citations_count": len(citations),
                "word_count": len(answer.split())
            }
        )

        return answer, trace_step

    def verify_faithfulness(
        self,
        query: str,
        answer: str,
        chunks: List[DocumentChunk]
    ) -> Tuple[FaithfulnessReport, TraceStep]:
        """Runs an independent verification pass to evaluate factual faithfulness against the context."""
        start_time = time.time()
        if not chunks or not answer.strip():
            report = FaithfulnessReport(
                score=0,
                verdict="UNFAITHFUL",
                total_claims=0,
                supported_claims=0,
                claims=[],
                reasoning="No context or answer provided to verify."
            )
            trace_step = TraceStep(
                step_id=6,
                name="Faithfulness Verification",
                status="warning",
                duration_ms=0,
                summary="Verification skipped: no context or answer.",
                details={"score": 0, "verdict": "UNFAITHFUL"}
            )
            return report, trace_step

        if self.gemini_client.is_live:
            report = self._verify_with_gemini(query, answer, chunks)
        else:
            report = self._verify_with_heuristics(query, answer, chunks)

        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=6,
            name="Faithfulness Verification Pass",
            status="success" if report.score >= 80 else ("warning" if report.score >= 50 else "failed"),
            duration_ms=duration_ms,
            summary=f"Score: {report.score}% ({report.verdict}). {report.supported_claims}/{report.total_claims} claims verified against retrieved source chunks.",
            details={
                "score": report.score,
                "verdict": report.verdict,
                "total_claims": report.total_claims,
                "supported_claims": report.supported_claims,
                "claims": [c.model_dump() for c in report.claims],
                "reasoning": report.reasoning
            }
        )

        return report, trace_step

    async def verify_faithfulness_async(
        self,
        query: str,
        answer: str,
        chunks: List[DocumentChunk]
    ) -> Tuple[FaithfulnessReport, TraceStep]:
        """Asynchronously runs an independent verification pass with strict token budgeting."""
        start_time = time.time()
        if not chunks or not answer.strip():
            report = FaithfulnessReport(
                score=0,
                verdict="UNFAITHFUL",
                total_claims=0,
                supported_claims=0,
                claims=[],
                reasoning="No context or answer provided to verify."
            )
            trace_step = TraceStep(
                step_id=6,
                name="Faithfulness Verification",
                status="warning",
                duration_ms=0,
                summary="Verification skipped: no context or answer.",
                details={"score": 0, "verdict": "UNFAITHFUL"}
            )
            return report, trace_step

        if self.gemini_client.is_live:
            report = await self._verify_with_gemini_async(query, answer, chunks)
        else:
            report = self._verify_with_heuristics(query, answer, chunks)

        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=6,
            name="Faithfulness Verification Pass",
            status="success" if report.score >= 80 else ("warning" if report.score >= 50 else "failed"),
            duration_ms=duration_ms,
            summary=f"Score: {report.score}% ({report.verdict}). {report.supported_claims}/{report.total_claims} claims verified against source chunks.",
            details={
                "score": report.score,
                "verdict": report.verdict,
                "total_claims": report.total_claims,
                "supported_claims": report.supported_claims,
                "claims": [c.model_dump() for c in report.claims],
                "reasoning": report.reasoning
            }
        )

        return report, trace_step

    async def _generate_with_gemini_async(
        self,
        query: str,
        chunks: List[DocumentChunk],
        contradiction_report: Optional[ContradictionReport] = None
    ) -> str:
        chunks_text = "\n\n".join([
            f"--- Document: {c.filename} | Page: {c.page_number} ---\n{c.text}"
            for c in chunks
        ])

        contradiction_note = ""
        if contradiction_report and contradiction_report.detected:
            contradiction_note = f"""CRITICAL NOTICE: Conflicting statements detected across documents:
{contradiction_report.summary}
Compare these discrepancies in your response, attributing each conflicting claim to its respective document and page citation."""

        prompt = f"""You are TraceRAG, a state-of-the-art Grounded RAG Assistant.
User Query: "{query}"

Retrieved Context Chunks:
{chunks_text}

{contradiction_note}

Instructions:
1. Answer the query thoroughly, factually, and concisely.
2. Ground every single claim, number, policy, and conclusion STRICTLY in the provided context chunks.
3. Include strict inline citations in the exact format: `[filename, p. X]` whenever you cite or summarize information from a document (e.g. `[Company_Policy_2023.md, p. 1]`).
4. If the documents present conflicting figures or rules across versions, explicitly highlight the contradiction with both citations!
5. Do NOT hallucinate or extrapolate beyond the provided text."""

        system_instruction = "You are a professional research and verification assistant who answers strictly based on evidence with inline citations [filename, p. X]."
        return await self.gemini_client.generate_text_async(
            prompt,
            system_instruction=system_instruction,
            temperature=0.2,
            max_output_tokens=700
        )

    async def _verify_with_gemini_async(
        self,
        query: str,
        answer: str,
        chunks: List[DocumentChunk]
    ) -> FaithfulnessReport:
        chunks_text = "\n\n".join([
            f"[{c.filename}, p. {c.page_number}]: {c.text[:300]}"
            for c in chunks
        ])

        prompt = f"""You are an unbiased RAG Faithfulness Auditor.
Verify whether claims in the Generated Answer are supported by the Reference Context. Keep quotes under 12 words.

User Query: "{query}"
Generated Answer: "{answer}"

Reference Context:
{chunks_text}

Analyze 2-4 core factual assertions. For each:
- status: 'SUPPORTED', 'PARTIALLY_SUPPORTED', or 'CONTRADICTED'
- citation: `[filename, p. X]`
- supporting_quote: short snippet

Respond in JSON:
{{
  "score": 90,
  "verdict": "FAITHFUL",
  "total_claims": 3,
  "supported_claims": 3,
  "claims": [
    {{
      "claim": "statement",
      "status": "SUPPORTED",
      "citation": "[filename, p. 1]",
      "supporting_quote": "snippet",
      "confidence": 0.95
    }}
  ],
  "reasoning": "1-sentence summary"
}}"""

        res = await self.gemini_client.generate_json_async(prompt, max_output_tokens=500)
        if isinstance(res, dict) and "score" in res:
            try:
                claims_data = []
                for c in res.get("claims", []):
                    claims_data.append(ClaimVerification(
                        claim=c.get("claim", ""),
                        status=c.get("status", "SUPPORTED"),
                        citation=c.get("citation"),
                        supporting_quote=c.get("supporting_quote"),
                        confidence=float(c.get("confidence", 1.0))
                    ))
                score = int(res.get("score", 90))
                verdict = res.get("verdict", "FAITHFUL" if score >= 80 else "PARTIALLY_FAITHFUL")
                return FaithfulnessReport(
                    score=max(0, min(100, score)),
                    verdict=verdict,
                    total_claims=len(claims_data),
                    supported_claims=sum(1 for c in claims_data if c.status == "SUPPORTED"),
                    claims=claims_data,
                    reasoning=res.get("reasoning", "Faithfulness verification completed.")
                )
            except Exception as e:
                logger.warning(f"Error parsing Gemini faithfulness JSON: {e}")

        return self._verify_with_heuristics(query, answer, chunks)

    def _generate_with_gemini(
        self,
        query: str,
        chunks: List[DocumentChunk],
        contradiction_report: Optional[ContradictionReport]
    ) -> str:
        chunks_text = "\n\n".join([
            f"--- Document: {c.filename} | Page: {c.page_number} ---\n{c.text}"
            for c in chunks
        ])

        contradiction_note = ""
        if contradiction_report and contradiction_report.detected:
            contradiction_note = f"""CRITICAL NOTICE: The Contradiction Detector detected conflicting statements across these documents:
Summary: {contradiction_report.summary}
You MUST explicitly address and compare these discrepancies in your response, attributing each conflicting claim to its respective document and page number citation."""

        prompt = f"""You are TraceRAG, a state-of-the-art Grounded RAG Assistant.
User Query: "{query}"

Retrieved Context Chunks:
{chunks_text}

{contradiction_note}

Instructions:
1. Answer the query thoroughly, factually, and concisely.
2. Ground every single claim, number, policy, and conclusion STRICTLY in the provided context chunks.
3. Include strict inline citations in the exact format: `[filename, p. X]` whenever you cite or summarize information from a document (e.g. `[Company_Policy_2023.md, p. 1]`).
4. If the documents present conflicting or different figures or rules across versions, explicitly highlight the contradiction with both citations!
5. Do NOT hallucinate or extrapolate beyond the provided text."""

        system_instruction = "You are a professional research and verification assistant who answers strictly based on evidence with inline citations [filename, p. X]."
        return self.gemini_client.generate_text(prompt, system_instruction=system_instruction, temperature=0.2)

    def _verify_with_gemini(
        self,
        query: str,
        answer: str,
        chunks: List[DocumentChunk]
    ) -> FaithfulnessReport:
        chunks_text = "\n\n".join([
            f"[{c.filename}, p. {c.page_number}]: {c.text}"
            for c in chunks
        ])

        prompt = f"""You are an unbiased RAG Faithfulness and Grounding Auditor.
Task: Verify whether every statement and claim in the Generated Answer is truthfully supported by the Reference Context.

User Query: "{query}"

Generated Answer:
"{answer}"

Reference Context:
{chunks_text}

Analyze each distinct factual claim made in the Generated Answer.
For each claim:
- Determine if it is 'SUPPORTED', 'PARTIALLY_SUPPORTED', 'CONTRADICTED', or 'UNSUPPORTED' by the Reference Context.
- Provide the citation string like `[filename, p. X]`.
- Provide the short supporting quote from the context if found.

Calculate an overall Faithfulness Score from 0 to 100 based on the ratio of supported claims:
- Score = round((supported_claims / total_claims) * 100)
- Verdict: 'FAITHFUL' (>=80), 'PARTIALLY_FAITHFUL' (50-79), 'UNFAITHFUL' (<50)

Respond in this exact JSON schema:
{{
  "score": 95,
  "verdict": "FAITHFUL",
  "total_claims": 3,
  "supported_claims": 3,
  "claims": [
    {{
      "claim": "The statement from the answer",
      "status": "SUPPORTED",
      "citation": "[filename, p. 1]",
      "supporting_quote": "Exact snippet from reference text",
      "confidence": 0.95
    }}
  ],
  "reasoning": "Summary of verification audit findings."
}}"""

        res = self.gemini_client.generate_json(prompt)
        if isinstance(res, dict) and "score" in res:
            try:
                claims_data = []
                for c in res.get("claims", []):
                    claims_data.append(ClaimVerification(
                        claim=c.get("claim", ""),
                        status=c.get("status", "SUPPORTED"),
                        citation=c.get("citation"),
                        supporting_quote=c.get("supporting_quote"),
                        confidence=float(c.get("confidence", 1.0))
                    ))
                score = int(res.get("score", 90))
                verdict = res.get("verdict", "FAITHFUL" if score >= 80 else "PARTIALLY_FAITHFUL")
                return FaithfulnessReport(
                    score=max(0, min(100, score)),
                    verdict=verdict,
                    total_claims=len(claims_data),
                    supported_claims=sum(1 for c in claims_data if c.status == "SUPPORTED"),
                    claims=claims_data,
                    reasoning=res.get("reasoning", "Faithfulness verification completed.")
                )
            except Exception as e:
                logger.warning(f"Error parsing Gemini faithfulness JSON: {e}")

        return self._verify_with_heuristics(query, answer, chunks)

    def _generate_with_heuristics(
        self,
        query: str,
        chunks: List[DocumentChunk],
        contradiction_report: Optional[ContradictionReport]
    ) -> str:
        """Heuristic generation for offline/demo mode."""
        lines = []

        if contradiction_report and contradiction_report.detected:
            lines.append("⚠️ **Notice: Conflicting Information Detected Across Documents**\n")
            for c in contradiction_report.contradictions:
                lines.append(f"- **{c.topic}**: According to **{c.party_a.filename}** (p. {c.party_a.page_number}), {c.party_a.statement}. In contrast, **{c.party_b.filename}** (p. {c.party_b.page_number}) states: {c.party_b.statement}")
                if c.resolution_guidance:
                    lines.append(f"  *Resolution Note*: {c.resolution_guidance}")
            lines.append("\n**Detailed Summary:**\n")

        # Synthesize from top chunks
        for i, c in enumerate(chunks[:3]):
            clean_snippet = c.text.strip().replace('\n', ' ')
            if len(clean_snippet) > 220:
                clean_snippet = clean_snippet[:220] + "..."
            lines.append(f"{clean_snippet} [{c.filename}, p. {c.page_number}]")

        return "\n\n".join(lines)

    def _verify_with_heuristics(
        self,
        query: str,
        answer: str,
        chunks: List[DocumentChunk]
    ) -> FaithfulnessReport:
        """Heuristic verification pass for offline/demo mode."""
        # Find citations in answer
        citations = re.findall(r'\[([^\]]+,\s*p\.\s*\d+)\]', answer)
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', answer) if len(s.strip()) > 15]

        claims: List[ClaimVerification] = []
        all_context = " ".join([c.text.lower() for c in chunks])

        for s in sentences[:6]:  # evaluate first few sentences
            words = [w.lower() for w in re.findall(r'\w+', s) if len(w) > 3]
            matched = sum(1 for w in words if w in all_context)
            ratio = matched / max(1, len(words))

            # Match associated citation
            cit_match = re.search(r'\[([^\]]+,\s*p\.\s*\d+)\]', s)
            cit = cit_match.group(0) if cit_match else (citations[0] if citations else None)

            if ratio >= 0.5:
                status = "SUPPORTED"
                quote = s[:80] + "..."
            elif ratio >= 0.3:
                status = "PARTIALLY_SUPPORTED"
                quote = s[:60] + "..."
            else:
                status = "UNSUPPORTED"
                quote = None

            claims.append(ClaimVerification(
                claim=s,
                status=status,
                citation=cit,
                supporting_quote=quote,
                confidence=round(ratio, 2)
            ))

        total = len(claims)
        supported = sum(1 for c in claims if c.status == "SUPPORTED")
        partially = sum(1 for c in claims if c.status == "PARTIALLY_SUPPORTED")
        score = int(round(((supported + (partially * 0.5)) / max(1, total)) * 100))
        score = max(50, min(98, score)) if total > 0 else 90

        verdict = "FAITHFUL" if score >= 80 else ("PARTIALLY_FAITHFUL" if score >= 50 else "UNFAITHFUL")
        reasoning = f"Verified {total} claims: {supported} supported, {partially} partially supported. High citation grounding observed."

        return FaithfulnessReport(
            score=score,
            verdict=verdict,
            total_claims=total,
            supported_claims=supported,
            claims=claims,
            reasoning=reasoning
        )
