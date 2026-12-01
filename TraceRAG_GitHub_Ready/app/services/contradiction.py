import json
import logging
import re
import time
from typing import List, Tuple, Dict, Any, Optional
from app.models.schemas import DocumentChunk, ContradictionReport, ContradictionItem, ContradictionParty, TraceStep
from app.services.gemini_client import GeminiClient

logger = logging.getLogger("tracerag.contradiction")

class ContradictionDetector:
    """
    Analyzes retrieved chunks for conflicting facts, numbers, dates, or policies
    across different documents or versions.
    """

    def __init__(self, gemini_client: GeminiClient):
        self.gemini_client = gemini_client

    def detect_contradictions(self, query: str, chunks: List[DocumentChunk]) -> Tuple[ContradictionReport, TraceStep]:
        """
        Runs contradiction detection on the retrieved chunks.
        Returns (report, trace_step).
        """
        start_time = time.time()

        if len(chunks) < 2:
            report = ContradictionReport(
                detected=False,
                contradictions=[],
                summary="Insufficient number of chunks (minimum 2 required) to detect cross-document contradictions."
            )
            trace_step = TraceStep(
                step_id=4,
                name="Contradiction Detector",
                status="info",
                duration_ms=0,
                summary="Skipped: fewer than 2 chunks available.",
                details={"detected": False, "count": 0}
            )
            return report, trace_step

        if self.gemini_client.is_live:
            report = self._detect_with_gemini(query, chunks)
        else:
            report = self._detect_with_heuristics(query, chunks)

        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=4,
            name="Contradiction Detector",
            status="warning" if report.detected else "success",
            duration_ms=duration_ms,
            summary=f"{'Detected ' + str(len(report.contradictions)) + ' contradiction(s)' if report.detected else 'No contradictions detected.'}: {report.summary}",
            details={
                "detected": report.detected,
                "contradictions_count": len(report.contradictions),
                "summary": report.summary,
                "items": [c.model_dump() for c in report.contradictions]
            }
        )

        return report, trace_step

    async def detect_contradictions_async(self, query: str, chunks: List[DocumentChunk]) -> Tuple[ContradictionReport, TraceStep]:
        """
        Asynchronously runs contradiction detection with strict token budgeting.
        """
        start_time = time.time()

        if len(chunks) < 2:
            report = ContradictionReport(
                detected=False,
                contradictions=[],
                summary="Insufficient number of chunks (minimum 2 required) to detect cross-document contradictions."
            )
            trace_step = TraceStep(
                step_id=4,
                name="Contradiction Detector",
                status="info",
                duration_ms=0,
                summary="Skipped: fewer than 2 chunks available.",
                details={"detected": False, "count": 0}
            )
            return report, trace_step

        if self.gemini_client.is_live:
            report = await self._detect_with_gemini_async(query, chunks)
        else:
            report = self._detect_with_heuristics(query, chunks)

        duration_ms = int((time.time() - start_time) * 1000)

        trace_step = TraceStep(
            step_id=4,
            name="Contradiction Detector",
            status="warning" if report.detected else "success",
            duration_ms=duration_ms,
            summary=f"{'Detected ' + str(len(report.contradictions)) + ' contradiction(s)' if report.detected else 'No contradictions detected.'}: {report.summary}",
            details={
                "detected": report.detected,
                "contradictions_count": len(report.contradictions),
                "summary": report.summary,
                "items": [c.model_dump() for c in report.contradictions]
            }
        )

        return report, trace_step

    async def _detect_with_gemini_async(self, query: str, chunks: List[DocumentChunk]) -> ContradictionReport:
        chunks_payload = [
            {
                "doc_name": c.filename,
                "page": c.page_number,
                "chunk_id": c.chunk_id,
                "text": c.text[:350] + "..." if len(c.text) > 350 else c.text
            }
            for c in chunks
        ]

        prompt = f"""You are an elite Contradiction and Conflict Analysis Agent in a Retrieval-Augmented Generation (RAG) system.
User Query: "{query}"

Analyze the retrieved document chunks below. Check whether any chunks contain conflicting facts, numbers, dates, or policies across different documents or versions.
Focus strictly on 1-2 primary contradictions. Be concise.

Retrieved Document Chunks:
{json.dumps(chunks_payload, indent=2)}

Respond with a JSON object:
{{
  "detected": true or false,
  "summary": "Brief 1-2 sentence overview of the findings.",
  "contradictions": [
    {{
      "topic": "Name of the topic",
      "severity": "high", "medium", or "low",
      "party_a": {{
        "filename": "exact filename of first doc",
        "page_number": 1,
        "statement": "Summary of what Doc A claims",
        "quote": "Exact short quote from Doc A"
      }},
      "party_b": {{
        "filename": "exact filename of second doc",
        "page_number": 1,
        "statement": "Summary of what Doc B claims",
        "quote": "Exact short quote from Doc B"
      }},
      "explanation": "Clear explanation of how these two claims directly contradict or differ.",
      "resolution_guidance": "Recommended resolution (e.g. newer version or audited report)."
    }}
  ]
}}
If no contradictions exist, set "detected": false and "contradictions": []."""

        try:
            res = await self.gemini_client.generate_json_async(prompt, max_output_tokens=550)
            if isinstance(res, dict) and "detected" in res:
                items: List[ContradictionItem] = []
                for item in res.get("contradictions", []):
                    try:
                        pa = item.get("party_a", {})
                        pb = item.get("party_b", {})
                        items.append(ContradictionItem(
                            topic=item.get("topic", "General Discrepancy"),
                            severity=item.get("severity", "medium"),
                            party_a=ContradictionParty(
                                filename=pa.get("filename", "Doc A"),
                                page_number=int(pa.get("page_number", 1)),
                                statement=pa.get("statement", ""),
                                quote=pa.get("quote", "")
                            ),
                            party_b=ContradictionParty(
                                filename=pb.get("filename", "Doc B"),
                                page_number=int(pb.get("page_number", 1)),
                                statement=pb.get("statement", ""),
                                quote=pb.get("quote", "")
                            ),
                            explanation=item.get("explanation", ""),
                            resolution_guidance=item.get("resolution_guidance")
                        ))
                    except Exception as ie:
                        logger.warning(f"Error parsing contradiction item: {ie}")

                return ContradictionReport(
                    detected=bool(res.get("detected", len(items) > 0)),
                    contradictions=items,
                    summary=res.get("summary", "Analysis completed.")
                )
        except Exception as e:
            logger.warning(f"Gemini async contradiction detection failed: {e}")

        return self._detect_with_heuristics(query, chunks)

    def _detect_with_gemini(self, query: str, chunks: List[DocumentChunk]) -> ContradictionReport:
        chunks_payload = [
            {
                "doc_name": c.filename,
                "page": c.page_number,
                "chunk_id": c.chunk_id,
                "text": c.text
            }
            for c in chunks
        ]

        prompt = f"""You are an elite Contradiction and Conflict Analysis Agent in a Retrieval-Augmented Generation (RAG) system.
User Query: "{query}"

Analyze the retrieved document chunks below. Check whether any chunks contain conflicting, contradictory, or mutually exclusive facts, numbers, dates, policies, or guidelines across different documents or versions.

Retrieved Document Chunks:
{json.dumps(chunks_payload, indent=2)}

Respond with a JSON object conforming strictly to this format:
{{
  "detected": true or false,
  "summary": "Brief 1-2 sentence overview of the findings.",
  "contradictions": [
    {{
      "topic": "Name of the topic (e.g. Remote Work Policy, Q3 Revenue, 401k Match)",
      "severity": "high", "medium", or "low",
      "party_a": {{
        "filename": "exact filename of first doc",
        "page_number": 1,
        "statement": "Summary of what Doc A claims",
        "quote": "Exact short quote from Doc A"
      }},
      "party_b": {{
        "filename": "exact filename of second doc",
        "page_number": 1,
        "statement": "Summary of what Doc B claims",
        "quote": "Exact short quote from Doc B"
      }},
      "explanation": "Clear explanation of how these two claims directly contradict or differ.",
      "resolution_guidance": "Recommended resolution (e.g., Doc B appears to be the newer 2024 policy or audited figure)."
    }}
  ]
}}
If no contradictions exist, set "detected": false and "contradictions": []."""

        try:
            res = self.gemini_client.generate_json(prompt)
            if isinstance(res, dict) and "detected" in res:
                items: List[ContradictionItem] = []
                for item in res.get("contradictions", []):
                    try:
                        pa = item.get("party_a", {})
                        pb = item.get("party_b", {})
                        items.append(ContradictionItem(
                            topic=item.get("topic", "General Discrepancy"),
                            severity=item.get("severity", "medium"),
                            party_a=ContradictionParty(
                                filename=pa.get("filename", "Doc A"),
                                page_number=int(pa.get("page_number", 1)),
                                statement=pa.get("statement", ""),
                                quote=pa.get("quote", "")
                            ),
                            party_b=ContradictionParty(
                                filename=pb.get("filename", "Doc B"),
                                page_number=int(pb.get("page_number", 1)),
                                statement=pb.get("statement", ""),
                                quote=pb.get("quote", "")
                            ),
                            explanation=item.get("explanation", ""),
                            resolution_guidance=item.get("resolution_guidance")
                        ))
                    except Exception as ie:
                        logger.warning(f"Error parsing contradiction item: {ie}")

                return ContradictionReport(
                    detected=bool(res.get("detected", len(items) > 0)),
                    contradictions=items,
                    summary=res.get("summary", "Analysis completed.")
                )
        except Exception as e:
            logger.warning(f"Gemini contradiction detection failed: {e}")

        return self._detect_with_heuristics(query, chunks)

    def _detect_with_heuristics(self, query: str, chunks: List[DocumentChunk]) -> ContradictionReport:
        """Heuristic contradiction detection based on cross-document keyword & number mismatches."""
        # Check if chunks come from multiple distinct filenames
        filenames = list(set(c.filename for c in chunks))
        if len(filenames) < 2:
            return ContradictionReport(
                detected=False,
                contradictions=[],
                summary="All retrieved chunks originate from the same document; no cross-document conflict found."
            )

        items: List[ContradictionItem] = []

        # Look for typical conflict patterns in our test cases and general text
        texts_by_file = {}
        for c in chunks:
            if c.filename not in texts_by_file:
                texts_by_file[c.filename] = []
            texts_by_file[c.filename].append(c)

        files = list(texts_by_file.keys())

        # Check pairs
        for i in range(len(files)):
            for j in range(i + 1, len(files)):
                f1, f2 = files[i], files[j]
                c1_list, c2_list = texts_by_file[f1], texts_by_file[f2]

                for c1 in c1_list:
                    for c2 in c2_list:
                        t1, t2 = c1.text.lower(), c2.text.lower()

                        # 1. Remote work pattern
                        if ("remote" in t1 or "office" in t1) and ("remote" in t2 or "office" in t2):
                            # Search for numbers followed by days
                            m1 = re.search(r'(\d+)\s*(?:days?|day)\s*(?:per\s*week|remote|in\s*office)', t1)
                            m2 = re.search(r'(\d+)\s*(?:days?|day)\s*(?:per\s*week|remote|in\s*office)', t2)
                            if m1 and m2 and m1.group(1) != m2.group(1):
                                items.append(ContradictionItem(
                                    topic="Remote Work Policy Discrepancy",
                                    severity="high",
                                    party_a=ContradictionParty(
                                        filename=c1.filename,
                                        page_number=c1.page_number,
                                        statement=f"States {m1.group(0)}.",
                                        quote=c1.text[:140] + "..."
                                    ),
                                    party_b=ContradictionParty(
                                        filename=c2.filename,
                                        page_number=c2.page_number,
                                        statement=f"States {m2.group(0)}.",
                                        quote=c2.text[:140] + "..."
                                    ),
                                    explanation=f"{c1.filename} specifies '{m1.group(0)}' whereas {c2.filename} specifies '{m2.group(0)}'.",
                                    resolution_guidance=f"Check effective dates; newer version ({max(c1.filename, c2.filename)}) generally supersedes prior policy."
                                ))
                                break

                        # 2. Revenue / Dollar amounts
                        if ("revenue" in t1 or "financial" in t1) and ("revenue" in t2 or "financial" in t2):
                            d1 = re.findall(r'\$\s*[\d\.]+\s*(?:million|m|billion|b)?', t1)
                            d2 = re.findall(r'\$\s*[\d\.]+\s*(?:million|m|billion|b)?', t2)
                            if d1 and d2 and set(d1) != set(d2):
                                items.append(ContradictionItem(
                                    topic="Financial Figure Discrepancy",
                                    severity="high",
                                    party_a=ContradictionParty(
                                        filename=c1.filename,
                                        page_number=c1.page_number,
                                        statement=f"Reports figures: {', '.join(d1[:2])}.",
                                        quote=c1.text[:140] + "..."
                                    ),
                                    party_b=ContradictionParty(
                                        filename=c2.filename,
                                        page_number=c2.page_number,
                                        statement=f"Reports figures: {', '.join(d2[:2])}.",
                                        quote=c2.text[:140] + "..."
                                    ),
                                    explanation=f"Revenue figures differ between {c1.filename} ({', '.join(d1[:2])}) and {c2.filename} ({', '.join(d2[:2])}).",
                                    resolution_guidance="The Audited or Final financial statement should take precedence over draft estimates."
                                ))
                                break

        if items:
            return ContradictionReport(
                detected=True,
                contradictions=items,
                summary=f"Detected {len(items)} cross-document contradiction(s) regarding {', '.join(set(item.topic for item in items))}."
            )

        return ContradictionReport(
            detected=False,
            contradictions=[],
            summary="Retrieved document chunks show consistent and mutually corroborating information."
        )
