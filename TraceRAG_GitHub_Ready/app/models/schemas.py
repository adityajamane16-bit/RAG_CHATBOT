from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class ChunkMetadata(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    total_pages: int
    char_count: int

class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    total_pages: int
    text: str
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rrf_score: Optional[float] = None

class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    page_count: int
    chunk_count: int
    file_size_kb: float
    created_at: str

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3
    rrf_k: int = 60
    enable_crag: bool = False
    enable_contradiction_detection: bool = True
    fast_mode: bool = True
    api_key: Optional[str] = None
    model: Optional[str] = "gemini-3.8-flash"

class CRAGGrade(BaseModel):
    chunk_id: str
    filename: str
    page_number: int
    is_relevant: bool
    relevance_score: float = Field(ge=0.0, le=1.0)
    reason: str

class ContradictionParty(BaseModel):
    filename: str
    page_number: int
    statement: str
    quote: str

class ContradictionItem(BaseModel):
    topic: str
    severity: str = "medium"  # low, medium, high
    party_a: ContradictionParty
    party_b: ContradictionParty
    explanation: str
    resolution_guidance: Optional[str] = None

class ContradictionReport(BaseModel):
    detected: bool
    contradictions: List[ContradictionItem] = []
    summary: str

class ClaimVerification(BaseModel):
    claim: str
    status: str  # SUPPORTED, PARTIALLY_SUPPORTED, CONTRADICTED, UNSUPPORTED
    citation: Optional[str] = None
    supporting_quote: Optional[str] = None
    confidence: float = 1.0

class FaithfulnessReport(BaseModel):
    score: int = Field(ge=0, le=100)
    verdict: str  # FAITHFUL, PARTIALLY_FAITHFUL, UNFAITHFUL
    total_claims: int
    supported_claims: int
    claims: List[ClaimVerification] = []
    reasoning: str

class TraceStep(BaseModel):
    step_id: int
    name: str
    status: str  # "success", "warning", "info", "failed"
    duration_ms: int
    summary: str
    details: Dict[str, Any]

class QueryResponse(BaseModel):
    query: str
    rewritten_query: Optional[str] = None
    crag_triggered: bool = False
    answer: str
    faithfulness: FaithfulnessReport
    contradictions: ContradictionReport
    retrieved_chunks: List[DocumentChunk]
    crag_grades: List[CRAGGrade]
    trace: List[TraceStep]
    mode: str  # "live_gemini" or "demo_fallback"
    execution_time_ms: int

class ApiKeyStatusResponse(BaseModel):
    valid: bool
    message: str
    model: str
