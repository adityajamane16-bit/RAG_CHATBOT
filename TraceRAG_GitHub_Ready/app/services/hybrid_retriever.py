import os
import re
import time
from typing import List, Dict, Optional, Tuple, Any
import chromadb
from rank_bm25 import BM25Okapi
from app.config import CHROMA_DIR, DEFAULT_RRF_K
from app.models.schemas import DocumentChunk, DocumentInfo
from app.services.gemini_client import GeminiClient

class HybridRetriever:
    """
    Combines dense semantic search (ChromaDB) and sparse keyword search (BM25)
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, gemini_client: GeminiClient):
        self.gemini_client = gemini_client
        self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.chroma_client.get_or_create_collection(
            name="tracerag_chunks",
            metadata={"hnsw:space": "cosine"}
        )
        self.chunks_store: Dict[str, DocumentChunk] = {}
        self.documents_store: Dict[str, DocumentInfo] = {}
        self.bm25: Optional[BM25Okapi] = None
        self.bm25_chunk_ids: List[str] = []
        self._load_existing_from_chroma()

    def _load_existing_from_chroma(self):
        """Loads metadata from existing ChromaDB collection into in-memory stores."""
        try:
            count = self.collection.count()
            if count > 0:
                data = self.collection.get(include=["documents", "metadatas"])
                ids = data["ids"]
                documents = data["documents"]
                metadatas = data["metadatas"]

                for cid, doc_text, meta in zip(ids, documents, metadatas):
                    chunk = DocumentChunk(
                        chunk_id=cid,
                        doc_id=meta.get("doc_id", "default"),
                        filename=meta.get("filename", "unknown"),
                        page_number=meta.get("page_number", 1),
                        chunk_index=meta.get("chunk_index", 0),
                        total_pages=meta.get("total_pages", 1),
                        text=doc_text
                    )
                    self.chunks_store[cid] = chunk

                self._rebuild_bm25()
        except Exception as e:
            print(f"Notice: Could not load existing Chroma data: {e}")

    def _rebuild_bm25(self):
        """Rebuilds the BM25 index over all currently indexed chunks."""
        self.bm25_chunk_ids = list(self.chunks_store.keys())
        if not self.bm25_chunk_ids:
            self.bm25 = None
            return

        tokenized_corpus = []
        for cid in self.bm25_chunk_ids:
            text = self.chunks_store[cid].text
            tokens = self._tokenize(text)
            tokenized_corpus.append(tokens)

        self.bm25 = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\w+', text.lower())

    def index_documents(self, doc_info: DocumentInfo, chunks: List[DocumentChunk]):
        """Indexes parsed document chunks into both ChromaDB and the BM25 index."""
        if not chunks:
            return

        self.documents_store[doc_info.doc_id] = doc_info

        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "filename": c.filename,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "total_pages": c.total_pages
            }
            for c in chunks
        ]

        # Generate embeddings
        embeddings = self.gemini_client.embed_texts(texts)

        # Upsert into ChromaDB
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        # Update in-memory chunk store
        for c in chunks:
            self.chunks_store[c.chunk_id] = c

        # Rebuild BM25
        self._rebuild_bm25()

    def delete_document(self, doc_id: str):
        """Deletes all chunks belonging to a document from ChromaDB and BM25."""
        to_delete = [cid for cid, chunk in self.chunks_store.items() if chunk.doc_id == doc_id]
        if to_delete:
            self.collection.delete(ids=to_delete)
            for cid in to_delete:
                del self.chunks_store[cid]
        if doc_id in self.documents_store:
            del self.documents_store[doc_id]
        self._rebuild_bm25()

    def clear_all(self):
        """Wipes all documents and chunks."""
        try:
            self.chroma_client.delete_collection("tracerag_chunks")
        except Exception:
            pass
        self.collection = self.chroma_client.get_or_create_collection(
            name="tracerag_chunks",
            metadata={"hnsw:space": "cosine"}
        )
        self.chunks_store.clear()
        self.documents_store.clear()
        self.bm25 = None
        self.bm25_chunk_ids.clear()

    def hybrid_search(self, query: str, top_k: int = 4, rrf_k: int = DEFAULT_RRF_K) -> Tuple[List[DocumentChunk], Dict[str, Any]]:
        """
        Performs dense search (ChromaDB) and sparse search (BM25), then fuses
        rankings using Reciprocal Rank Fusion (RRF).
        Returns (ranked_chunks, retrieval_stats).
        """
        start_time = time.time()
        total_chunks = len(self.chunks_store)
        if total_chunks == 0:
            return [], {
                "dense_count": 0,
                "sparse_count": 0,
                "fused_count": 0,
                "query": query,
                "duration_ms": 0
            }

        candidate_k = min(top_k * 3, total_chunks)

        # 1. Dense Semantic Search via ChromaDB
        dense_results: List[Tuple[str, float, int]] = []  # (chunk_id, score, rank)
        try:
            query_emb = self.gemini_client.embed_texts([query])[0]
            chroma_res = self.collection.query(
                query_embeddings=[query_emb],
                n_results=candidate_k,
                include=["distances"]
            )
            if chroma_res and chroma_res["ids"] and chroma_res["ids"][0]:
                for rank_idx, (cid, dist) in enumerate(zip(chroma_res["ids"][0], chroma_res["distances"][0])):
                    # In cosine distance: similarity = 1 - distance
                    sim = max(0.0, min(1.0, 1.0 - dist))
                    dense_results.append((cid, round(sim, 4), rank_idx + 1))
        except Exception as e:
            print(f"Error during ChromaDB query: {e}")

        # 2. Sparse Keyword Search via BM25
        sparse_results: List[Tuple[str, float, int]] = []  # (chunk_id, score, rank)
        if self.bm25 and self.bm25_chunk_ids:
            query_tokens = self._tokenize(query)
            bm25_scores = self.bm25.get_scores(query_tokens)

            # Pair with chunk_id and sort descending
            scored_bm25 = list(zip(self.bm25_chunk_ids, bm25_scores))
            scored_bm25.sort(key=lambda x: x[1], reverse=True)

            rank = 1
            for cid, score in scored_bm25[:candidate_k]:
                sparse_results.append((cid, round(float(score), 4), rank))
                rank += 1

        # 3. Reciprocal Rank Fusion (RRF)
        # Formula: RRF(d) = sum( 1 / (rrf_k + rank_m(d)) )
        rrf_scores: Dict[str, float] = {}
        dense_info: Dict[str, Tuple[int, float]] = {cid: (rank, score) for cid, score, rank in dense_results}
        sparse_info: Dict[str, Tuple[int, float]] = {cid: (rank, score) for cid, score, rank in sparse_results}

        all_candidates = set(dense_info.keys()).union(set(sparse_info.keys()))

        for cid in all_candidates:
            score = 0.0
            if cid in dense_info:
                rank_dense, _ = dense_info[cid]
                score += 1.0 / (rrf_k + rank_dense)
            if cid in sparse_info:
                rank_sparse, _ = sparse_info[cid]
                score += 1.0 / (rrf_k + rank_sparse)
            rrf_scores[cid] = score

        # Sort candidate chunk IDs by descending RRF score
        sorted_candidates = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

        final_chunks: List[DocumentChunk] = []
        for cid, rrf_val in sorted_candidates[:top_k]:
            if cid in self.chunks_store:
                orig_chunk = self.chunks_store[cid]
                # Clone chunk and fill retrieval scores
                chunk_copy = DocumentChunk(
                    chunk_id=orig_chunk.chunk_id,
                    doc_id=orig_chunk.doc_id,
                    filename=orig_chunk.filename,
                    page_number=orig_chunk.page_number,
                    chunk_index=orig_chunk.chunk_index,
                    total_pages=orig_chunk.total_pages,
                    text=orig_chunk.text,
                    dense_score=dense_info.get(cid, (None, None))[1],
                    dense_rank=dense_info.get(cid, (None, None))[0],
                    sparse_score=sparse_info.get(cid, (None, None))[1],
                    sparse_rank=sparse_info.get(cid, (None, None))[0],
                    rrf_score=round(rrf_val, 6)
                )
                final_chunks.append(chunk_copy)

        duration_ms = int((time.time() - start_time) * 1000)
        stats = {
            "query": query,
            "dense_count": len(dense_results),
            "sparse_count": len(sparse_results),
            "fused_count": len(final_chunks),
            "rrf_k": rrf_k,
            "duration_ms": duration_ms
        }
        return final_chunks, stats

    async def hybrid_search_async(self, query: str, top_k: int = 4, rrf_k: int = DEFAULT_RRF_K) -> Tuple[List[DocumentChunk], Dict[str, Any]]:
        """
        Asynchronous hybrid retrieval combining cached/async dense embeddings and sparse BM25.
        """
        start_time = time.time()
        total_chunks = len(self.chunks_store)
        if total_chunks == 0:
            return [], {
                "dense_count": 0,
                "sparse_count": 0,
                "fused_count": 0,
                "query": query,
                "duration_ms": 0
            }

        candidate_k = min(top_k * 3, total_chunks)

        # 1. Dense Semantic Search via ChromaDB with async embedding lookup
        dense_results: List[Tuple[str, float, int]] = []
        try:
            query_embs = await self.gemini_client.embed_texts_async([query])
            query_emb = query_embs[0]
            chroma_res = self.collection.query(
                query_embeddings=[query_emb],
                n_results=candidate_k,
                include=["distances"]
            )
            if chroma_res and chroma_res["ids"] and chroma_res["ids"][0]:
                for rank_idx, (cid, dist) in enumerate(zip(chroma_res["ids"][0], chroma_res["distances"][0])):
                    sim = max(0.0, min(1.0, 1.0 - dist))
                    dense_results.append((cid, round(sim, 4), rank_idx + 1))
        except Exception as e:
            print(f"Error during async ChromaDB query: {e}")

        # 2. Sparse Keyword Search via BM25
        sparse_results: List[Tuple[str, float, int]] = []
        if self.bm25 and self.bm25_chunk_ids:
            query_tokens = self._tokenize(query)
            bm25_scores = self.bm25.get_scores(query_tokens)

            scored_bm25 = list(zip(self.bm25_chunk_ids, bm25_scores))
            scored_bm25.sort(key=lambda x: x[1], reverse=True)

            rank = 1
            for cid, score in scored_bm25[:candidate_k]:
                sparse_results.append((cid, round(float(score), 4), rank))
                rank += 1

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[str, float] = {}
        dense_info: Dict[str, Tuple[int, float]] = {cid: (rank, score) for cid, score, rank in dense_results}
        sparse_info: Dict[str, Tuple[int, float]] = {cid: (rank, score) for cid, score, rank in sparse_results}

        all_candidates = set(dense_info.keys()).union(set(sparse_info.keys()))
        for cid in all_candidates:
            score = 0.0
            if cid in dense_info:
                rank_dense, _ = dense_info[cid]
                score += 1.0 / (rrf_k + rank_dense)
            if cid in sparse_info:
                rank_sparse, _ = sparse_info[cid]
                score += 1.0 / (rrf_k + rank_sparse)
            rrf_scores[cid] = score

        sorted_candidates = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

        final_chunks: List[DocumentChunk] = []
        for cid, rrf_val in sorted_candidates[:top_k]:
            if cid in self.chunks_store:
                orig_chunk = self.chunks_store[cid]
                chunk_copy = DocumentChunk(
                    chunk_id=orig_chunk.chunk_id,
                    doc_id=orig_chunk.doc_id,
                    filename=orig_chunk.filename,
                    page_number=orig_chunk.page_number,
                    chunk_index=orig_chunk.chunk_index,
                    total_pages=orig_chunk.total_pages,
                    text=orig_chunk.text,
                    dense_score=dense_info.get(cid, (None, None))[1],
                    dense_rank=dense_info.get(cid, (None, None))[0],
                    sparse_score=sparse_info.get(cid, (None, None))[1],
                    sparse_rank=sparse_info.get(cid, (None, None))[0],
                    rrf_score=round(rrf_val, 6)
                )
                final_chunks.append(chunk_copy)

        duration_ms = int((time.time() - start_time) * 1000)
        stats = {
            "query": query,
            "dense_count": len(dense_results),
            "sparse_count": len(sparse_results),
            "fused_count": len(final_chunks),
            "rrf_k": rrf_k,
            "duration_ms": duration_ms
        }
        return final_chunks, stats
