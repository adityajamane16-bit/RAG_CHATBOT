import io
import re
import uuid
from typing import List, Tuple
import pymupdf  # PyMuPDF
from app.models.schemas import DocumentChunk

class DocumentParser:
    """Parses PDF, Markdown, and Text files, creating overlapping text chunks with rich metadata."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse_file(self, filename: str, content_bytes: bytes) -> Tuple[str, int, List[DocumentChunk]]:
        """
        Parses file bytes into DocumentChunk objects.
        Returns (doc_id, page_count, chunks)
        """
        doc_id = str(uuid.uuid4())[:8]
        ext = filename.lower().split(".")[-1] if "." in filename else "txt"

        if ext == "pdf":
            pages_data = self._parse_pdf(content_bytes)
        elif ext in ["md", "markdown"]:
            pages_data = self._parse_text(content_bytes.decode("utf-8", errors="replace"), is_md=True)
        else:
            pages_data = self._parse_text(content_bytes.decode("utf-8", errors="replace"), is_md=False)

        total_pages = len(pages_data)
        all_chunks: List[DocumentChunk] = []

        chunk_counter = 0
        for page_num, page_text in pages_data:
            page_chunks = self._chunk_text(page_text)
            for c_text in page_chunks:
                chunk_id = f"{doc_id}_p{page_num}_c{chunk_counter}"
                all_chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    filename=filename,
                    page_number=page_num,
                    chunk_index=chunk_counter,
                    total_pages=total_pages,
                    text=c_text
                ))
                chunk_counter += 1

        # If a file had no chunks (e.g. empty), make at least 1 empty placeholder or skip
        return doc_id, total_pages, all_chunks

    def _parse_pdf(self, content_bytes: bytes) -> List[Tuple[int, str]]:
        pages_data = []
        doc = pymupdf.open(stream=content_bytes, filetype="pdf")
        for i, page in enumerate(doc):
            page_text = page.get_text("text").strip()
            # 1-indexed page number
            pages_data.append((i + 1, page_text if page_text else "[Empty Page]"))
        doc.close()
        return pages_data

    def _parse_text(self, text: str, is_md: bool = False) -> List[Tuple[int, str]]:
        # Plain text / markdown: if large (> 3000 chars), split into virtual pages by sections or character windows
        text = text.strip()
        if not text:
            return [(1, "[Empty Document]")]

        # Check for markdown page breaks like --- or # headings or treat every ~2000 chars as a page
        sections = re.split(r'\n(?=#{1,2}\s+)|(?:\r?\n---\r?\n)', text)
        pages_data = []
        if len(sections) > 1 and is_md:
            for i, section in enumerate(sections):
                s = section.strip()
                if s:
                    pages_data.append((i + 1, s))
        else:
            # Split into ~2000 character logical pages for clear page-based citations
            PAGE_CHAR_LIMIT = 2000
            if len(text) <= PAGE_CHAR_LIMIT:
                pages_data.append((1, text))
            else:
                current_pos = 0
                page_idx = 1
                while current_pos < len(text):
                    end_pos = min(current_pos + PAGE_CHAR_LIMIT, len(text))
                    # Try to break on newline
                    if end_pos < len(text):
                        nl_pos = text.rfind('\n', current_pos, end_pos)
                        if nl_pos > current_pos + 1000:
                            end_pos = nl_pos
                    page_text = text[current_pos:end_pos].strip()
                    if page_text:
                        pages_data.append((page_idx, page_text))
                        page_idx += 1
                    current_pos = end_pos

        if not pages_data:
            pages_data = [(1, text)]
        return pages_data

    def _chunk_text(self, text: str) -> List[str]:
        """Sliding window chunking with chunk_size and chunk_overlap characters, respecting sentence boundaries."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + self.chunk_size
            if end >= text_len:
                chunk = text[start:].strip()
                if chunk:
                    chunks.append(chunk)
                break

            # Try to break at a paragraph boundary, sentence end, or whitespace
            search_window = text[max(start, end - 80):min(text_len, end + 80)]
            split_point = -1

            # Match newline or period followed by space
            match = re.search(r'(\.\s+|\n\n|\n)', search_window)
            if match:
                split_point = max(start, end - 80) + match.end()
            else:
                # Fallback to whitespace
                ws_match = re.search(r'\s+', search_window)
                if ws_match:
                    split_point = max(start, end - 80) + ws_match.end()

            if split_point == -1 or split_point <= start:
                split_point = end

            chunk = text[start:split_point].strip()
            if chunk:
                chunks.append(chunk)

            # Advance with overlap
            start = max(start + 1, split_point - self.chunk_overlap)

        return chunks
