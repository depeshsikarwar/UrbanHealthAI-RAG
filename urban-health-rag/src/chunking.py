import uuid
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, SEPARATORS

class HealthcareChunker:
    """
    Handles chunking of healthcare documents.
    Supports Recursive Character Text Splitting and Fixed-size Splitting.
    Preserves document metadata, character counts, and overlap info for visualization.
    """
    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        method: str = "recursive"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.method = method
        
        if method == "recursive":
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=SEPARATORS
            )
        else:
            # Fixed-size chunking (ignoring syntactic boundaries)
            self.splitter = None

    def chunk_text_fixed(self, text: str) -> List[str]:
        chunks = []
        start = 0
        text_len = len(text)
        step = max(1, self.chunk_size - self.chunk_overlap)
        while start < text_len:
            end = min(text_len, start + self.chunk_size)
            chunks.append(text[start:end])
            if end >= text_len:
                break
            start += step
        return chunks

    def split_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Takes raw page objects and outputs chunks with full source metadata and boundaries.
        """
        all_chunks = []
        for page in pages:
            raw_text = page["text"]
            if not raw_text.strip():
                continue
                
            if self.method == "recursive":
                text_splits = self.splitter.split_text(raw_text)
            else:
                text_splits = self.chunk_text_fixed(raw_text)

            for i, chunk_text in enumerate(text_splits):
                # Calculate overlap with preceding chunk if applicable
                overlap_text = ""
                if i > 0 and self.chunk_overlap > 0:
                    prev_text = text_splits[i-1]
                    # Find common suffix of prev_text and prefix of chunk_text
                    max_k = min(len(prev_text), len(chunk_text), self.chunk_overlap + 30)
                    for k in range(max_k, 0, -1):
                        if prev_text.endswith(chunk_text[:k]):
                            overlap_text = chunk_text[:k]
                            break

                chunk_obj = {
                    "chunk_id": f"{page['filename']}_p{page['page_number']}_c{i+1}_{uuid.uuid4().hex[:6]}",
                    "text": chunk_text,
                    "char_count": len(chunk_text),
                    "chunk_index": i + 1,
                    "overlap_with_previous": overlap_text,
                    "overlap_char_count": len(overlap_text),
                    "filename": page["filename"],
                    "title": page["title"],
                    "organization": page["organization"],
                    "domain": page["domain"],
                    "url": page["url"],
                    "page_number": page["page_number"],
                    "verified": page.get("verified", True),
                    "status": page.get("status", "Verified Official Source"),
                    "chunk_size_config": self.chunk_size,
                    "chunk_overlap_config": self.chunk_overlap,
                    "method": self.method
                }
                all_chunks.append(chunk_obj)
                
        return all_chunks
