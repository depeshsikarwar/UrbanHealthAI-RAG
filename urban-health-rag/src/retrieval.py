import os
import pickle
import time
from typing import List, Dict, Any, Tuple
import faiss
import numpy as np
from config import VECTORSTORE_DIR, DEFAULT_TOP_K
from src.embeddings import E5EmbeddingManager

class FAISSVectorStore:
    """
    FAISS vector database wrapper using IndexFlatIP (Inner Product)
    on normalized vectors to implement exact Cosine Similarity.
    Persists index and chunk metadata locally.
    """
    def __init__(self, index_name: str = "urban_health_index"):
        self.index_name = index_name
        self.index_dir = VECTORSTORE_DIR / index_name
        self.index_file = self.index_dir / "index.faiss"
        self.meta_file = self.index_dir / "metadata.pkl"
        
        self.embedding_mgr = E5EmbeddingManager()
        self.dimension = self.embedding_mgr.dimension
        self.index = None
        self.chunks_metadata = []

    def build_and_save(self, chunks: List[Dict[str, Any]]):
        """Builds FAISS index from chunks and persists to disk."""
        if not chunks:
            raise ValueError("No chunks provided to build vector index.")
            
        os.makedirs(self.index_dir, exist_ok=True)
        texts = [c["text"] for c in chunks]
        print(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_mgr.embed_passages(texts)
        
        # FAISS IndexFlatIP computes inner products.
        # Since vectors are L2-normalized, inner product equals cosine similarity.
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        self.chunks_metadata = chunks
        
        # Persist index and metadata
        faiss.write_index(self.index, str(self.index_file))
        with open(self.meta_file, "wb") as f:
            pickle.dump(chunks, f)
            
        print(f"FAISS index successfully saved to {self.index_dir} (Total vectors: {self.index.ntotal})")

    def load(self) -> bool:
        """Loads index and metadata if already built."""
        if os.path.exists(self.index_file) and os.path.exists(self.meta_file):
            self.index = faiss.read_index(str(self.index_file))
            with open(self.meta_file, "rb") as f:
                self.chunks_metadata = pickle.load(f)
            return True
        return False

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> Tuple[List[Dict[str, Any]], float]:
        """
        Executes query embedding and cosine similarity search.
        Returns retrieved chunks with cosine similarity score and retrieval latency.
        """
        if self.index is None:
            if not self.load():
                raise RuntimeError("FAISS index is not built or loaded.")
                
        start_time = time.time()
        query_vector = self.embedding_mgr.embed_query(query)
        query_vector = np.expand_dims(query_vector, axis=0)
        
        # Search index
        scores, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
        latency_sec = time.time() - start_time
        
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.chunks_metadata):
                chunk = dict(self.chunks_metadata[idx])
                chunk["similarity_score"] = float(score)
                chunk["rank"] = rank + 1
                results.append(chunk)
                
        return results, latency_sec


def hit_rate_at_k(retrieved_ids: List[Any], relevant_ids: List[Any], k: int = 5) -> int:
    """
    Checks whether at least one relevant document
    appears in the top K retrieved documents.
    """
    top_k = retrieved_ids[:k]
    return int(any(doc_id in relevant_ids for doc_id in top_k))


def reciprocal_rank(retrieved_ids: List[Any], relevant_ids: List[Any]) -> float:
    """
    Finds the rank of the first relevant document.
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank

    return 0.0




