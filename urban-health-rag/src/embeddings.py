import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL_NAME, QUERY_PREFIX, PASSAGE_PREFIX

class E5EmbeddingManager:
    """
    Manages multilingual-e5-small embeddings with query/passage prefixing
    and L2 normalization for exact cosine similarity in FAISS.
    """
    _instance = None
    _model = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(E5EmbeddingManager, cls).__new__(cls)
        return cls._instance

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        if self._model is None:
            print(f"Loading embedding model: {model_name}...")
            self._model = SentenceTransformer(model_name)
            self.model_name = model_name
            self.dimension = self._model.get_sentence_embedding_dimension()
            print(f"Embedding model loaded. Dimension: {self.dimension}")

    def embed_passages(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embeds document chunks with 'passage: ' prefix and L2 normalization.
        """
        prefixed_texts = [f"{PASSAGE_PREFIX}{t}" for t in texts]
        embeddings = self._model.encode(
            prefixed_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embeds user query with 'query: ' prefix and L2 normalization.
        Supports English, Hindi, and Hinglish.
        """
        prefixed_query = f"{QUERY_PREFIX}{query}"
        embedding = self._model.encode(
            [prefixed_query],
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return np.array(embedding, dtype=np.float32)[0]
