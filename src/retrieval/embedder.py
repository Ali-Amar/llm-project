"""
Embedding model wrapper using BAAI/bge-small-en-v1.5.

Provides normalized dense embeddings for both indexing and query encoding.
"""

from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

from config.settings import EMBEDDING_MODEL_ID


class Embedder:
    """Wraps SentenceTransformer for consistent embedding generation."""

    def __init__(self, model_id: str = EMBEDDING_MODEL_ID):
        print(f"📥 Loading embedding model: {model_id}...")
        self.model = SentenceTransformer(model_id)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"   ✅ Loaded (dim={self.dim})")

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Encode texts into normalized embeddings."""
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=batch_size,
        )

    def encode_query(self, query: str) -> List[float]:
        """Encode a single query and return as list (for ChromaDB)."""
        return self.model.encode(
            query, normalize_embeddings=True
        ).tolist()
