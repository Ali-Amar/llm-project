"""
Cross-encoder reranker for retrieval refinement.

Takes candidate documents from hybrid retrieval and re-scores them
using a cross-encoder model that jointly attends to the query and
each document, producing more accurate relevance scores.
"""

from sentence_transformers import CrossEncoder
from typing import List, Dict

from config.settings import RERANKER_MODEL_ID


class Reranker:
    """Cross-encoder reranker using ms-marco-MiniLM."""

    def __init__(self, model_id: str = RERANKER_MODEL_ID):
        print(f"📥 Loading reranker: {model_id}...")
        self.model = CrossEncoder(model_id, max_length=512)
        print("   ✅ Reranker loaded")

    def rerank(self, query: str, documents: List[Dict], top_k: int = 5) -> List[Dict]:
        """
        Rerank candidate documents by cross-encoder relevance score.

        Args:
            query: User query string.
            documents: Candidate documents (must have 'text' key).
            top_k: Number of top documents to return.

        Returns:
            Top-K documents sorted by reranker score, with 'rerank_score' added.
        """
        if not documents:
            return []

        # Create query-document pairs for cross-encoder
        pairs = [(query, doc["text"]) for doc in documents]
        scores = self.model.predict(pairs)

        # Attach scores and sort
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)

        ranked = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]
