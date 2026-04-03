"""
Hybrid retriever combining dense vector search, BM25 keyword search,
and cross-encoder reranking.

Pipeline: Query → [BM25 top-K + Dense top-K] → RRF Fusion → Reranker → Final top-K

This achieves both semantic understanding (dense) and exact keyword
matching (BM25), with reranking for precision.
"""

from typing import List, Dict, Optional

from config.settings import TOP_K_RETRIEVAL, TOP_K_RERANK, RRF_K
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.reranker import Reranker


def reciprocal_rank_fusion(
    result_lists: List[List[Dict]], k: int = RRF_K
) -> List[Dict]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion.

    RRF assigns each document a score of 1/(k + rank) from each list,
    then sums across lists. This is robust to different score scales.

    Args:
        result_lists: List of ranked result lists (each item must have 'id').
        k: RRF constant (default 60, standard in literature).

    Returns:
        Merged and sorted list of unique documents.
    """
    doc_scores = {}
    doc_lookup = {}

    for results in result_lists:
        for rank, doc in enumerate(results):
            doc_id = doc["id"]
            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + rrf_score

            # Keep the version with more info
            if doc_id not in doc_lookup:
                doc_lookup[doc_id] = doc

    # Sort by fused score
    sorted_ids = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)

    fused = []
    for doc_id in sorted_ids:
        doc = doc_lookup[doc_id].copy()
        doc["rrf_score"] = doc_scores[doc_id]
        fused.append(doc)

    return fused


class HybridRetriever:
    """
    Combines BM25 keyword search + dense vector search + cross-encoder reranking.

    Usage:
        retriever = HybridRetriever(vector_store, bm25_index, reranker)
        results = retriever.retrieve("How to open a savings account?")
    """

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        reranker: Optional[Reranker] = None,
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        top_k_candidates: int = TOP_K_RETRIEVAL,
        top_k_final: int = TOP_K_RERANK,
        use_reranker: bool = True,
    ) -> List[Dict]:
        """
        Run the full hybrid retrieval pipeline.

        Args:
            query: User query string.
            top_k_candidates: Candidates to fetch from each retriever.
            top_k_final: Final number of results after reranking.
            use_reranker: Whether to apply cross-encoder reranking.

        Returns:
            List of top-K document dicts with text, metadata, and scores.
        """
        # Stage 1: Parallel retrieval from both sources
        dense_results = self.vector_store.search(query, top_k=top_k_candidates)
        bm25_results = self.bm25_index.search(query, top_k=top_k_candidates)

        # Stage 2: Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion([dense_results, bm25_results])

        # Stage 3: Cross-encoder reranking (if available)
        if use_reranker and self.reranker and fused:
            candidates = fused[: top_k_candidates * 2]  # rerank top merged results
            return self.reranker.rerank(query, candidates, top_k=top_k_final)

        return fused[:top_k_final]

    def retrieve_dense_only(self, query: str, top_k: int = TOP_K_RERANK) -> List[Dict]:
        """Dense-only retrieval (for comparison/fallback)."""
        return self.vector_store.search(query, top_k=top_k)

    def retrieve_bm25_only(self, query: str, top_k: int = TOP_K_RERANK) -> List[Dict]:
        """BM25-only retrieval (for comparison/fallback)."""
        return self.bm25_index.search(query, top_k=top_k)

    def add_document(self, text: str, metadata: Dict, doc_id: str):
        """Add a document to both indexes in real time."""
        self.vector_store.add_document(text, metadata, doc_id)
        self.bm25_index.add_document(text, metadata, doc_id)
