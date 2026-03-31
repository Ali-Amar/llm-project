"""
BM25 keyword search index for sparse retrieval.

Complements dense vector search by catching exact keyword matches
(e.g., product names like "NUST4Car", "PLS", "ESFCA") that dense
models may miss due to subword tokenization.
"""

import re
from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer with lowercasing."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


class BM25Index:
    """BM25Okapi-based keyword search over document chunks."""

    def __init__(self, documents: List[str], metadatas: List[Dict], ids: List[str]):
        """
        Build the BM25 index.

        Args:
            documents: List of chunk text strings.
            metadatas: Corresponding metadata dicts.
            ids: Corresponding document IDs.
        """
        self.documents = documents
        self.metadatas = metadatas
        self.ids = ids

        tokenized_corpus = [_tokenize(doc) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print(f"   ✅ BM25 index built ({len(documents)} documents)")

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Search for documents matching the query by keyword relevance.

        Returns list of dicts with: text, metadata, score, id.
        """
        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score descending
        top_indices = scores.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # only include non-zero matches
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadatas[idx],
                    "score": float(scores[idx]),
                    "id": self.ids[idx],
                })
        return results

    def add_document(self, text: str, metadata: Dict, doc_id: str):
        """
        Add a document to the BM25 index at runtime.

        Note: BM25Okapi doesn't support incremental addition, so we
        rebuild the index. For production, consider a more efficient approach.
        """
        self.documents.append(text)
        self.metadatas.append(metadata)
        self.ids.append(doc_id)

        tokenized_corpus = [_tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
