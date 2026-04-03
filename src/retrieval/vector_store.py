"""
ChromaDB vector store for dense retrieval.

Handles collection management, batch indexing, querying, and real-time document addition.
"""

import chromadb
from typing import List, Dict, Optional

from config.settings import CHROMA_COLLECTION_NAME, EMBEDDING_BATCH_SIZE


class VectorStore:
    """Manages ChromaDB collection for document embeddings."""

    def __init__(self, embedder, collection_name: str = CHROMA_COLLECTION_NAME):
        self.embedder = embedder
        self.client = chromadb.Client()
        self.collection_name = collection_name
        self._init_collection()

    def _init_collection(self):
        """Create or recreate the collection."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_documents(
        self,
        texts: List[str],
        metadatas: List[Dict],
        ids: List[str],
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ):
        """Embed and index documents in batches."""
        total = len(texts)
        for i in range(0, total, batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]

            embeddings = self.embedder.encode(batch_texts).tolist()
            self.collection.add(
                documents=batch_texts,
                embeddings=embeddings,
                metadatas=batch_meta,
                ids=batch_ids,
            )
            print(f"   Indexed {min(i + batch_size, total)}/{total}")

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Search for the most relevant documents.

        Returns list of dicts with: text, metadata, distance, id.
        """
        query_embedding = self.embedder.encode_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        hits = []
        for i in range(len(results["documents"][0])):
            hits.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "id": results["ids"][0][i],
            })
        return hits

    def add_document(self, text: str, metadata: Dict, doc_id: Optional[str] = None):
        """Add a single document in real time."""
        if doc_id is None:
            doc_id = f"doc_live_{self.collection.count():04d}"
        embedding = self.embedder.encode([text]).tolist()
        self.collection.add(
            documents=[text],
            embeddings=embedding,
            metadatas=[metadata],
            ids=[doc_id],
        )
        return doc_id

    def count(self) -> int:
        """Return total number of indexed documents."""
        return self.collection.count()
