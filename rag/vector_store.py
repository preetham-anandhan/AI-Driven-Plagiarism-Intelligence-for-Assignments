"""
Vector Store - FAISS-based vector database for storing and searching embeddings.
"""
from typing import List, Tuple, Optional
import numpy as np


class FAISSVectorStore:
    """
    Simple FAISS vector store for storing document chunk embeddings
    and performing similarity search.
    """

    def __init__(self):
        self.index = None
        self.chunks: List[str] = []
        self.metadata: List[dict] = []  # Each entry: {"doc_name": ..., "chunk_index": ...}
        self.dimension: Optional[int] = None

    def add_documents(self, embeddings: np.ndarray, chunks: List[str], doc_names: List[str]):
        """
        Add document embeddings to the FAISS index.

        Args:
            embeddings: Array of shape (n, dim).
            chunks: List of text chunks corresponding to embeddings.
            doc_names: List of document names for each chunk.
        """
        import faiss

        if embeddings.shape[0] == 0:
            return

        embeddings = embeddings.astype(np.float32)
        dim = embeddings.shape[1]

        if self.index is None:
            self.dimension = dim
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self.metadata.extend([
            {"doc_name": name, "chunk_index": i}
            for i, name in enumerate(doc_names)
        ])

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[dict]:
        """
        Search for the most similar chunks.

        Args:
            query_embedding: Query vector of shape (dim,).
            top_k: Number of top results to return.

        Returns:
            List of dicts with keys: doc_name, chunk, score.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        query = query_embedding.astype(np.float32).reshape(1, -1)
        k = min(top_k, self.index.ntotal)

        distances, indices = self.index.search(query, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            # Convert L2 distance to similarity score (0-1)
            similarity = 1.0 / (1.0 + float(dist))
            results.append({
                "doc_name": self.metadata[idx]["doc_name"],
                "chunk": self.chunks[idx],
                "score": similarity,
            })

        return results

    def is_empty(self) -> bool:
        """Check if the vector store has any documents."""
        return self.index is None or self.index.ntotal == 0

    def total_chunks(self) -> int:
        """Return total number of chunks stored."""
        return len(self.chunks)
