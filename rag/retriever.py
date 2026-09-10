"""
Retriever - RAG pipeline that indexes reference docs and retrieves relevant chunks.
"""
from typing import List
import numpy as np

from rag.document_loader import load_reference_documents
from rag.chunker import chunk_by_paragraph
from rag.embeddings import generate_embeddings, generate_single_embedding
from rag.vector_store import FAISSVectorStore


class RAGRetriever:
    """
    Simple RAG retriever that:
    1. Loads reference documents.
    2. Chunks them.
    3. Embeds chunks into FAISS.
    4. Retrieves relevant chunks for a query.
    """

    def __init__(self, reference_dir: str):
        self.reference_dir = reference_dir
        self.vector_store = FAISSVectorStore()
        self.documents: List[dict] = []
        self._indexed = False

    def build_index(self) -> int:
        """
        Load and index all reference documents.

        Returns:
            Number of documents indexed.
        """
        self.documents = load_reference_documents(self.reference_dir)

        if not self.documents:
            return 0

        all_chunks = []
        all_names = []

        for doc in self.documents:
            chunks = chunk_by_paragraph(doc["text"], max_words=200)
            for chunk in chunks:
                if chunk.strip():
                    all_chunks.append(chunk)
                    all_names.append(doc["name"])

        if not all_chunks:
            return 0

        embeddings = generate_embeddings(all_chunks)
        self.vector_store.add_documents(embeddings, all_chunks, all_names)
        self._indexed = True

        return len(self.documents)

    def retrieve(self, query_text: str, top_k: int = 10) -> List[dict]:
        """
        Retrieve the most relevant reference chunks for a query.

        Args:
            query_text: The uploaded assignment text (or excerpt).
            top_k: Number of top results.

        Returns:
            List of dicts with doc_name, chunk, score.
        """
        if not self._indexed or self.vector_store.is_empty():
            return []

        query_embedding = generate_single_embedding(query_text)
        results = self.vector_store.search(query_embedding, top_k=top_k)
        return results

    def retrieve_for_chunks(self, text_chunks: List[str], top_k_per_chunk: int = 3) -> List[dict]:
        """
        Retrieve relevant reference passages for each chunk of the uploaded assignment.

        Args:
            text_chunks: List of assignment text chunks.
            top_k_per_chunk: How many results to fetch per chunk.

        Returns:
            Deduplicated list of retrieved chunks.
        """
        if not self._indexed or self.vector_store.is_empty():
            return []

        seen = set()
        all_results = []

        for chunk in text_chunks:
            results = self.retrieve(chunk, top_k=top_k_per_chunk)
            for r in results:
                key = (r["doc_name"], r["chunk"][:80])
                if key not in seen:
                    seen.add(key)
                    all_results.append(r)

        # Sort by score descending
        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results
