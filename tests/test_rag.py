"""
Tests for the RAG pipeline: chunking, embeddings, vector store, and retriever.
"""
import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.chunker import chunk_text, chunk_by_paragraph
from rag.embeddings import generate_embeddings, generate_single_embedding
from rag.vector_store import FAISSVectorStore
from rag.retriever import RAGRetriever


# ─── CHUNKER TESTS ────────────────────────────────────────────────────────────

def test_chunk_text_basic():
    """chunk_text should return non-empty list for valid input."""
    text = " ".join(["word"] * 500)
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert isinstance(chunk, str)
        assert len(chunk) > 0


def test_chunk_text_short_text():
    """Short text should return a single chunk."""
    text = "This is a short text."
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_empty():
    """Empty text should return empty list."""
    chunks = chunk_text("", chunk_size=100, overlap=10)
    assert chunks == []


def test_chunk_by_paragraph():
    """chunk_by_paragraph should split on double newlines."""
    text = "First paragraph here.\n\nSecond paragraph about AI.\n\nThird paragraph on ML."
    chunks = chunk_by_paragraph(text, max_words=100)
    assert len(chunks) >= 2


def test_chunk_by_paragraph_large():
    """Large paragraphs should be split further."""
    large_para = " ".join(["word"] * 600)
    text = large_para  # Single large paragraph, no double newlines
    chunks = chunk_by_paragraph(text, max_words=200)
    assert len(chunks) > 1


# ─── EMBEDDINGS TESTS ─────────────────────────────────────────────────────────

def test_generate_single_embedding():
    """generate_single_embedding should return a numpy array."""
    text = "Machine learning is a subset of artificial intelligence."
    embedding = generate_single_embedding(text)
    assert isinstance(embedding, np.ndarray)
    assert embedding.ndim == 1
    assert embedding.shape[0] > 0


def test_generate_embeddings_multiple():
    """generate_embeddings should return array with correct shape."""
    texts = [
        "Machine learning is great.",
        "Deep learning uses neural networks.",
        "NLP processes text data.",
    ]
    embeddings = generate_embeddings(texts)
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape[0] == len(texts)
    assert embeddings.shape[1] > 0


def test_generate_embeddings_empty():
    """Empty input should return empty array."""
    result = generate_embeddings([])
    assert len(result) == 0


def test_semantic_similarity_via_embeddings():
    """Similar texts should have higher cosine similarity than unrelated texts."""
    texts = [
        "Artificial intelligence enables computers to learn from data.",
        "AI allows machines to learn using data and improve automatically.",
        "The economic conditions in Europe have been challenging recently.",
    ]
    embeddings = generate_embeddings(texts)

    # Compute cosine similarity
    def cosine(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    sim_similar = cosine(embeddings[0], embeddings[1])
    sim_different = cosine(embeddings[0], embeddings[2])

    assert sim_similar > sim_different, (
        f"Expected sim_similar ({sim_similar:.3f}) > sim_different ({sim_different:.3f})"
    )


# ─── VECTOR STORE TESTS ───────────────────────────────────────────────────────

def test_vector_store_add_and_search():
    """Vector store should store and retrieve relevant results."""
    store = FAISSVectorStore()
    texts = [
        "Machine learning algorithms learn from data.",
        "Deep neural networks have multiple layers.",
        "The weather is sunny today.",
    ]
    names = ["doc1.txt", "doc2.txt", "doc3.txt"]
    embeddings = generate_embeddings(texts)

    store.add_documents(embeddings, texts, names)
    assert not store.is_empty()
    assert store.total_chunks() == 3

    # Query related to machine learning
    query_emb = generate_single_embedding("How do machines learn from data?")
    results = store.search(query_emb, top_k=2)

    assert len(results) <= 2
    for r in results:
        assert "doc_name" in r
        assert "chunk" in r
        assert "score" in r
        assert 0 <= r["score"] <= 1


def test_vector_store_empty_search():
    """Search on empty store should return empty list."""
    store = FAISSVectorStore()
    assert store.is_empty()
    query_emb = generate_single_embedding("test query")
    results = store.search(query_emb, top_k=5)
    assert results == []


# ─── RETRIEVER TESTS ──────────────────────────────────────────────────────────

def test_retriever_build_index():
    """RAGRetriever should build index from reference documents."""
    ref_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "reference_documents"
    )
    if not os.path.exists(ref_dir):
        pytest.skip("Reference documents directory not found.")

    retriever = RAGRetriever(ref_dir)
    count = retriever.build_index()
    assert count >= 0  # Should not crash


def test_retriever_retrieve_returns_list():
    """Retriever should return a list (possibly empty) for any query."""
    ref_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "reference_documents"
    )
    if not os.path.exists(ref_dir):
        pytest.skip("Reference documents directory not found.")

    retriever = RAGRetriever(ref_dir)
    retriever.build_index()

    results = retriever.retrieve("machine learning and artificial intelligence", top_k=5)
    assert isinstance(results, list)
    for r in results:
        assert "doc_name" in r
        assert "chunk" in r
        assert "score" in r


def test_retriever_empty_dir(tmp_path):
    """Retriever with empty directory should return 0 docs and empty results."""
    retriever = RAGRetriever(str(tmp_path))
    count = retriever.build_index()
    assert count == 0

    results = retriever.retrieve("any query")
    assert results == []
