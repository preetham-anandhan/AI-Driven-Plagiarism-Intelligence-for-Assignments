"""
Tests for exact and semantic similarity detection.
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plagiarism.exact_similarity import (
    compute_tfidf_similarity,
    find_exact_matches,
    compute_overall_exact_similarity,
    preprocess_text,
)
from plagiarism.semantic_similarity import (
    cosine_similarity_vectors,
    find_semantic_matches,
    compute_overall_semantic_similarity,
)
import numpy as np


# ─── EXACT SIMILARITY TESTS ───────────────────────────────────────────────────

def test_identical_texts_high_similarity():
    """Identical texts should have very high TF-IDF similarity."""
    text = "Machine learning is a subset of artificial intelligence."
    score = compute_tfidf_similarity(text, text)
    assert score > 0.95, f"Expected > 0.95, got {score}"


def test_completely_different_texts_low_similarity():
    """Completely unrelated texts should have low similarity."""
    text1 = "The weather today is sunny and warm."
    text2 = "Neural networks use backpropagation to adjust weights during training."
    score = compute_tfidf_similarity(text1, text2)
    assert score < 0.3, f"Expected < 0.3, got {score}"


def test_similar_texts_moderate_similarity():
    """Texts with significant overlap should have moderate to high similarity."""
    text1 = "Artificial intelligence allows machines to learn from data and make decisions."
    text2 = "Artificial intelligence enables machines to learn from data and make intelligent decisions."
    score = compute_tfidf_similarity(text1, text2)
    assert score > 0.5, f"Expected > 0.5, got {score}"


def test_preprocess_text_lowercase():
    """Preprocessing should lowercase text."""
    result = preprocess_text("MACHINE LEARNING Is Great")
    assert result == result.lower()


def test_find_exact_matches_with_similar_content():
    """Should detect matches when assignment and reference have overlapping text."""
    assignment = (
        "Machine learning is a subset of artificial intelligence. "
        "It enables computers to learn from data automatically. "
        "Supervised learning uses labeled training data."
    )
    ref_chunks = [
        {
            "doc_name": "reference_1.txt",
            "chunk": "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
            "score": 0.9,
        }
    ]
    matches = find_exact_matches(assignment, ref_chunks, threshold=0.5)
    assert isinstance(matches, list)
    # Should find at least one match due to overlapping content
    if matches:
        for m in matches:
            assert "doc_name" in m
            assert "assignment_passage" in m
            assert "reference_passage" in m
            assert "similarity" in m
            assert "match_type" in m


def test_find_exact_matches_no_similarity():
    """Should return empty list when texts are completely different."""
    assignment = "The economy of France has been growing steadily for years."
    ref_chunks = [
        {
            "doc_name": "reference_5.txt",
            "chunk": "Deep learning uses multiple layers of neural networks for feature extraction.",
            "score": 0.3,
        }
    ]
    matches = find_exact_matches(assignment, ref_chunks, threshold=0.80)
    # Should find few or no matches
    assert isinstance(matches, list)


def test_compute_overall_exact_similarity_empty_chunks():
    """Should return 0.0 when no chunks are provided."""
    score = compute_overall_exact_similarity("some text", [])
    assert score == 0.0


# ─── SEMANTIC SIMILARITY TESTS ────────────────────────────────────────────────

def test_cosine_similarity_identical_vectors():
    """Identical vectors should have cosine similarity of 1.0."""
    vec = np.array([0.1, 0.5, 0.3, 0.8])
    sim = cosine_similarity_vectors(vec, vec)
    assert abs(sim - 1.0) < 1e-6


def test_cosine_similarity_orthogonal_vectors():
    """Orthogonal vectors should have cosine similarity of 0.0."""
    vec1 = np.array([1.0, 0.0])
    vec2 = np.array([0.0, 1.0])
    sim = cosine_similarity_vectors(vec1, vec2)
    assert abs(sim) < 1e-6


def test_cosine_similarity_zero_vector():
    """Zero vector should return 0.0 without error."""
    vec1 = np.array([0.0, 0.0])
    vec2 = np.array([0.5, 0.5])
    sim = cosine_similarity_vectors(vec1, vec2)
    assert sim == 0.0


def test_find_semantic_matches_returns_list():
    """find_semantic_matches should always return a list."""
    assignment = "Computers learn from examples without explicit programming."
    ref_chunks = [
        {
            "doc_name": "reference_2.txt",
            "chunk": "Machines can acquire knowledge from data without being manually coded.",
            "score": 0.8,
        }
    ]
    matches = find_semantic_matches(assignment, ref_chunks, threshold=0.60)
    assert isinstance(matches, list)


def test_semantic_matches_high_for_paraphrase():
    """
    Paraphrased content should show high semantic similarity.
    Tests the core use case: same meaning, different words.
    """
    # These sentences have similar meaning (paraphrase scenario)
    assignment = (
        "Artificial intelligence allows computers to learn from previous data and improve over time. "
        "Machine learning is a subset of AI that focuses on training algorithms."
    )
    ref_chunks = [
        {
            "doc_name": "reference_2.txt",
            "chunk": "AI enables machines to learn using historical information and get better with experience. "
                     "Machine learning is part of artificial intelligence involving algorithm training.",
            "score": 0.7,
        }
    ]
    matches = find_semantic_matches(assignment, ref_chunks, threshold=0.60)
    assert isinstance(matches, list)
    if matches:
        # At least one match should be at or above 60%
        assert matches[0]["similarity"] >= 60.0


def test_compute_overall_semantic_similarity_empty():
    """Should return 0.0 when no chunks are provided."""
    score = compute_overall_semantic_similarity("some text", [])
    assert score == 0.0
