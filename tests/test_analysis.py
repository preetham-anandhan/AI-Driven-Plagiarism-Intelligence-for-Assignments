"""
Tests for the full analysis pipeline.
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.analysis_service import analyze_assignment, _compute_overall_score, reset_retriever
from agents.plagiarism_agent import PlagiarismAnalysisAgent
from ai.demo_provider import generate_demo_analysis
from database.database import init_db, save_result, get_recent_results


# ─── ANALYSIS SERVICE TESTS ───────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_retriever_before_each():
    """Reset retriever before each test to avoid state leakage."""
    reset_retriever()
    yield
    reset_retriever()


def test_analyze_assignment_returns_dict():
    """analyze_assignment should return a dict with expected keys."""
    ref_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "reference_documents"
    )
    if not os.path.exists(ref_dir) or not os.listdir(ref_dir):
        pytest.skip("Reference documents not available.")

    text = (
        "Machine learning is a subset of artificial intelligence that enables "
        "computers to learn from data. Deep learning uses neural networks."
    )

    result = analyze_assignment(text, "test_assignment.txt")

    assert isinstance(result, dict)
    assert "overall_score" in result
    assert "exact_matches" in result
    assert "semantic_matches" in result
    assert "analysis_text" in result
    assert "risk_level" in result
    assert "ai_provider" in result
    assert "word_count" in result


def test_analyze_assignment_score_in_range():
    """Overall score should be between 0 and 100."""
    ref_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "reference_documents"
    )
    if not os.path.exists(ref_dir) or not os.listdir(ref_dir):
        pytest.skip("Reference documents not available.")

    text = "Natural language processing deals with the interaction between computers and humans."
    result = analyze_assignment(text, "test_nlp.txt")

    assert 0 <= result["overall_score"] <= 100


def test_compute_overall_score_no_matches():
    """Overall score with no matches should be near 0."""
    score = _compute_overall_score(0.0, 0.0, [], [])
    assert score == 0.0


def test_compute_overall_score_high():
    """High exact and semantic scores should produce high overall score."""
    fake_exact = [
        {"similarity": 95.0, "doc_name": "ref.txt",
         "assignment_passage": "text", "reference_passage": "text", "match_type": "Exact"},
    ]
    fake_semantic = [
        {"similarity": 90.0, "doc_name": "ref.txt",
         "assignment_passage": "text2", "reference_passage": "text2", "match_type": "Semantic"},
    ]
    score = _compute_overall_score(0.90, 0.85, fake_exact, fake_semantic)
    assert score > 50.0


# ─── PLAGIARISM AGENT TESTS ───────────────────────────────────────────────────

def test_agent_run_returns_dict():
    """Agent should return a dict with expected keys."""
    agent = PlagiarismAnalysisAgent()
    result = agent.run(
        assignment_text="Machine learning enables learning from data.",
        retrieved_chunks=[{
            "doc_name": "ref.txt", "chunk": "ML allows data-driven learning.", "score": 0.8
        }],
        exact_matches=[],
        semantic_matches=[],
        overall_score=35.0,
    )
    assert isinstance(result, dict)
    assert "analysis_text" in result
    assert "provider" in result
    assert "risk_level" in result
    assert "overall_score" in result


def test_agent_risk_levels():
    """Agent should map scores to correct risk levels."""
    agent = PlagiarismAnalysisAgent()
    assert agent._get_risk_level(10) == "Low Similarity"
    assert agent._get_risk_level(35) == "Moderate Similarity"
    assert agent._get_risk_level(65) == "High Similarity"
    assert agent._get_risk_level(85) == "Very High Similarity"


# ─── DEMO PROVIDER TESTS ──────────────────────────────────────────────────────

def test_demo_provider_generates_text():
    """Demo provider should generate non-empty analysis text."""
    text = generate_demo_analysis(
        assignment_text="AI enables machine learning from data.",
        retrieved_chunks=[{"doc_name": "ref.txt", "chunk": "ML text", "score": 0.7}],
        exact_matches=[{
            "doc_name": "ref.txt",
            "assignment_passage": "AI enables machine learning.",
            "reference_passage": "Artificial intelligence enables machine learning.",
            "similarity": 80.0,
            "match_type": "Exact Match",
        }],
        semantic_matches=[],
        overall_score=72.0,
    )
    assert isinstance(text, str)
    assert len(text) > 100
    assert "72.0%" in text or "72%" in text


def test_demo_provider_low_score():
    """Demo provider should mention low risk for low scores."""
    text = generate_demo_analysis(
        assignment_text="Completely original content here.",
        retrieved_chunks=[],
        exact_matches=[],
        semantic_matches=[],
        overall_score=5.0,
    )
    assert "low" in text.lower() or "original" in text.lower()


def test_demo_provider_high_score():
    """Demo provider should recommend review for very high scores."""
    text = generate_demo_analysis(
        assignment_text="Copied text.",
        retrieved_chunks=[],
        exact_matches=[{
            "doc_name": "ref.txt",
            "assignment_passage": "Copied text passage.",
            "reference_passage": "Reference text passage.",
            "similarity": 96.0,
            "match_type": "Exact Match",
        }],
        semantic_matches=[],
        overall_score=90.0,
    )
    assert "review" in text.lower() or "high" in text.lower()


# ─── DATABASE TESTS ───────────────────────────────────────────────────────────

def test_database_save_and_retrieve(tmp_path, monkeypatch):
    """Test saving and retrieving from the database."""
    import database.database as db_module
    original_path = db_module.DB_PATH
    db_module.DB_PATH = tmp_path / "test.db"

    try:
        init_db()
        row_id = save_result(
            filename="test.txt",
            word_count=200,
            overall_similarity=65.0,
            risk_level="High Similarity",
            exact_match_count=2,
            semantic_match_count=3,
            reference_docs_found=2,
            ai_provider="Demo Mode",
            ai_summary="Test summary here.",
        )
        assert row_id is not None
        assert row_id > 0

        results = get_recent_results(5)
        assert len(results) >= 1
        assert results[0]["filename"] == "test.txt"
        assert abs(results[0]["overall_similarity"] - 65.0) < 0.01
    finally:
        db_module.DB_PATH = original_path
