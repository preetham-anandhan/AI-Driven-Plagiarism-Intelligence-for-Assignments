"""
Analysis Service - Orchestrates the full plagiarism detection pipeline.
"""
from typing import Optional
import sys
import os

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.retriever import RAGRetriever
from rag.chunker import chunk_by_paragraph
from plagiarism.exact_similarity import find_exact_matches, compute_overall_exact_similarity
from plagiarism.semantic_similarity import find_semantic_matches, compute_overall_semantic_similarity
from agents.plagiarism_agent import PlagiarismAnalysisAgent
from database.database import save_result

# Default reference documents directory
REFERENCE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "reference_documents"
)

# Singleton retriever (built once per session)
_retriever: Optional[RAGRetriever] = None


def get_retriever() -> RAGRetriever:
    """Get or build the RAG retriever singleton."""
    global _retriever
    if _retriever is None or _retriever.vector_store.is_empty():
        _retriever = RAGRetriever(REFERENCE_DIR)
        _retriever.build_index()
    return _retriever


def reset_retriever():
    """Force rebuild the retriever (e.g., after adding new reference docs)."""
    global _retriever
    _retriever = None


def analyze_assignment(
    assignment_text: str,
    filename: str,
    top_k_retrieval: int = 15,
) -> dict:
    """
    Full plagiarism analysis pipeline.

    Args:
        assignment_text: Extracted text from the uploaded assignment.
        filename: Name of the uploaded file.
        top_k_retrieval: Number of RAG chunks to retrieve.

    Returns:
        Dict containing all analysis results.
    """
    # Step 1: RAG Retrieval
    retriever = get_retriever()
    assignment_chunks = chunk_by_paragraph(assignment_text, max_words=150)
    retrieved_chunks = retriever.retrieve_for_chunks(assignment_chunks, top_k_per_chunk=5)

    # Trim to top_k for further processing
    retrieved_chunks = retrieved_chunks[:top_k_retrieval]

    # Step 2: Exact Similarity Detection
    exact_matches = find_exact_matches(
        assignment_text, retrieved_chunks, threshold=0.65
    )
    exact_score = compute_overall_exact_similarity(assignment_text, retrieved_chunks)

    # Step 3: Semantic Similarity Detection
    semantic_matches = find_semantic_matches(
        assignment_text, retrieved_chunks, threshold=0.70
    )
    semantic_score = compute_overall_semantic_similarity(assignment_text, retrieved_chunks)

    # Step 4: Calculate Overall Score
    overall_score = _compute_overall_score(exact_score, semantic_score, exact_matches, semantic_matches)

    # Step 5: AI Agent Analysis
    agent = PlagiarismAnalysisAgent()
    agent_result = agent.run(
        assignment_text=assignment_text,
        retrieved_chunks=retrieved_chunks,
        exact_matches=exact_matches,
        semantic_matches=semantic_matches,
        overall_score=overall_score,
    )

    # Step 6: Count unique reference docs
    all_docs = set()
    for m in exact_matches + semantic_matches:
        all_docs.add(m["doc_name"])

    # Step 7: Save to database
    word_count = len(assignment_text.split())
    save_result(
        filename=filename,
        word_count=word_count,
        overall_similarity=overall_score,
        risk_level=agent_result["risk_level"],
        exact_match_count=len(exact_matches),
        semantic_match_count=len(semantic_matches),
        reference_docs_found=len(all_docs),
        ai_provider=agent_result["provider"],
        ai_summary=agent_result["analysis_text"][:500],
    )

    return {
        "filename": filename,
        "word_count": word_count,
        "char_count": len(assignment_text),
        "retrieved_chunks": retrieved_chunks,
        "exact_matches": exact_matches,
        "semantic_matches": semantic_matches,
        "exact_score": round(exact_score * 100, 1),
        "semantic_score": round(semantic_score * 100, 1),
        "overall_score": round(overall_score, 1),
        "risk_level": agent_result["risk_level"],
        "analysis_text": agent_result["analysis_text"],
        "ai_provider": agent_result["provider"],
        "reference_docs_found": len(all_docs),
    }


def _compute_overall_score(
    exact_score: float,
    semantic_score: float,
    exact_matches: list,
    semantic_matches: list,
) -> float:
    """
    Compute the overall similarity score.

    Weights:
    - 50% from max of exact/semantic score
    - 30% from number of matches found
    - 20% from average match similarity in top matches
    """
    # Base score: weighted combo of exact and semantic
    base = max(exact_score, semantic_score) * 0.6 + min(exact_score, semantic_score) * 0.4

    # Boost from number of matches
    n_matches = len(exact_matches) + len(semantic_matches)
    match_boost = min(n_matches / 20.0, 0.3)  # Max 30% boost

    # Average similarity from top matches
    all_similarities = [m["similarity"] / 100.0 for m in (exact_matches + semantic_matches)[:5]]
    avg_top_sim = sum(all_similarities) / len(all_similarities) if all_similarities else 0.0

    # Combine
    score = (base * 0.6) + (match_boost * 0.2) + (avg_top_sim * 0.2)
    return min(score * 100, 100.0)
