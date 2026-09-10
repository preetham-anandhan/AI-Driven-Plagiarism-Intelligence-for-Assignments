"""
Exact Similarity - TF-IDF + cosine similarity for detecting direct/near-exact copying.
"""
from typing import List, Tuple
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def preprocess_text(text: str) -> str:
    """Basic text cleaning."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    # Simple sentence splitter on punctuation
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def compute_tfidf_similarity(text1: str, text2: str) -> float:
    """
    Compute TF-IDF cosine similarity between two texts.

    Returns:
        Float between 0 and 1.
    """
    docs = [preprocess_text(text1), preprocess_text(text2)]
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(docs)
        score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(score)
    except Exception:
        return 0.0


def find_exact_matches(
    assignment_text: str,
    retrieved_chunks: List[dict],
    threshold: float = 0.70,
) -> List[dict]:
    """
    Find passages in the assignment that are very similar to reference chunks.

    Args:
        assignment_text: Full text of the uploaded assignment.
        retrieved_chunks: List of retrieved reference chunks (from RAG).
        threshold: Minimum TF-IDF cosine similarity to report.

    Returns:
        List of match dicts with keys:
            - doc_name, assignment_passage, reference_passage, similarity, match_type
    """
    assignment_sentences = split_into_sentences(assignment_text)
    matches = []
    seen_pairs = set()

    for ref_chunk in retrieved_chunks:
        ref_text = ref_chunk["chunk"]
        ref_doc = ref_chunk["doc_name"]
        ref_sentences = split_into_sentences(ref_text)

        # Compare assignment sentence windows against reference sentence windows
        for a_idx, a_sent in enumerate(assignment_sentences):
            # Build a small window around the sentence
            a_start = max(0, a_idx - 1)
            a_end = min(len(assignment_sentences), a_idx + 3)
            a_passage = " ".join(assignment_sentences[a_start:a_end])

            for r_idx, r_sent in enumerate(ref_sentences):
                r_start = max(0, r_idx - 1)
                r_end = min(len(ref_sentences), r_idx + 3)
                r_passage = " ".join(ref_sentences[r_start:r_end])

                pair_key = (a_passage[:60], r_passage[:60])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                sim = compute_tfidf_similarity(a_passage, r_passage)
                if sim >= threshold:
                    matches.append({
                        "doc_name": ref_doc,
                        "assignment_passage": a_passage,
                        "reference_passage": r_passage,
                        "similarity": round(sim * 100, 1),
                        "match_type": "Exact Match" if sim >= 0.85 else "High Similarity",
                    })

    # Deduplicate and sort by similarity
    matches.sort(key=lambda x: x["similarity"], reverse=True)

    # Keep top 10 unique matches
    final_matches = []
    seen_assign = set()
    for m in matches:
        key = m["assignment_passage"][:50]
        if key not in seen_assign:
            seen_assign.add(key)
            final_matches.append(m)
        if len(final_matches) >= 10:
            break

    return final_matches


def compute_overall_exact_similarity(assignment_text: str, retrieved_chunks: List[dict]) -> float:
    """
    Compute an overall exact similarity score by averaging TF-IDF similarity
    against all retrieved reference chunks.

    Returns:
        Float between 0 and 1.
    """
    if not retrieved_chunks:
        return 0.0

    scores = []
    for chunk in retrieved_chunks[:10]:  # Use top 10 chunks
        sim = compute_tfidf_similarity(assignment_text, chunk["chunk"])
        scores.append(sim)

    return float(max(scores)) if scores else 0.0
