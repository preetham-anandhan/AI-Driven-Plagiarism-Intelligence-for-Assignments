"""
Semantic Similarity - Uses sentence embeddings to detect paraphrased or
semantically similar content even when wording differs.
"""
from typing import List
import numpy as np

from rag.chunker import chunk_by_paragraph
from rag.embeddings import generate_embeddings


def cosine_similarity_vectors(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def find_semantic_matches(
    assignment_text: str,
    retrieved_chunks: List[dict],
    threshold: float = 0.70,
) -> List[dict]:
    """
    Find semantically similar passages between assignment and reference chunks.

    Args:
        assignment_text: Full uploaded assignment text.
        retrieved_chunks: Reference chunks from RAG retrieval.
        threshold: Minimum cosine similarity to flag a semantic match.

    Returns:
        List of match dicts with:
            - doc_name, assignment_passage, reference_passage, similarity, match_type
    """
    # Chunk the assignment text
    assignment_chunks = chunk_by_paragraph(assignment_text, max_words=100)
    if not assignment_chunks:
        return []

    ref_texts = [c["chunk"] for c in retrieved_chunks]
    ref_names = [c["doc_name"] for c in retrieved_chunks]

    if not ref_texts:
        return []

    # Generate embeddings for assignment chunks and reference chunks
    assign_embeddings = generate_embeddings(assignment_chunks)
    ref_embeddings = generate_embeddings(ref_texts)

    matches = []
    seen_pairs = set()

    for a_idx, a_emb in enumerate(assign_embeddings):
        a_chunk = assignment_chunks[a_idx]

        for r_idx, r_emb in enumerate(ref_embeddings):
            r_chunk = ref_texts[r_idx]
            r_doc = ref_names[r_idx]

            pair_key = (a_chunk[:50], r_chunk[:50])
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            sim = cosine_similarity_vectors(a_emb, r_emb)

            if sim >= threshold:
                # Determine match type
                if sim >= 0.90:
                    match_type = "Exact Match"
                elif sim >= 0.80:
                    match_type = "High Semantic Match"
                else:
                    match_type = "Semantic Match"

                matches.append({
                    "doc_name": r_doc,
                    "assignment_passage": a_chunk,
                    "reference_passage": r_chunk,
                    "similarity": round(sim * 100, 1),
                    "match_type": match_type,
                })

    # Sort by similarity
    matches.sort(key=lambda x: x["similarity"], reverse=True)

    # Keep top 10 unique assignment passages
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


def compute_overall_semantic_similarity(
    assignment_text: str,
    retrieved_chunks: List[dict],
) -> float:
    """
    Compute overall semantic similarity between the assignment and retrieved chunks.

    Returns:
        Float between 0 and 1 (max similarity found).
    """
    if not retrieved_chunks:
        return 0.0

    assign_chunks = chunk_by_paragraph(assignment_text, max_words=150)
    if not assign_chunks:
        return 0.0

    ref_texts = [c["chunk"] for c in retrieved_chunks[:10]]

    assign_embeddings = generate_embeddings(assign_chunks)
    ref_embeddings = generate_embeddings(ref_texts)

    max_sim = 0.0
    similarities = []

    for a_emb in assign_embeddings:
        for r_emb in ref_embeddings:
            sim = cosine_similarity_vectors(a_emb, r_emb)
            similarities.append(sim)
            if sim > max_sim:
                max_sim = sim

    # Use a weighted combination: top similarity + mean of top 5
    if similarities:
        top5 = sorted(similarities, reverse=True)[:5]
        weighted = 0.6 * max_sim + 0.4 * (sum(top5) / len(top5))
        return float(weighted)

    return 0.0
