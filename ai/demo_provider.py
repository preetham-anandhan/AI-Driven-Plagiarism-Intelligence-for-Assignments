"""
Demo AI Provider - Generates analysis explanations without IBM credentials.
Used automatically when IBM_WATSONX_API_KEY is not configured.
"""
from typing import List


def generate_demo_analysis(
    assignment_text: str,
    retrieved_chunks: List[dict],
    exact_matches: List[dict],
    semantic_matches: List[dict],
    overall_score: float,
) -> str:
    """
    Generate a realistic-looking plagiarism analysis using template logic.

    Args:
        assignment_text: Uploaded assignment text.
        retrieved_chunks: RAG-retrieved reference chunks.
        exact_matches: List of exact similarity matches.
        semantic_matches: List of semantic similarity matches.
        overall_score: Overall similarity percentage (0-100).

    Returns:
        Analysis text string.
    """
    # Collect reference documents involved
    ref_docs = set()
    for m in exact_matches:
        ref_docs.add(m["doc_name"])
    for m in semantic_matches:
        ref_docs.add(m["doc_name"])

    ref_list = ", ".join(sorted(ref_docs)) if ref_docs else "no specific reference"

    # Determine risk level
    if overall_score < 20:
        risk = "low"
        risk_description = "The assignment appears largely original."
        recommendation = (
            "The similarity level is low. The submission appears to be primarily original work. "
            "No immediate review concern, but standard academic checks are advised."
        )
    elif overall_score < 50:
        risk = "moderate"
        risk_description = "Some similar content was found, which may indicate paraphrasing or common sources."
        recommendation = (
            "The similarity level is moderate. The instructor may wish to review the flagged passages "
            "to determine whether citations are appropriate and whether content is properly attributed."
        )
    elif overall_score < 75:
        risk = "high"
        risk_description = "Significant similarity was detected across multiple reference documents."
        recommendation = (
            "The similarity level is high. This submission should be reviewed manually. "
            "The flagged passages contain content that closely matches reference documents. "
            "The student should be asked to explain sources and citations."
        )
    else:
        risk = "very high"
        risk_description = "Very high similarity detected. Substantial portions match reference documents closely."
        recommendation = (
            "The similarity level is very high. Immediate manual review is strongly recommended. "
            "Multiple passages appear to have been copied or minimally paraphrased from the reference documents. "
            "This submission requires careful academic integrity review."
        )

    # Top exact match details
    exact_details = ""
    if exact_matches:
        top = exact_matches[0]
        exact_details = (
            f"\n\nThe strongest exact match is with {top['doc_name']}, "
            f"showing {top['similarity']}% text-level similarity. "
            f"The passage begins: \"{top['assignment_passage'][:120]}...\""
        )

    # Top semantic match details
    semantic_details = ""
    semantic_only = [m for m in semantic_matches
                     if not any(e["assignment_passage"][:40] == m["assignment_passage"][:40]
                                for e in exact_matches)]
    if semantic_only:
        top_sem = semantic_only[0]
        semantic_details = (
            f"\n\nA semantically similar passage was found in {top_sem['doc_name']}, "
            f"with {top_sem['similarity']}% semantic similarity. "
            f"This suggests the content may have been paraphrased rather than directly copied."
        )

    # Build analysis
    n_exact = len(exact_matches)
    n_semantic = len([m for m in semantic_matches
                      if not any(e["assignment_passage"][:40] == m["assignment_passage"][:40]
                                 for e in exact_matches)])
    word_count = len(assignment_text.split())

    analysis = f"""PLAGIARISM ANALYSIS SUMMARY
{'=' * 50}

Assignment Overview:
The submitted assignment contains approximately {word_count:,} words and was compared against 
{len(set(r['doc_name'] for r in retrieved_chunks))} reference documents from the knowledge base.

Similarity Findings:
Overall Similarity Score: {overall_score:.1f}%
Risk Level: {risk.upper()} SIMILARITY

{risk_description}

Detailed Findings:
• Exact/High-Similarity Matches Found: {n_exact}
• Semantic/Paraphrase Matches Found: {n_semantic}
• Reference Documents Involved: {ref_list if ref_docs else "None identified"}
{exact_details}
{semantic_details}

Interpretation:
{"Exact matches indicate text that has been directly copied or very minimally changed. " if n_exact > 0 else ""}
{"Semantic matches suggest content with similar meaning but different wording, which may indicate paraphrasing. " if n_semantic > 0 else ""}
{"The overall similarity is calculated from both exact (TF-IDF) and semantic (embedding) comparisons." if (n_exact + n_semantic) > 0 else "No significant similarities were detected in this assignment."}

Recommendation:
{recommendation}

Disclaimer:
This analysis is generated by an automated AI system and is intended as an indicator only. 
Similarity does not automatically constitute academic misconduct. Final decisions must be 
made through human review and consideration of context, citations, and academic policies.

AI Provider: Demo Mode (IBM Granite credentials not configured)
"""

    return analysis.strip()
