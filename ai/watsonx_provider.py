"""
IBM watsonx.ai Provider - Integrates IBM Granite for AI-powered plagiarism analysis.
Credentials are loaded from environment variables only.
"""
import os
from typing import List


def is_configured() -> bool:
    """Check if IBM watsonx credentials are available."""
    api_key = os.getenv("IBM_WATSONX_API_KEY", "").strip()
    project_id = os.getenv("IBM_WATSONX_PROJECT_ID", "").strip()
    url = os.getenv("IBM_WATSONX_URL", "").strip()
    return bool(api_key and project_id and url)


def get_watsonx_client():
    """
    Create and return an IBM watsonx.ai client.
    Raises RuntimeError if credentials are not configured.
    """
    if not is_configured():
        raise RuntimeError("IBM watsonx credentials are not configured.")

    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference

        credentials = Credentials(
            api_key=os.getenv("IBM_WATSONX_API_KEY"),
            url=os.getenv("IBM_WATSONX_URL"),
        )

        model_id = os.getenv("IBM_GRANITE_MODEL", "ibm/granite-13b-instruct-v2")
        project_id = os.getenv("IBM_WATSONX_PROJECT_ID")

        model = ModelInference(
            model_id=model_id,
            credentials=credentials,
            project_id=project_id,
            params={
                "max_new_tokens": 800,
                "temperature": 0.3,
                "repetition_penalty": 1.1,
            },
        )
        return model
    except ImportError:
        raise RuntimeError(
            "ibm-watsonx-ai package is not installed. "
            "Install it with: pip install ibm-watsonx-ai"
        )


def build_analysis_prompt(
    assignment_text: str,
    retrieved_chunks: List[dict],
    exact_matches: List[dict],
    semantic_matches: List[dict],
    overall_score: float,
) -> str:
    """Build the analysis prompt for IBM Granite."""
    # Summarise evidence
    ref_docs = set()
    for m in exact_matches + semantic_matches:
        ref_docs.add(m["doc_name"])

    top_exact = ""
    if exact_matches:
        m = exact_matches[0]
        top_exact = (
            f"Strongest exact match: {m['doc_name']} - {m['similarity']}% similarity.\n"
            f"Assignment passage: {m['assignment_passage'][:200]}\n"
            f"Reference passage: {m['reference_passage'][:200]}\n"
        )

    top_semantic = ""
    if semantic_matches:
        m = semantic_matches[0]
        top_semantic = (
            f"Strongest semantic match: {m['doc_name']} - {m['similarity']}% similarity.\n"
            f"Assignment passage: {m['assignment_passage'][:200]}\n"
            f"Reference passage: {m['reference_passage'][:200]}\n"
        )

    prompt = f"""You are an academic plagiarism analysis assistant. Analyze the following plagiarism detection results and provide a clear, balanced, and professional explanation.

ANALYSIS DATA:
- Overall Similarity Score: {overall_score:.1f}%
- Exact/Text Matches Found: {len(exact_matches)}
- Semantic/Paraphrase Matches Found: {len(semantic_matches)}
- Reference Documents Involved: {', '.join(sorted(ref_docs)) if ref_docs else 'None'}

{top_exact}
{top_semantic}

Please provide:
1. A brief summary of the findings
2. The main suspicious similarities identified
3. Whether the similarities suggest direct copying or paraphrasing
4. An overall assessment
5. A recommendation for human review

Important: Be balanced and fair. Similarity scores are indicators, not proof of academic misconduct. The analysis should support human review, not replace it.

Response:"""

    return prompt


def generate_watsonx_analysis(
    assignment_text: str,
    retrieved_chunks: List[dict],
    exact_matches: List[dict],
    semantic_matches: List[dict],
    overall_score: float,
) -> str:
    """
    Generate plagiarism analysis using IBM Granite via watsonx.ai.

    Returns:
        Analysis text string.
    """
    model = get_watsonx_client()
    prompt = build_analysis_prompt(
        assignment_text, retrieved_chunks, exact_matches, semantic_matches, overall_score
    )

    response = model.generate_text(prompt=prompt)
    return response.strip()
