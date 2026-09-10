"""
Plagiarism Analysis Agent - Single AI agent that orchestrates the analysis
and produces an explainable plagiarism intelligence report.
"""
from typing import List
import os


class PlagiarismAnalysisAgent:
    """
    The Plagiarism Analysis Agent receives detection results and uses
    an AI provider (IBM Granite or Demo) to generate an explanation.
    """

    def __init__(self):
        self.provider_name = self._detect_provider()

    def _detect_provider(self) -> str:
        """Detect which AI provider to use."""
        try:
            from ai.watsonx_provider import is_configured
            if is_configured():
                return "IBM Granite"
        except Exception:
            pass
        return "Demo Mode"

    def run(
        self,
        assignment_text: str,
        retrieved_chunks: List[dict],
        exact_matches: List[dict],
        semantic_matches: List[dict],
        overall_score: float,
    ) -> dict:
        """
        Run the plagiarism analysis and generate an AI explanation.

        Args:
            assignment_text: Full text of the uploaded assignment.
            retrieved_chunks: RAG-retrieved reference chunks.
            exact_matches: Results from exact similarity detection.
            semantic_matches: Results from semantic similarity detection.
            overall_score: Combined similarity score (0–100).

        Returns:
            Dict with keys: analysis_text, provider, overall_score, risk_level
        """
        # Generate analysis text
        analysis_text = self._generate_analysis(
            assignment_text, retrieved_chunks, exact_matches, semantic_matches, overall_score
        )

        # Determine risk level
        risk_level = self._get_risk_level(overall_score)

        return {
            "analysis_text": analysis_text,
            "provider": self.provider_name,
            "overall_score": overall_score,
            "risk_level": risk_level,
        }

    def _generate_analysis(
        self,
        assignment_text: str,
        retrieved_chunks: List[dict],
        exact_matches: List[dict],
        semantic_matches: List[dict],
        overall_score: float,
    ) -> str:
        """Route to the correct AI provider."""
        if self.provider_name == "IBM Granite":
            try:
                from ai.watsonx_provider import generate_watsonx_analysis
                return generate_watsonx_analysis(
                    assignment_text, retrieved_chunks, exact_matches,
                    semantic_matches, overall_score
                )
            except Exception as e:
                # Fallback to demo if IBM call fails
                self.provider_name = f"Demo Mode (IBM error: {str(e)[:60]})"

        from ai.demo_provider import generate_demo_analysis
        return generate_demo_analysis(
            assignment_text, retrieved_chunks, exact_matches,
            semantic_matches, overall_score
        )

    @staticmethod
    def _get_risk_level(score: float) -> str:
        """Map similarity score to risk level."""
        if score <= 20:
            return "Low Similarity"
        elif score <= 50:
            return "Moderate Similarity"
        elif score <= 75:
            return "High Similarity"
        else:
            return "Very High Similarity"
