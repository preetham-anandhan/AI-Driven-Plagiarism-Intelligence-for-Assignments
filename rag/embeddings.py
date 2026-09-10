"""
Embeddings - Generates sentence embeddings using sentence-transformers.
"""
from typing import List
import numpy as np


# Module-level model cache to avoid reloading
_model = None
_model_name = "all-MiniLM-L6-v2"


def get_model():
    """Load and cache the sentence transformer model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(_model_name)
    return _model


def generate_embeddings(texts: List[str]) -> np.ndarray:
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of text strings.

    Returns:
        NumPy array of shape (n_texts, embedding_dim).
    """
    if not texts:
        return np.array([])

    model = get_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


def generate_single_embedding(text: str) -> np.ndarray:
    """
    Generate embedding for a single text.

    Args:
        text: Input text string.

    Returns:
        NumPy array of shape (embedding_dim,).
    """
    model = get_model()
    embedding = model.encode([text], convert_to_numpy=True, show_progress_bar=False)
    return embedding[0]
