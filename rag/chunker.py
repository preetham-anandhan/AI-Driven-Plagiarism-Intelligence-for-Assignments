"""
Text Chunker - Splits documents into manageable chunks for embedding.
"""
import re
from typing import List


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks by word count.

    Args:
        text: Input text to chunk.
        chunk_size: Approximate number of words per chunk.
        overlap: Number of words to overlap between chunks.

    Returns:
        List of text chunks.
    """
    # Clean up whitespace
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap

    return chunks


def chunk_by_paragraph(text: str, max_words: int = 400) -> List[str]:
    """
    Split text into chunks by paragraph boundaries.
    Large paragraphs are further split by word count.

    Args:
        text: Input text.
        max_words: Maximum words per chunk.

    Returns:
        List of text chunks.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            chunks.append(para)
        else:
            # Split large paragraphs
            sub_chunks = chunk_text(para, chunk_size=max_words, overlap=30)
            chunks.extend(sub_chunks)

    return chunks
