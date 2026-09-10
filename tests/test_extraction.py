"""
Tests for PDF and text extraction.
"""
import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.document_loader import (
    load_txt,
    extract_text_from_file,
    extract_text_from_bytes,
    load_reference_documents,
)


@pytest.fixture
def sample_txt_file(tmp_path):
    """Create a temporary TXT file."""
    content = "Machine learning is a subset of artificial intelligence.\nIt enables computers to learn from data."
    file_path = tmp_path / "sample.txt"
    file_path.write_text(content, encoding="utf-8")
    return str(file_path), content


def test_load_txt(sample_txt_file):
    """Test plain text file loading."""
    file_path, expected = sample_txt_file
    text = load_txt(file_path)
    assert "Machine learning" in text
    assert "artificial intelligence" in text
    assert len(text) > 0


def test_extract_text_from_txt_file(sample_txt_file):
    """Test extract_text_from_file with a TXT file."""
    file_path, _ = sample_txt_file
    text = extract_text_from_file(file_path)
    assert isinstance(text, str)
    assert len(text) > 10


def test_extract_text_from_bytes_txt():
    """Test extraction from bytes (simulating Streamlit upload)."""
    content = b"This is a test assignment about artificial intelligence."
    text = extract_text_from_bytes(content, "test.txt")
    assert "artificial intelligence" in text


def test_unsupported_file_type(tmp_path):
    """Test that unsupported file types raise ValueError."""
    bad_file = tmp_path / "bad.xyz"
    bad_file.write_text("some content")
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_file(str(bad_file))


def test_load_reference_documents():
    """Test loading reference documents from the data directory."""
    ref_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "reference_documents"
    )
    if not os.path.exists(ref_dir):
        pytest.skip("Reference documents directory not found.")

    docs = load_reference_documents(ref_dir)
    assert isinstance(docs, list)
    # Should have at least some documents if the directory exists with content
    if docs:
        for doc in docs:
            assert "name" in doc
            assert "text" in doc
            assert len(doc["text"]) > 0


def test_load_empty_directory(tmp_path):
    """Test loading from an empty directory returns empty list."""
    docs = load_reference_documents(str(tmp_path))
    assert docs == []


def test_load_nonexistent_directory():
    """Test loading from a nonexistent directory returns empty list."""
    docs = load_reference_documents("/nonexistent/path/12345")
    assert docs == []
