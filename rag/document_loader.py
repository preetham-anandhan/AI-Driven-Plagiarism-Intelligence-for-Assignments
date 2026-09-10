"""
Document Loader - Extracts text from PDF, DOCX, and TXT files.
"""
import os
from pathlib import Path


def load_txt(file_path: str) -> str:
    """Load plain text file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_pdf(file_path: str) -> str:
    """Load PDF file using pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n".join(text_parts)
    except Exception as e:
        raise ValueError(f"Failed to read PDF: {e}")


def load_docx(file_path: str) -> str:
    """Load DOCX file using python-docx."""
    try:
        from docx import Document
        doc = Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n".join(paragraphs)
    except Exception as e:
        raise ValueError(f"Failed to read DOCX: {e}")


def extract_text_from_file(file_path: str) -> str:
    """
    Extract text from a file based on its extension.
    Supports: .txt, .pdf, .docx
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".txt":
        return load_txt(file_path)
    elif ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".docx":
        return load_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """
    Extract text from file bytes (used with Streamlit file uploader).
    Saves temporarily and extracts.
    """
    import tempfile

    path = Path(filename)
    ext = path.suffix.lower()

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        text = extract_text_from_file(tmp_path)
    finally:
        os.unlink(tmp_path)

    return text


def load_reference_documents(ref_dir: str) -> list[dict]:
    """
    Load all reference documents from a directory.
    Returns a list of dicts with 'name' and 'text' keys.
    """
    ref_path = Path(ref_dir)
    documents = []

    if not ref_path.exists():
        return documents

    supported = {".txt", ".pdf", ".docx"}
    for file_path in sorted(ref_path.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in supported:
            try:
                text = extract_text_from_file(str(file_path))
                if text.strip():
                    documents.append({"name": file_path.name, "text": text})
            except Exception as e:
                print(f"Warning: Could not load {file_path.name}: {e}")

    return documents
