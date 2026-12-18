# AI-Driven Plagiarism Intelligence for Assignments

A Streamlit web application for analyzing student assignments against a local corpus of reference documents. It combines exact lexical matching (TF-IDF cosine similarity) and semantic matching (sentence-transformer embeddings with FAISS retrieval) and generates explainable plagiarism reports using IBM watsonx.ai (IBM Granite) or a built-in Demo Mode fallback.

## Features

- **Multi-format Document Extraction:** Supports `.pdf` (`pypdf`), `.docx` (`python-docx`), and `.txt` uploads, including multi-file batch uploads.
- **RAG Reference Indexing:** Chunks reference documents in `data/reference_documents/` (`max_words=200`), embeds them with `all-MiniLM-L6-v2`, and indexes them in a FAISS (`IndexFlatL2`) vector store.
- **Dual Similarity Scoring:**
  - **Exact Similarity:** TF-IDF (`ngram_range=(1, 2)`) cosine similarity across 4-sentence sliding windows (`threshold=0.65`).
  - **Semantic Similarity:** Sentence-transformer cosine similarity (`threshold=0.70`) for paraphrased or reworded content.
- **Evidence Comparison:** Deduplicates and ranks matching passages side-by-side in expandable evidence cards, plus a debug view of retrieved reference passages.
- **AI Report Generation:** Uses IBM Granite via `ibm-watsonx-ai` when credentials are configured, or falls back automatically to local template-based Demo Mode analysis.
- **Analysis History:** Persists analysis summaries in a local SQLite database (`data/plagiarism_results.db`).

## Tech Stack

- **UI Framework:** Streamlit (`>=1.35.0`)
- **Document Parsing:** `pypdf`, `python-docx`
- **Similarity and RAG:** `scikit-learn`, `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`, `numpy`
- **LLM Integration (Optional):** `ibm-watsonx-ai` (IBM Granite)
- **Database:** SQLite (`sqlite3` standard library)
- **Testing:** `pytest`

## Project Structure

```text
AI-Driven-Plagiarism-Intelligence-for-Assignments/
├── .env.example
├── .gitignore
├── AICTE_Orchestrate_Project Submission ppt.pptx
├── README.md
├── app.json
├── app.py
├── conftest.py
├── problem statement.pdf
├── pyproject.toml
├── requirements.txt
├── agents/
│   ├── __init__.py
│   └── plagiarism_agent.py
├── ai/
│   ├── __init__.py
│   ├── demo_provider.py
│   └── watsonx_provider.py
├── data/
│   └── reference_documents/
│       ├── ref_artificial_intelligence.txt
│       ├── ref_blockchain.txt
│       ├── ref_climate_change.txt
│       ├── ref_cybersecurity.txt
│       └── ref_renewable_energy.txt
├── database/
│   ├── __init__.py
│   └── database.py
├── plagiarism/
│   ├── __init__.py
│   ├── exact_similarity.py
│   └── semantic_similarity.py
├── rag/
│   ├── __init__.py
│   ├── chunker.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── retriever.py
│   └── vector_store.py
├── services/
│   ├── __init__.py
│   └── analysis_service.py
└── tests/
    ├── __init__.py
    ├── test_analysis.py
    ├── test_extraction.py
    ├── test_rag.py
    └── test_similarity.py
```

## Similarity Scale

| Score Range | Risk Level |
|---|---|
| 0% - 20% | Low Similarity |
| 21% - 50% | Moderate Similarity |
| 51% - 75% | High Similarity |
| 76% - 100% | Very High Similarity |

## Environment Variables

Copy `.env.example` to `.env` if you want to enable IBM watsonx.ai (optional; Demo Mode works without credentials):

| Variable | Required | Default | Description |
|---|---|---|---|
| `IBM_WATSONX_API_KEY` | No | — | IBM Cloud API key for watsonx.ai |
| `IBM_WATSONX_PROJECT_ID` | No | — | IBM watsonx.ai project ID |
| `IBM_WATSONX_URL` | No | — | IBM watsonx.ai endpoint URL (e.g. `https://us-south.ml.cloud.ibm.com`) |
| `IBM_GRANITE_MODEL` | No | `ibm/granite-13b-instruct-v2` | Foundation model ID used for report generation |

## Setup and Run

### Prerequisites

- Python 3.11+

### 1. Create a Virtual Environment and Install Dependencies

```bash
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

Install packages:

```bash
pip install -r requirements.txt
```

Optional (only needed when using IBM watsonx.ai instead of Demo Mode):

```bash
pip install ibm-watsonx-ai
```

### 2. Configure Environment (Optional)

- Windows (PowerShell): `Copy-Item .env.example .env`
- macOS / Linux: `cp .env.example .env`

### 3. Start the Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. Place additional `.txt`, `.pdf`, or `.docx` reference files in `data/reference_documents/` and click **Reload Reference Docs** in the sidebar to re-index them.

## Running Tests

```bash
pytest tests/ -v
```
