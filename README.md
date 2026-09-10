# AI-Driven Plagiarism Intelligence for Assignments

> **Problem Statement No. 10** — AI-Driven Plagiarism Intelligence for Assignments

An AI-powered system that analyzes assignments against reference documents, identifies similar content, and provides explainable plagiarism intelligence.

---

## 🎯 Problem

Academic plagiarism is a growing challenge in educational institutions. Manually reviewing assignments for copied or paraphrased content is time-consuming and inconsistent. There is a need for an automated system that can:

- Detect exact copying and paraphrasing
- Provide evidence of similar passages
- Generate explainable AI analysis
- Support (not replace) human review

---

## 💡 Solution

This system implements a complete AI pipeline:

1. **Assignment Upload** — Users upload PDF, DOCX, or TXT files
2. **Text Extraction** — Text is automatically extracted and preprocessed
3. **RAG Retrieval** — FAISS vector database searches reference documents for similar passages
4. **Exact Similarity** — TF-IDF + cosine similarity detects near-exact copying
5. **Semantic Similarity** — Sentence embeddings detect paraphrased content
6. **AI Analysis** — IBM Granite (or Demo Mode) generates a plain-English explanation
7. **Results Dashboard** — Overall score, risk level, matching evidence, and AI report displayed

---

## 🛠️ Technologies

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| Language | Python 3.11+ |
| AI/LLM | IBM watsonx.ai + IBM Granite |
| RAG | Custom FAISS pipeline |
| Exact Similarity | scikit-learn TF-IDF |
| Semantic Similarity | sentence-transformers |
| Vector Database | FAISS (faiss-cpu) |
| PDF Extraction | pypdf |
| DOCX Extraction | python-docx |
| Storage | SQLite |
| Testing | pytest |

---

## 📁 Project Structure

```
ai-plagiarism-intelligence/
│
├── app.py                          ← Main Streamlit application
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── app.json
│
├── data/
│   └── reference_documents/        ← Add reference assignments here
│       ├── reference_1.txt         ← Machine Learning overview
│       ├── reference_2.txt         ← Artificial Intelligence overview
│       ├── reference_3.txt         ← Neural Networks
│       ├── reference_4.txt         ← Data Science
│       └── reference_5.txt         ← Natural Language Processing
│
├── agents/
│   └── plagiarism_agent.py         ← Single AI analysis agent
│
├── rag/
│   ├── document_loader.py          ← Text extraction (PDF/DOCX/TXT)
│   ├── chunker.py                  ← Text chunking
│   ├── embeddings.py               ← Sentence embeddings
│   ├── vector_store.py             ← FAISS vector store
│   └── retriever.py                ← RAG pipeline
│
├── plagiarism/
│   ├── exact_similarity.py         ← TF-IDF exact matching
│   └── semantic_similarity.py      ← Embedding-based semantic matching
│
├── ai/
│   ├── demo_provider.py            ← Demo Mode (no IBM credentials needed)
│   └── watsonx_provider.py         ← IBM Granite integration
│
├── database/
│   └── database.py                 ← SQLite results storage
│
├── services/
│   └── analysis_service.py         ← Full pipeline orchestration
│
└── tests/
    ├── test_extraction.py
    ├── test_similarity.py
    ├── test_rag.py
    └── test_analysis.py
```

---

## ⚙️ Installation

### 1. Create a virtual environment

```bash
python -m venv .venv
```

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 🔑 IBM Configuration (Optional)

Create a `.env` file from the example:

```bash
cp .env.example .env
```

Edit `.env` with your IBM credentials:

```env
IBM_WATSONX_API_KEY=your_api_key_here
IBM_WATSONX_PROJECT_ID=your_project_id_here
IBM_WATSONX_URL=https://us-south.ml.cloud.ibm.com
IBM_GRANITE_MODEL=ibm/granite-13b-instruct-v2
```

When credentials are set, the sidebar shows:
```
AI Provider: IBM Granite
```

---

## 🎮 Demo Mode

**The application works without IBM credentials.**

If IBM credentials are not configured, the system automatically uses **Demo Mode**, which generates realistic AI-style analysis using local Python logic.

The sidebar shows:
```
AI Provider: Demo Mode
```

Demo Mode demonstrates all features — only the AI explanation source differs.

---

## 📄 Adding Reference Documents

Place any `.pdf`, `.docx`, or `.txt` files in:

```
data/reference_documents/
```

Click **"Reload Reference Docs"** in the sidebar to re-index. The system treats all files in this folder as the plagiarism reference database.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## ⚠️ Responsible AI Notice

> This system provides plagiarism/similarity indicators based on textual and semantic comparison. Similarity does not automatically prove academic misconduct. Final decisions should be made through human review and should consider proper context, citations, and relevant academic policies.

---

## 📊 Similarity Scale

| Score | Level |
|-------|-------|
| 0–20% | 🟢 Low Similarity |
| 21–50% | 🟡 Moderate Similarity |
| 51–75% | 🟠 High Similarity |
| 76–100% | 🔴 Very High Similarity |
