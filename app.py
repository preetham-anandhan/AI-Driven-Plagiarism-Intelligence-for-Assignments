"""
AI-Driven Plagiarism Intelligence for Assignments
Main Streamlit Application
"""
import os
import sys
import time

import streamlit as st

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from rag.document_loader import extract_text_from_bytes, load_reference_documents
from services.analysis_service import analyze_assignment, get_retriever, reset_retriever
from database.database import get_recent_results, init_db
from ai.watsonx_provider import is_configured as ibm_is_configured

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Plagiarism Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a9f 50%, #1a5276 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(30, 58, 95, 0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.5rem 0;
    }
    .main-header p {
        color: #b3d4f0;
        font-size: 1rem;
        margin: 0;
    }

    /* Score card */
    .score-card {
        background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    }
    .score-value {
        font-size: 3.5rem;
        font-weight: 700;
        line-height: 1;
    }
    .score-label {
        font-size: 0.85rem;
        opacity: 0.8;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 0.25rem;
    }

    /* Risk badges */
    .risk-low { background: #1a7a4a; color: white; padding: 0.4rem 1rem; border-radius: 20px; font-weight: 600; display: inline-block; }
    .risk-moderate { background: #b5871e; color: white; padding: 0.4rem 1rem; border-radius: 20px; font-weight: 600; display: inline-block; }
    .risk-high { background: #c0392b; color: white; padding: 0.4rem 1rem; border-radius: 20px; font-weight: 600; display: inline-block; }
    .risk-very-high { background: #6c1a1a; color: white; padding: 0.4rem 1rem; border-radius: 20px; font-weight: 600; display: inline-block; }

    /* Match card */
    .match-card {
        background: #0e1a2b;
        border: 1px solid #2d4a6e;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }

    /* Info box */
    .info-box {
        background: #0d2137;
        border-left: 4px solid #2d6a9f;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin: 1rem 0;
        color: #b3d4f0;
        font-size: 0.9rem;
    }

    /* Provider badge */
    .provider-badge {
        background: #1a3d5c;
        border: 1px solid #2d6a9f;
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        font-size: 0.78rem;
        color: #7ec8e3;
        display: inline-block;
    }

    /* Analysis box */
    .analysis-box {
        background: #0d1f33;
        border: 1px solid #1e4a7a;
        border-radius: 12px;
        padding: 1.5rem;
        color: #c8dff0;
        font-family: 'Inter', monospace;
        font-size: 0.88rem;
        line-height: 1.7;
        white-space: pre-wrap;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: #0a1628;
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: #b3d4f0;
    }

    /* Disclaimer */
    .disclaimer {
        background: #1a2a1a;
        border: 1px solid #2d5a2d;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.82rem;
        color: #7dc87d;
        margin-top: 1.5rem;
    }

    /* Step indicator */
    .step-indicator {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        color: #7ec8e3;
        font-size: 0.9rem;
        font-weight: 500;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 AI Plagiarism Intelligence")
    st.markdown("---")

    # AI Provider status
    if ibm_is_configured():
        provider_label = "IBM Granite"
        provider_color = "#2ecc71"
    else:
        provider_label = "Demo Mode"
        provider_color = "#f39c12"

    st.markdown(
        f"**AI Provider:** <span style='color:{provider_color};font-weight:600'>{provider_label}</span>",
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown("### 📋 How It Works")
    steps = [
        "📤 Upload assignment (PDF/DOCX/TXT)",
        "📑 Text extracted automatically",
        "🔍 RAG searches reference database",
        "📊 Exact similarity computed (TF-IDF)",
        "🧠 Semantic similarity computed",
        "🤖 AI agent generates explanation",
        "📈 Results displayed with evidence",
    ]
    for step in steps:
        st.markdown(f"<div class='step-indicator'>• {step}</div>", unsafe_allow_html=True)

    st.markdown("---")

    # Reference docs count
    ref_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "reference_documents")
    ref_docs = load_reference_documents(ref_dir)
    st.metric("Reference Documents", len(ref_docs))

    st.markdown("---")
    st.markdown("### 🗂️ Similarity Scale")
    st.markdown("""
    - 🟢 **0–20%** Low  
    - 🟡 **21–50%** Moderate  
    - 🟠 **51–75%** High  
    - 🔴 **76–100%** Very High  
    """)

    if st.button("🔄 Reload Reference Docs"):
        reset_retriever()
        st.success("Reference index rebuilt!")

    st.markdown("---")
    st.markdown("### 📜 Recent Analyses")
    try:
        recent = get_recent_results(5)
        if recent:
            for r in recent:
                st.markdown(
                    f"<small>📄 {r['filename']} — **{r['overall_similarity']:.1f}%** "
                    f"({r['analyzed_at'][:10]})</small>",
                    unsafe_allow_html=True
                )
        else:
            st.markdown("<small>No analyses yet.</small>", unsafe_allow_html=True)
    except Exception:
        st.markdown("<small>Database not initialized yet.</small>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🔍 AI-Driven Plagiarism Intelligence for Assignments</h1>
    <p>An AI-powered system that analyzes assignments against reference documents,
    identifies similar content, and provides explainable plagiarism intelligence.</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD SECTION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 📤 Upload Assignment")

col_upload, col_info = st.columns([2, 1])

with col_upload:
    uploaded_files = st.file_uploader(
        "Upload assignment file(s)",
        type=["pdf", "docx", "txt"],
        help="Supported formats: PDF, DOCX, TXT — you can select multiple files",
        key="assignment_upload",
        accept_multiple_files=True,
    )

with col_info:
    st.markdown("""
    <div class="info-box">
        <strong>📌 Supported Formats</strong><br>
        • PDF files (.pdf)<br>
        • Word documents (.docx)<br>
        • Plain text files (.txt)<br><br>
        <strong>📌 Reference Database</strong><br>
        Add more .txt/.pdf/.docx files to<br>
        <code>data/reference_documents/</code>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
if uploaded_files:
    # ── Extract text from all uploaded files ──────────────────────────────────
    file_texts = {}  # {filename: text}

    for uploaded_file in uploaded_files:
        with st.spinner(f"📑 Extracting text from **{uploaded_file.name}**..."):
            try:
                file_bytes = uploaded_file.read()
                text = extract_text_from_bytes(file_bytes, uploaded_file.name)
            except Exception as e:
                st.error(f"❌ Failed to extract **{uploaded_file.name}**: {e}")
                continue

        if not text.strip():
            st.warning(f"⚠️ **{uploaded_file.name}** appears to be empty or unreadable — skipping.")
            continue

        file_texts[uploaded_file.name] = text

    if not file_texts:
        st.error("❌ None of the uploaded files could be read.")
        st.stop()

    # ── File info summary ─────────────────────────────────────────────────────
    st.markdown(f"### 📄 {len(file_texts)} File(s) Ready for Analysis")
    info_cols = st.columns(min(len(file_texts), 4))
    for i, (fname, text) in enumerate(file_texts.items()):
        with info_cols[i % 4]:
            st.markdown(f"""
            <div style='background:#0d1f33;border-radius:10px;padding:1rem;
                        border:1px solid #1e4a7a;text-align:center;'>
                <div style='font-size:1.5rem;'>📄</div>
                <div style='color:#7ec8e3;font-size:0.82rem;font-weight:600;
                            word-break:break-all;margin:0.3rem 0;'>{fname}</div>
                <div style='color:#8aa8c0;font-size:0.78rem;'>{len(text.split()):,} words &nbsp;|&nbsp; {len(text):,} chars</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Run analysis button ───────────────────────────────────────────────────
    if st.button("🔍 Run Plagiarism Analysis", type="primary", use_container_width=True):
        if not ref_docs:
            st.error("❌ No reference documents found in `data/reference_documents/`. Please add reference files.")
            st.stop()

        # Build index once for all files
        with st.spinner("⚙️ Building/loading reference document index..."):
            try:
                retriever = get_retriever()
                n_chunks = retriever.vector_store.total_chunks()
                st.success(f"✅ Indexed {len(ref_docs)} reference documents ({n_chunks} chunks)")
            except Exception as e:
                st.error(f"❌ Failed to build index: {e}")
                st.stop()

        # ── Results in tabs (one per file) ────────────────────────────────────
        st.markdown("---")
        st.markdown("## 📊 Analysis Results")

        result_tabs = st.tabs([f"📄 {name}" for name in file_texts.keys()])

        for tab, (fname, assignment_text) in zip(result_tabs, file_texts.items()):
            with tab:
                with st.spinner(f"🤖 Analyzing **{fname}**..."):
                    try:
                        results = analyze_assignment(
                            assignment_text=assignment_text,
                            filename=fname,
                        )
                    except Exception as e:
                        st.error(f"❌ Analysis error for **{fname}**: {e}")
                        continue

                # ── Overall score + risk ──────────────────────────────────────
                overall = results["overall_score"]
                risk = results["risk_level"]

                risk_class_map = {
                    "Low Similarity": "risk-low",
                    "Moderate Similarity": "risk-moderate",
                    "High Similarity": "risk-high",
                    "Very High Similarity": "risk-very-high",
                }
                risk_class = risk_class_map.get(risk, "risk-moderate")

                mc1, mc2, mc3, mc4, mc5 = st.columns(5)

                mc1.markdown(f"""
                <div class="score-card">
                    <div class="score-value">{overall:.1f}%</div>
                    <div class="score-label">Overall Similarity</div>
                </div>
                """, unsafe_allow_html=True)

                mc2.metric("🎯 Risk Level", risk)
                mc3.metric("📄 Ref Docs Found", results["reference_docs_found"])
                mc4.metric("🔍 Exact Matches", len(results["exact_matches"]))
                mc5.metric("🧠 Semantic Matches", len(results["semantic_matches"]))

                st.markdown("#### Similarity Level")
                st.progress(int(overall) / 100)

                st.markdown(
                    f"<span class='{risk_class}'>{risk}</span>&nbsp;&nbsp;"
                    f"<span class='provider-badge'>🤖 AI Provider: {results['ai_provider']}</span>",
                    unsafe_allow_html=True
                )

                st.markdown("---")
                st.markdown("### 📈 Score Breakdown")
                bc1, bc2 = st.columns(2)
                bc1.metric("📊 Exact Similarity (TF-IDF)", f"{results['exact_score']}%")
                bc2.metric("🧠 Semantic Similarity", f"{results['semantic_score']}%")

                # ── Matching Evidence ─────────────────────────────────────────
                st.markdown("---")
                st.markdown("## 🔎 Matching Evidence")

                all_matches = []
                seen_passages = set()

                for m in results["exact_matches"]:
                    key = m["assignment_passage"][:60]
                    if key not in seen_passages:
                        seen_passages.add(key)
                        all_matches.append(m)

                for m in results["semantic_matches"]:
                    key = m["assignment_passage"][:60]
                    if key not in seen_passages:
                        seen_passages.add(key)
                        all_matches.append(m)

                all_matches.sort(key=lambda x: x["similarity"], reverse=True)

                if all_matches:
                    st.markdown(f"**{len(all_matches)} matching passage(s) found:**")
                    for i, match in enumerate(all_matches, 1):
                        sim = match["similarity"]
                        sim_icon = "🔴" if sim >= 80 else "🟠" if sim >= 60 else "🟡"
                        match_type = match.get("match_type", "Match")

                        with st.expander(
                            f"{sim_icon} Match #{i} — {match['doc_name']} — {sim}% — {match_type}",
                            expanded=(i <= 3)
                        ):
                            col_a, col_b = st.columns(2)

                            with col_a:
                                st.markdown("**📝 Assignment Passage**")
                                st.markdown(f"""
                                <div style='background:#0d2137;border-left:4px solid #3498db;
                                            padding:1rem;border-radius:8px;font-size:0.88rem;
                                            color:#c8dff0;line-height:1.6;'>
                                {match['assignment_passage']}
                                </div>
                                """, unsafe_allow_html=True)

                            with col_b:
                                st.markdown(f"**📚 Reference: {match['doc_name']}**")
                                st.markdown(f"""
                                <div style='background:#1a0d2e;border-left:4px solid #e74c3c;
                                            padding:1rem;border-radius:8px;font-size:0.88rem;
                                            color:#f0c8c8;line-height:1.6;'>
                                {match['reference_passage']}
                                </div>
                                """, unsafe_allow_html=True)

                            st.markdown(f"**Similarity: {sim}%** | **Type: {match_type}**")
                            st.progress(int(sim) / 100)
                else:
                    st.success("✅ No significant matching passages found.")

                # ── AI Analysis ───────────────────────────────────────────────
                st.markdown("---")
                st.markdown("## 🤖 AI Plagiarism Analysis")

                st.markdown(f"""
                <div class='provider-badge'>🤖 {results['ai_provider']}</div>
                <br><br>
                <div class='analysis-box'>{results['analysis_text']}</div>
                """, unsafe_allow_html=True)

                # ── RAG Debug ─────────────────────────────────────────────────
                st.markdown("---")
                with st.expander("📚 RAG Retrieved Reference Passages (Debug View)", expanded=False):
                    chunks = results["retrieved_chunks"]
                    if chunks:
                        st.markdown(f"Retrieved **{len(chunks)}** most relevant reference chunks:")
                        for chunk in chunks[:8]:
                            st.markdown(f"""
                            <div style='background:#0d1f33;border:1px solid #1e4a7a;
                                        border-radius:8px;padding:0.75rem;margin:0.4rem 0;
                                        font-size:0.82rem;color:#a8c8e0;'>
                            <strong>{chunk['doc_name']}</strong> — Score: {chunk['score']:.3f}<br><br>
                            {chunk['chunk'][:300]}...
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.info("No chunks retrieved.")

                # ── Disclaimer ────────────────────────────────────────────────
                st.markdown("""
                <div class="disclaimer">
                ⚠️ <strong>Important Notice:</strong> This system provides plagiarism/similarity indicators
                based on textual and semantic comparison. Similarity does not automatically prove academic
                misconduct. Final decisions should be made through human review and should consider proper
                context, citations, and relevant academic policies.
                </div>
                """, unsafe_allow_html=True)

else:
    # Landing page when no file is uploaded
    st.markdown("---")
    st.markdown("### 🚀 Get Started")

    lc1, lc2, lc3 = st.columns(3)

    with lc1:
        st.markdown("""
        <div style='background:#0d1f33;border-radius:12px;padding:1.5rem;text-align:center;
                    border:1px solid #1e4a7a;'>
        <div style='font-size:2.5rem;'>📤</div>
        <h4 style='color:#7ec8e3;margin:0.5rem 0;'>Step 1: Upload</h4>
        <p style='color:#8aa8c0;font-size:0.9rem;'>Upload any PDF, DOCX, or TXT assignment file.</p>
        </div>
        """, unsafe_allow_html=True)

    with lc2:
        st.markdown("""
        <div style='background:#0d1f33;border-radius:12px;padding:1.5rem;text-align:center;
                    border:1px solid #1e4a7a;'>
        <div style='font-size:2.5rem;'>🔍</div>
        <h4 style='color:#7ec8e3;margin:0.5rem 0;'>Step 2: Analyze</h4>
        <p style='color:#8aa8c0;font-size:0.9rem;'>System compares against reference database using RAG + AI.</p>
        </div>
        """, unsafe_allow_html=True)

    with lc3:
        st.markdown("""
        <div style='background:#0d1f33;border-radius:12px;padding:1.5rem;text-align:center;
                    border:1px solid #1e4a7a;'>
        <div style='font-size:2.5rem;'>📊</div>
        <h4 style='color:#7ec8e3;margin:0.5rem 0;'>Step 3: Review</h4>
        <p style='color:#8aa8c0;font-size:0.9rem;'>See similarity score, matching evidence, and AI explanation.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="disclaimer">
    ⚠️ <strong>Responsible AI Notice:</strong> This system provides plagiarism/similarity indicators
    based on textual and semantic comparison. Similarity does not automatically prove academic
    misconduct. Final decisions should be made through human review.
    </div>
    """, unsafe_allow_html=True)

# Init DB on startup
try:
    init_db()
except Exception:
    pass
