"""
app.py — Resume Screening System
Streamlit web application for resume classification and job-description matching.
"""

import os
import sys
import io
import joblib
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.preprocess import clean_text, extract_text_from_pdf

# ─────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Resume Screening System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --primary: #6C63FF;
    --secondary: #FF6584;
    --accent: #43E97B;
    --bg: #0F0F1A;
    --card: #1A1A2E;
    --border: #2D2D4E;
    --text: #E0E0FF;
    --muted: #8888AA;
}

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.main-header {
    background: linear-gradient(135deg, #6C63FF 0%, #FF6584 50%, #43E97B 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: -1px;
    margin-bottom: 0;
}

.subtitle {
    color: var(--muted);
    font-size: 1.05rem;
    font-weight: 400;
    margin-top: 4px;
}

.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0;
}

.prediction-card {
    background: linear-gradient(135deg, #1A1A2E, #16213E);
    border: 2px solid var(--primary);
    border-radius: 20px;
    padding: 28px;
    text-align: center;
    box-shadow: 0 0 40px rgba(108, 99, 255, 0.2);
}

.role-badge {
    background: linear-gradient(135deg, var(--primary), var(--secondary));
    color: white;
    font-size: 1.5rem;
    font-weight: 700;
    padding: 12px 28px;
    border-radius: 50px;
    display: inline-block;
    margin: 12px 0;
    letter-spacing: 0.5px;
}

.score-ring {
    font-family: 'JetBrains Mono', monospace;
    font-size: 3rem;
    font-weight: 700;
}

.match-bar-container {
    background: var(--border);
    border-radius: 8px;
    height: 10px;
    overflow: hidden;
    margin: 6px 0;
}

.match-bar-fill {
    height: 100%;
    border-radius: 8px;
    transition: width 0.6s ease;
}

.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--primary);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
}

.extracted-text {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--muted);
    background: #0A0A14;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    max-height: 240px;
    overflow-y: auto;
    white-space: pre-wrap;
    line-height: 1.6;
}

.stat-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}

.stat-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--accent);
}

.stat-label {
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
}

.stButton > button {
    background: linear-gradient(135deg, var(--primary), var(--secondary));
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 28px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    width: 100%;
    cursor: pointer;
    transition: transform 0.2s, box-shadow 0.2s;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(108, 99, 255, 0.4);
}

.stFileUploader {
    border: 2px dashed var(--border);
    border-radius: 12px;
    padding: 16px;
}

.stTextArea textarea {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'Space Grotesk', sans-serif !important;
    border-radius: 10px !important;
}

.sidebar-info {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    font-size: 0.85rem;
    color: var(--muted);
}

.tip-item {
    margin: 6px 0;
    padding: 6px 10px;
    border-left: 3px solid var(--primary);
    background: rgba(108,99,255,0.08);
    border-radius: 0 6px 6px 0;
    font-size: 0.82rem;
}

div[data-testid="stMetricValue"] {
    color: var(--accent) !important;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--primary), var(--accent)) !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load artifacts (cached)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model…")
def load_artifacts():
    base = os.path.dirname(os.path.abspath(__file__))
    model = joblib.load(os.path.join(base, "model.pkl"))
    vectorizer = joblib.load(os.path.join(base, "vectorizer.pkl"))
    encoder = joblib.load(os.path.join(base, "label_encoder.pkl"))
    return model, vectorizer, encoder


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Resume Screener")
    st.markdown("---")
    st.markdown("""
    <div class="sidebar-info">
    <b>Supported Roles</b>
    </div>
    """, unsafe_allow_html=True)

    roles = [
        "🔬 Data Scientist", "💻 Software Engineer", "🌐 Web Developer",
        "☕ Java Developer", "🐍 Python Developer", "⚙️ DevOps Engineer",
        "👥 HR", "🧪 Testing", "🎨 Web Designing",
        "⛓️ Blockchain", "🔄 ETL Developer", "📊 Operations Manager",
    ]
    for r in roles:
        st.markdown(f"<div class='tip-item'>{r}</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-info">
    <b>Tips for best results:</b><br><br>
    • Use a text-based PDF (not scanned image)<br>
    • Include skills, experience, and education sections<br>
    • Paste real job descriptions for match scoring
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-info" style="font-size:0.75rem">
    <b>Stack:</b> Python • Scikit-Learn • NLTK • TF-IDF • Logistic Regression • Streamlit
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown('<h1 class="main-header">Resume Screening System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-powered job role prediction • Instant resume-to-JD matching</p>', unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────
try:
    model, vectorizer, encoder = load_artifacts()
    model_loaded = True
except FileNotFoundError:
    st.error("⚠️ Model files not found. Please run `python train_model.py` first.")
    model_loaded = False
    st.stop()

# ─────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="section-title">📄 Upload Resume</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drop your resume PDF here",
        type=["pdf"],
        help="Upload a PDF resume to predict the most suitable job role",
    )

    st.markdown('<div class="section-title" style="margin-top:24px">📋 Job Description (Optional)</div>', unsafe_allow_html=True)
    job_description = st.text_area(
        "Paste a job description to calculate match score",
        height=160,
        placeholder="Paste the full job description here to get a Resume Match Score…",
    )

    predict_btn = st.button("🚀 Analyze Resume", use_container_width=True)


with col_right:
    if not uploaded_file and not predict_btn:
        st.markdown("""
        <div class="prediction-card">
            <div style="font-size:4rem">🎯</div>
            <div style="font-size:1.2rem; font-weight:600; color: #8888AA; margin-top:12px">
                Upload a resume to get started
            </div>
            <div style="color:#555577; font-size:0.9rem; margin-top:8px">
                The AI will predict the best-fit job role and confidence scores
            </div>
        </div>
        """, unsafe_allow_html=True)

    if uploaded_file and predict_btn:
        with st.spinner("Extracting and analyzing text…"):
            # Extract text
            raw_text = extract_text_from_pdf(uploaded_file)

            if not raw_text or len(raw_text.strip()) < 50:
                st.error("Could not extract enough text from the PDF. Please check the file.")
                st.stop()

            # Predict
            cleaned = clean_text(raw_text)
            vec = vectorizer.transform([cleaned])
            probs = model.predict_proba(vec)[0]
            pred_idx = np.argmax(probs)
            predicted_role = encoder.classes_[pred_idx]
            confidence = probs[pred_idx] * 100

            # Top-3 roles
            top3_idx = np.argsort(probs)[::-1][:3]
            top3 = [(encoder.classes_[i], probs[i] * 100) for i in top3_idx]

        # ── Prediction card ──
        st.markdown(f"""
        <div class="prediction-card">
            <div style="color: #8888AA; font-size: 0.85rem; text-transform:uppercase; letter-spacing:2px">Predicted Role</div>
            <div class="role-badge">{predicted_role}</div>
            <div class="score-ring" style="color: {'#43E97B' if confidence >= 70 else '#FFB347' if confidence >= 50 else '#FF6584'}">
                {confidence:.1f}%
            </div>
            <div style="color: #8888AA; font-size: 0.8rem">Confidence Score</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Top 3 breakdown ──
        st.markdown('<div class="section-title" style="margin-top:20px">Top Role Predictions</div>', unsafe_allow_html=True)
        colors = ["#6C63FF", "#FF6584", "#43E97B"]
        for i, (role, score) in enumerate(top3):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"<span style='font-weight:600'>{role}</span>", unsafe_allow_html=True)
                st.markdown(f"""
                <div class="match-bar-container">
                  <div class="match-bar-fill" style="width:{score:.1f}%; background:{colors[i]}"></div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"<span style='color:{colors[i]}; font-weight:700'>{score:.1f}%</span>", unsafe_allow_html=True)

        # ── Match score ──
        if job_description.strip():
            st.markdown('<div class="section-title" style="margin-top:20px">📊 JD Match Score</div>', unsafe_allow_html=True)
            cleaned_jd = clean_text(job_description)
            resume_vec = vectorizer.transform([cleaned])
            jd_vec = vectorizer.transform([cleaned_jd])
            match_score = cosine_similarity(resume_vec, jd_vec)[0][0] * 100

            color = "#43E97B" if match_score >= 60 else "#FFB347" if match_score >= 35 else "#FF6584"
            label = "Strong Match" if match_score >= 60 else "Partial Match" if match_score >= 35 else "Weak Match"

            st.markdown(f"""
            <div class="card" style="text-align:center; border-color:{color}">
                <div style="font-size:3rem; font-weight:700; color:{color}; font-family:'JetBrains Mono',monospace">
                    {match_score:.1f}%
                </div>
                <div style="color:{color}; font-weight:600; font-size:1rem">{label}</div>
                <div class="match-bar-container" style="margin-top:12px">
                  <div class="match-bar-fill" style="width:{match_score:.1f}%; background:{color}"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Stats ──
        word_count = len(raw_text.split())
        clean_count = len(cleaned.split())

        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(f"""<div class="stat-box">
                <div class="stat-value">{word_count:,}</div>
                <div class="stat-label">Raw Words</div></div>""", unsafe_allow_html=True)
        with s2:
            st.markdown(f"""<div class="stat-box">
                <div class="stat-value">{clean_count:,}</div>
                <div class="stat-label">Clean Tokens</div></div>""", unsafe_allow_html=True)
        with s3:
            st.markdown(f"""<div class="stat-box">
                <div class="stat-value">{len(encoder.classes_)}</div>
                <div class="stat-label">Role Classes</div></div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Extracted text expander (below main layout)
# ─────────────────────────────────────────────
if uploaded_file and predict_btn and 'raw_text' in dir():
    with st.expander("🔍 View Extracted Resume Text"):
        st.markdown('<div class="section-title">Raw Extracted Text</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="extracted-text">{raw_text[:3000]}{"…" if len(raw_text) > 3000 else ""}</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="margin-top:16px">Cleaned & Preprocessed Text</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="extracted-text">{cleaned[:2000]}{"…" if len(cleaned) > 2000 else ""}</div>',
                    unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#555577; font-size:0.8rem; padding:12px 0">
    Resume Screening System • TF-IDF + Logistic Regression • Built with Streamlit
</div>
""", unsafe_allow_html=True)
