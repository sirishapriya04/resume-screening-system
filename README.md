# 🎯 Resume Screening System

An end-to-end NLP-powered system that classifies resumes into job roles and calculates resume-to-JD match scores.

---

## 📁 Project Structure

```
Resume-Screening-System/
│
├── app.py                  # Streamlit web application
├── train_model.py          # Model training pipeline
├── model.pkl               # Trained classifier (auto-generated)
├── vectorizer.pkl          # TF-IDF vectorizer (auto-generated)
├── label_encoder.pkl       # Label encoder (auto-generated)
│
├── dataset/
│   └── resumes.csv         # Training dataset (Kaggle or synthetic)
│
├── utils/
│   ├── __init__.py
│   └── preprocess.py       # Text cleaning & PDF extraction
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download NLTK data

```bash
python -c "import nltk; nltk.download('stopwords')"
```

### 3. Train the model

```bash
python train_model.py
```

> If no dataset is found, the script generates a rich synthetic dataset automatically.
> 
> **To use real data:** Download the [Resume Dataset from Kaggle](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset) and place the CSV at `dataset/resumes.csv`.

### 4. Launch the app

```bash
streamlit run app.py
```

---

## 🧠 How It Works

```
PDF Upload
    │
    ▼
Text Extraction (PyPDF2)
    │
    ▼
Text Preprocessing (NLTK)
  • Lowercase
  • Remove URLs, emails, phone numbers
  • Remove special characters
  • Stopword removal
    │
    ▼
TF-IDF Vectorization
(5000 features, bigrams, sublinear_tf)
    │
    ▼
Logistic Regression Classifier
    │
    ▼
Predicted Role + Confidence Scores
    │
    ▼
(Optional) Cosine Similarity → JD Match Score
```

---

## 🏷️ Supported Job Roles

| Category | Category |
|---|---|
| Data Scientist | Python Developer |
| Software Engineer | DevOps Engineer |
| Web Developer | Blockchain |
| Java Developer | ETL Developer |
| HR | Operations Manager |
| Testing | Web Designing |

---

## ✅ Skills Demonstrated

- **NLP** — Text cleaning, tokenization, stopword removal
- **Feature Engineering** — TF-IDF with bigrams and sublinear TF scaling
- **Text Classification** — Multi-class Logistic Regression
- **Model Evaluation** — Accuracy, classification report, confusion matrix
- **Model Deployment** — Streamlit web app with real-time predictions
- **PDF Processing** — PyPDF2 text extraction
- **Similarity Scoring** — Cosine similarity for resume-JD matching

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | ≥ 85% (real data) / 100% (synthetic) |
| Algorithm | Logistic Regression |
| Features | TF-IDF (5000, bigrams) |

---

## 🎯 Bonus Feature: Resume Match Score

Paste a job description in the app to calculate a **cosine similarity score** between your resume and the JD:

- 🟢 **60%+** → Strong Match
- 🟡 **35–59%** → Partial Match  
- 🔴 **< 35%** → Weak Match

---

## 📦 Tech Stack

- Python 3.9+
- Streamlit
- Scikit-Learn
- NLTK
- PyPDF2
- Pandas / NumPy
- Joblib
