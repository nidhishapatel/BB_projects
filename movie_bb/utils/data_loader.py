"""
Loads cleaned datasets, trained models, and evaluation reports from models/ and reports/.
Uses Streamlit caching so files load once across page switches.
"""

import json
from pathlib import Path
import joblib
import pandas as pd
from scipy.sparse import load_npz
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
STYLE_PATH = BASE_DIR / "style" / "main.css"


def load_custom_css():
    """Inject the custom cinema theme stylesheet."""
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data
def load_movies_and_ratings():
    """Load cleaned movie metadata with features and cleaned MovieLens ratings."""
    movies_df = pd.read_csv(MODELS_DIR / "movies_features.csv")
    ratings_df = pd.read_csv(MODELS_DIR / "cleaned_ratings.csv")
    return movies_df, ratings_df


@st.cache_resource
def load_recommendation_models():
    """Load TF-IDF, Content Similarity, KNN Collaborative models, and Hybrid config."""
    tfidf_vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    tfidf_matrix = load_npz(MODELS_DIR / "tfidf_matrix.npz")
    content_payload = joblib.load(MODELS_DIR / "content_top_similar.pkl")

    knn_item_model = joblib.load(MODELS_DIR / "knn_item_model.pkl")
    knn_user_model = joblib.load(MODELS_DIR / "knn_user_model.pkl")
    user_item_matrix = load_npz(MODELS_DIR / "user_item_matrix.npz")
    cf_mappings = joblib.load(MODELS_DIR / "cf_mappings.pkl")
    hybrid_config = joblib.load(MODELS_DIR / "hybrid_config.pkl")

    return {
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "content_top_similar": content_payload["top_similar"],
        "title_to_index": content_payload["title_to_index"],
        "knn_item_model": knn_item_model,
        "knn_user_model": knn_user_model,
        "user_item_matrix": user_item_matrix,
        "item_user_matrix": user_item_matrix.T.tocsr(),
        "cf_mappings": cf_mappings,
        "hybrid_config": hybrid_config,
    }


@st.cache_data
def load_evaluation_data():
    """Load saved evaluation metrics JSON and summary CSV from notebooks."""
    metrics_path = MODELS_DIR / "evaluation_metrics.json"
    summary_path = REPORTS_DIR / "evaluation_summary.csv"

    metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    return metrics, summary_df
