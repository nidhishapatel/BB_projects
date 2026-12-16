"""
Exploratory Data Analysis (EDA) page: visual insights into genres, ratings, release trends, and directors.
"""

import base64
from pathlib import Path
import pandas as pd
import streamlit as st
from utils.data_loader import load_custom_css, load_evaluation_data, load_movies_and_ratings

st.set_page_config(page_title="Exploratory Data Analysis", page_icon="📊", layout="wide")
load_custom_css()

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
movies_df, ratings_df = load_movies_and_ratings()
metrics, summary_df = load_evaluation_data()


def render_chart_card(img_path: Path):
    """Render a PNG chart inside a fixed-aspect-ratio card so side-by-side charts match size."""
    if not img_path.exists():
        return
    b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")
    st.markdown(
        f'<div class="chart-card"><img src="data:image/png;base64,{b64}" alt="{img_path.stem}"></div>',
        unsafe_allow_html=True,
    )


st.title("Exploratory Data Analysis (EDA)")
st.write("Visual breakdown of movie genres, audience ratings, release history, and top directors.")

tab1, tab2, tab3 = st.tabs(["Catalog & Genres", "Audience Ratings & Trends", "System Evaluation Insights"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        render_chart_card(REPORTS_DIR / "top_genres.png")
    with col2:
        render_chart_card(REPORTS_DIR / "movies_by_decade.png")

    st.markdown("---")
    st.subheader("Top Directors by Number of Movies (Minimum 5 Movies)")
    dir_stats = (
        movies_df[movies_df["director"] != "Unknown"]
        .groupby("director")
        .agg(
            movie_count=("display_title", "count"),
            avg_weighted_rating=("weighted_rating", "mean"),
        )
        .reset_index()
    )
    dir_stats = dir_stats[dir_stats["movie_count"] >= 5].sort_values(
        ["avg_weighted_rating", "movie_count"], ascending=False
    )
    dir_stats["avg_weighted_rating"] = dir_stats["avg_weighted_rating"].round(2)
    st.dataframe(dir_stats.head(15), use_container_width=True, hide_index=True)

with tab2:
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        render_chart_card(REPORTS_DIR / "rating_distribution.png")
    with col_b:
        st.subheader("Key Audience Rating Stats")
        user_counts = ratings_df.groupby("userId").size()
        s1, s2 = st.columns(2)
        s1.metric("Average Star Rating", f"{ratings_df['rating'].mean():.2f} / 5.0")
        s2.metric("Median Star Rating", f"{ratings_df['rating'].median():.1f} / 5.0")
        s3, s4 = st.columns(2)
        s3.metric("Median Ratings per User", f"{int(user_counts.median())} movies")
        s4.metric("Most Active User", f"{int(user_counts.max())} ratings")

    st.markdown("---")
    st.subheader("Average Weighted Rating by Genre")
    genre_rows = []
    for _, r in movies_df.iterrows():
        for g in str(r["genres"]).split(","):
            g = g.strip()
            if g and g != "Unknown":
                genre_rows.append({"Genre": g, "Weighted Rating": r["weighted_rating"], "Runtime": r["runtime"]})
    genre_summary = (
        pd.DataFrame(genre_rows)
        .groupby("Genre")
        .agg(Movies=("Weighted Rating", "count"), Avg_Rating=("Weighted Rating", "mean"), Avg_Runtime_Min=("Runtime", "mean"))
        .reset_index()
        .sort_values("Avg_Rating", ascending=False)
    )
    genre_summary["Avg_Rating"] = genre_summary["Avg_Rating"].round(2)
    genre_summary["Avg_Runtime_Min"] = genre_summary["Avg_Runtime_Min"].round(0).astype(int)
    st.dataframe(genre_summary, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Offline Evaluation Summary (80/20 Train-Test Split)")
    if metrics:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Rating RMSE (KNN)", f"{metrics['rmse_user_knn']:.4f}", delta=f"{metrics['rmse_user_knn'] - metrics['rmse_baseline']:.4f} vs Baseline", delta_color="inverse")
        e2.metric("Rating MAE (KNN)", f"{metrics['mae_user_knn']:.4f}", delta=f"{metrics['mae_user_knn'] - metrics['mae_baseline']:.4f} vs Baseline", delta_color="inverse")
        e3.metric("Hybrid Precision@10", f"{metrics['best_hybrid_precision_at_10']:.4f}")
        e4.metric("Hybrid Hit Rate@10", f"{metrics['best_hybrid_hit_rate_at_10'] * 100:.1f}%")

    if not summary_df.empty:
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        render_chart_card(REPORTS_DIR / "model_comparison.png")
    with c2:
        render_chart_card(REPORTS_DIR / "rmse_mae_comparison.png")
