"""
Main entry point for the Movie and Entertainment Recommendation System.
Run with: streamlit run app.py
"""

import streamlit as st
from utils.data_loader import load_custom_css, load_movies_and_ratings
from utils.recommender import render_movie_card

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
)

load_custom_css()
movies_df, _ = load_movies_and_ratings()

all_genres = sorted(
    {
        g.strip()
        for g_str in movies_df["genres"]
        for g in g_str.split(",")
        if g.strip() and g.strip() != "Unknown"
    }
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-kicker">Your Personal Cinema Guide</div>
        <h1>CineMatch Movie Discovery</h1>
        <p>
            Not sure what to watch tonight? Explore {len(movies_df):,} films across {len(all_genres)} genres,
            discover hidden gems, and get instant movie recommendations tailored to your mood and favorite titles.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("What You Can Do Here")

st.markdown(
    """
    <div class="feature-grid">
        <div class="movie-card feature-card">
            <div class="movie-title">Discover Similar Movies</div>
            <div class="movie-overview">
                Pick any movie you already love and get a curated list of films with a matching vibe,
                storyline, cast, and audience appeal.
            </div>
        </div>
        <div class="movie-card feature-card">
            <div class="movie-title">Search by Mood &amp; Genres</div>
            <div class="movie-overview">
                Combine your favorite genres with keywords like <i>time travel</i>, <i>heist</i>, or
                <i>space adventure</i>, and filter by era or rating.
            </div>
        </div>
        <div class="movie-card feature-card">
            <div class="movie-title">Explore Cinema Trends</div>
            <div class="movie-overview">
                Browse viewer favorites, top directors, popular genres, and release history across
                decades to find acclaimed classics and modern hits.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")
st.subheader("How to Use the App")
st.markdown(
    """
    <div class="steps-grid">
        <div class="step-card">
            <div>
                <div class="step-badge">Step 01</div>
                <div class="step-title">Open Recommendations</div>
                <p class="step-desc">Select Recommendations from the left sidebar to start discovering new movies.</p>
            </div>
        </div>
        <div class="step-card">
            <div>
                <div class="step-badge">Step 02</div>
                <div class="step-title">Pick How to Search</div>
                <p class="step-desc">Choose a movie you enjoyed, a viewer profile, or your favorite genres and keywords.</p>
            </div>
        </div>
        <div class="step-card">
            <div>
                <div class="step-badge">Step 03</div>
                <div class="step-title">Filter Your Results</div>
                <p class="step-desc">Set the number of results, release era, and minimum rating to fit your mood.</p>
            </div>
        </div>
        <div class="step-card">
            <div>
                <div class="step-badge">Step 04</div>
                <div class="step-title">Explore the Catalog</div>
                <p class="step-desc">Use Data Overview to search cast or directors, and EDA to view genre and rating trends.</p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")
st.subheader("Top-Rated Catalog Highlights")

chosen_genre = st.selectbox("Filter by Genre", ["All Genres"] + all_genres)

if chosen_genre == "All Genres":
    spotlight = movies_df.sort_values("weighted_rating", ascending=False).head(5)
else:
    spotlight = (
        movies_df[movies_df["genres"].str.contains(chosen_genre, na=False)]
        .sort_values("weighted_rating", ascending=False)
        .head(5)
    )

for rank, (_, row) in enumerate(spotlight.iterrows(), start=1):
    render_movie_card(row, rank=rank)
