"""
Data Overview page: inspect cleaned datasets, data quality summary, and searchable movie catalog.
"""

import streamlit as st
from utils.data_loader import load_custom_css, load_movies_and_ratings
from utils.recommender import render_movie_card

st.set_page_config(page_title="Data Overview", page_icon="🗂️", layout="wide")
load_custom_css()

movies_df, ratings_df = load_movies_and_ratings()

st.title("Data Overview")
st.write("Explore the cleaned TMDB 5000 and MovieLens datasets powering this recommendation system.")

# High-level dataset summary
m1, m2, m3, m4 = st.columns(4)
m1.metric("Cleaned Movies", f"{len(movies_df):,}")
m2.metric("Missing (NaN) Cells", f"{int(movies_df.isnull().sum().sum())}")
m3.metric("Median Runtime", f"{int(movies_df['runtime'].median())} min")
m4.metric("Ratings Records", f"{len(ratings_df):,}")

st.markdown("---")
st.subheader("Search and Filter Movie Catalog")

f1, f2, f3 = st.columns([2, 1, 1])
with f1:
    search_text = st.text_input("Search by title, director, or actor", placeholder="e.g., Nolan, Toy Story, DiCaprio")
with f2:
    all_genres = sorted(
        {
            g.strip()
            for g_str in movies_df["genres"]
            for g in g_str.split(",")
            if g.strip() and g.strip() != "Unknown"
        }
    )
    selected_genre = st.selectbox("Genre", ["All"] + all_genres)
with f3:
    rating_filter = st.selectbox("Viewer Ratings", ["All Movies", "Has MovieLens Ratings", "TMDB Metadata Only"])

filtered = movies_df.copy()
if search_text.strip():
    q = search_text.strip().lower()
    mask = (
        filtered["display_title"].str.lower().str.contains(q, na=False)
        | filtered["director"].str.lower().str.contains(q, na=False)
        | filtered["cast"].str.lower().str.contains(q, na=False)
    )
    filtered = filtered[mask]

if selected_genre != "All":
    filtered = filtered[filtered["genres"].str.contains(selected_genre, na=False)]

if rating_filter == "Has MovieLens Ratings":
    filtered = filtered[filtered["has_ratings"]]
elif rating_filter == "TMDB Metadata Only":
    filtered = filtered[~filtered["has_ratings"]]

st.write(f"Showing **{len(filtered):,}** matching movies")

display_cols = [
    "display_title",
    "genres",
    "director",
    "release_year",
    "runtime",
    "weighted_rating",
    "ml_avg_rating",
    "ml_rating_count",
]
st.dataframe(
    filtered[display_cols].sort_values("weighted_rating", ascending=False),
    use_container_width=True,
    hide_index=True,
)

st.markdown("---")
st.subheader("Inspect a Single Movie")
if len(filtered) > 0:
    pick_title = st.selectbox("Choose a movie from the filtered list", filtered["display_title"].sort_values().tolist())
    row = filtered[filtered["display_title"] == pick_title].iloc[0]
    col_a, col_b = st.columns([2, 1])
    with col_a:
        render_movie_card(row)
    with col_b:
        st.markdown("**Additional Metadata**")
        st.write(f"- **Tagline:** {row['tagline']}")
        st.write(f"- **Keywords:** {row['keywords']}")
        st.write(f"- **User Tags:** {row['user_tags']}")
        st.write(f"- **Language:** {str(row['original_language']).upper()}")
else:
    st.info("No movies match your current filters.")
