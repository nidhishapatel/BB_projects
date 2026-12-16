"""
Recommendations page: professional movie discovery by title similarity, user profile, or genre/keyword criteria.
"""

import streamlit as st
from utils.data_loader import load_custom_css, load_movies_and_ratings, load_recommendation_models
from utils.recommender import (
    get_content_recs_by_query,
    get_hybrid_recs_by_movie,
    get_hybrid_recs_for_user,
    render_movie_card,
)

st.set_page_config(page_title="Recommendations", page_icon="🎥", layout="wide")
load_custom_css()

movies_df, ratings_df = load_movies_and_ratings()
models = load_recommendation_models()

st.title("Movie Recommendations")
st.caption("Personalized film discovery powered automatically by metadata similarity and audience preference modeling.")


def apply_filters(df, period_choice, min_rating):
    """Apply optional release period and minimum weighted-rating filters."""
    if df.empty:
        return df
    filtered = df.copy()
    if period_choice == "2010 and Newer":
        filtered = filtered[filtered["release_year"] >= 2010]
    elif period_choice == "2000 and Newer":
        filtered = filtered[filtered["release_year"] >= 2000]
    elif period_choice == "Classic (Pre-2000)":
        filtered = filtered[(filtered["release_year"] > 0) & (filtered["release_year"] < 2000)]

    if min_rating > 0:
        filtered = filtered[filtered["weighted_rating"] >= min_rating]
    return filtered


opt1, opt2, opt3 = st.columns(3)
with opt1:
    num_recs = st.selectbox("Results Count", [5, 10, 15, 20], index=1)
with opt2:
    period_choice = st.selectbox(
        "Release Period",
        ["All Years", "2010 and Newer", "2000 and Newer", "Classic (Pre-2000)"],
    )
with opt3:
    min_rating = st.selectbox(
        "Minimum Rating",
        [0.0, 5.5, 6.0, 6.5, 7.0],
        format_func=lambda x: "Any Rating" if x == 0.0 else f"{x:.1f}+ / 10",
    )

needs_wider_pool = (period_choice != "All Years") or (min_rating > 0)

tab_title, tab_user, tab_query = st.tabs(
    ["Title-Based Discovery", "User Profile Recommendations", "Genre & Keyword Search"]
)

with tab_title:
    titles = sorted(movies_df["display_title"].tolist())
    default_idx = titles.index("Inception") if "Inception" in titles else 0
    selected_movie = st.selectbox("Reference Movie Title", titles, index=default_idx)

    if st.button("Generate Recommendations", type="primary"):
        fetch_n = 60 if needs_wider_pool else num_recs
        recs, _ = get_hybrid_recs_by_movie(selected_movie, movies_df, models, top_n=fetch_n)
        recs = apply_filters(recs, period_choice, min_rating).head(num_recs)

        if recs.empty:
            st.warning("No recommendations matched the selected filters. Try relaxing the release period or rating threshold.")
        else:
            st.success(f"Top {len(recs)} recommendations similar to {selected_movie}")
            for rank, (_, row) in enumerate(recs.iterrows(), start=1):
                render_movie_card(row, rank=rank)

with tab_user:
    user_ids = sorted(models["cf_mappings"]["user_to_row"].keys())
    selected_user = st.selectbox("User ID", user_ids, index=0)

    user_history = (
        ratings_df[ratings_df["userId"] == selected_user]
        .merge(movies_df[["movieId", "display_title", "genres"]], on="movieId")
        .sort_values("rating", ascending=False)
    )
    with st.expander(f"Viewing History: User #{selected_user} ({len(user_history)} rated titles)"):
        st.dataframe(
            user_history[["display_title", "genres", "rating"]].head(10),
            use_container_width=True,
            hide_index=True,
        )

    if st.button("Generate User Recommendations", type="primary"):
        fetch_n = 60 if needs_wider_pool else num_recs
        recs = get_hybrid_recs_for_user(selected_user, movies_df, ratings_df, models, top_n=fetch_n)
        recs = apply_filters(recs, period_choice, min_rating).head(num_recs)

        if recs.empty:
            st.warning("No recommendations matched the selected filters. Try relaxing the release period or rating threshold.")
        else:
            st.success(f"Top {len(recs)} personalized recommendations for User #{selected_user}")
            for rank, (_, row) in enumerate(recs.iterrows(), start=1):
                render_movie_card(row, rank=rank)

with tab_query:
    all_genres = sorted(
        {
            g.strip()
            for g_str in movies_df["genres"]
            for g in g_str.split(",")
            if g.strip() and g.strip() != "Unknown"
        }
    )
    chosen_genres = st.multiselect("Target Genres", all_genres, default=["Adventure", "Science Fiction"])
    keyword_text = st.text_input(
        "Keywords or Plot Themes",
        placeholder="e.g., space exploration, heist, mystery, time travel",
    )

    query_tokens = [g.lower().replace(" ", "") for g in chosen_genres]
    if keyword_text.strip():
        query_tokens.append(keyword_text.strip())
    combined_query = " ".join(query_tokens)

    if st.button("Find Matching Titles", type="primary"):
        fetch_n = 60 if needs_wider_pool else num_recs
        recs = get_content_recs_by_query(combined_query, movies_df, models, top_n=fetch_n)
        recs = apply_filters(recs, period_choice, min_rating).head(num_recs)

        if recs.empty:
            st.warning("No matching titles found. Select at least one genre, enter keywords, or relax filters.")
        else:
            st.success(f"Top {len(recs)} matching titles")
            for rank, (_, row) in enumerate(recs.iterrows(), start=1):
                render_movie_card(row, rank=rank)
