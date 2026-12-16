"""
Recommendation helper functions used across the Streamlit pages.
Runs the tuned Hybrid engine (alpha = 0.3) automatically behind the scenes
so users get personalized movie picks without touching ML weights or settings.
"""

import html
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Best hybrid balance found in Notebook 7 evaluation (Precision@10 = 0.2214, Hit Rate@10 = 78.24%)
AUTO_HYBRID_ALPHA = 0.3


def get_content_recs_by_movie(movie_title, movies_df, models, top_n=10):
    """Return top_n similar movies using precomputed TF-IDF cosine similarity."""
    key = movie_title.strip().lower()
    title_to_index = models["title_to_index"]
    if key not in title_to_index:
        return pd.DataFrame()

    idx = title_to_index[key]
    similar_pairs = models["content_top_similar"].get(idx, [])[:top_n]
    rows = []
    for sim_idx, score in similar_pairs:
        row = movies_df.iloc[sim_idx]
        rows.append({
            "tmdb_id": int(row["tmdb_id"]),
            "display_title": row["display_title"],
            "genres": row["genres"],
            "director": row["director"],
            "cast": row["cast"],
            "overview": row["overview"],
            "release_year": int(row["release_year"]),
            "runtime": int(row["runtime"]),
            "weighted_rating": float(row["weighted_rating"]),
            "score": round(float(score), 4),
            "match_pct": min(99, max(50, int(round(55 + float(score) * 44)))),
        })
    return pd.DataFrame(rows)


def get_content_recs_by_query(query_text, movies_df, models, top_n=10):
    """Recommend movies matching a mood, genre, or plot query combined with quality ranking."""
    clean_q = query_text.strip().lower()
    if not clean_q:
        return pd.DataFrame()

    query_vec = models["tfidf_vectorizer"].transform([clean_q])
    sim_scores = cosine_similarity(query_vec, models["tfidf_matrix"]).flatten()

    # Keep only movies with positive relevance, then blend gently with normalized quality
    wr = movies_df["weighted_rating"].values.astype(np.float32)
    norm_quality = (wr - wr.min()) / (wr.max() - wr.min() + 1e-9)

    has_match = sim_scores > 0
    if not np.any(has_match):
        return pd.DataFrame()

    combined = np.where(has_match, (0.8 * sim_scores) + (0.2 * norm_quality), -1.0)
    top_indices = np.argsort(combined)[::-1][:top_n]

    max_sim = float(sim_scores[top_indices[0]]) if len(top_indices) > 0 and sim_scores[top_indices[0]] > 0 else 1.0
    rows = []
    for idx in top_indices:
        if sim_scores[idx] <= 0:
            continue
        row = movies_df.iloc[idx]
        rel_norm = float(sim_scores[idx]) / (max_sim + 1e-9)
        rows.append({
            "tmdb_id": int(row["tmdb_id"]),
            "display_title": row["display_title"],
            "genres": row["genres"],
            "director": row["director"],
            "cast": row["cast"],
            "overview": row["overview"],
            "release_year": int(row["release_year"]),
            "runtime": int(row["runtime"]),
            "weighted_rating": float(row["weighted_rating"]),
            "score": round(float(combined[idx]), 4),
            "match_pct": min(99, max(60, int(round(60 + rel_norm * 38)))),
        })
    return pd.DataFrame(rows)


def get_cf_recs_by_movie(movie_title, movies_df, models, top_n=10):
    """Item-Based KNN collaborative recommendations for a selected movie."""
    matches = movies_df[movies_df["display_title"].str.lower() == movie_title.strip().lower()]
    if len(matches) == 0:
        return pd.DataFrame(), "Movie not found."

    movie_id = int(matches.iloc[0]["movieId"])
    cf_map = models["cf_mappings"]
    if movie_id not in cf_map["movie_to_col"]:
        return pd.DataFrame(), "No user ratings available for this movie."

    col_idx = cf_map["movie_to_col"][movie_id]
    item_mat = models["item_user_matrix"]
    k = min(top_n + 1, item_mat.shape[0])
    distances, indices = models["knn_item_model"].kneighbors(item_mat[col_idx], n_neighbors=k)

    rows = []
    for dist, nbr_col in zip(distances.flatten(), indices.flatten()):
        if int(nbr_col) == col_idx:
            continue
        nbr_mid = cf_map["col_to_movie"][int(nbr_col)]
        cat_idx = cf_map["movieId_to_catalog_idx"][nbr_mid]
        row = movies_df.iloc[cat_idx]
        sim = max(0.0, 1.0 - float(dist))
        rows.append({
            "tmdb_id": int(row["tmdb_id"]),
            "display_title": row["display_title"],
            "genres": row["genres"],
            "director": row["director"],
            "cast": row["cast"],
            "overview": row["overview"],
            "release_year": int(row["release_year"]),
            "runtime": int(row["runtime"]),
            "weighted_rating": float(row["weighted_rating"]),
            "score": round(sim, 4),
            "match_pct": min(99, max(55, int(round(55 + sim * 44)))),
        })
    return pd.DataFrame(rows[:top_n]), ""


def get_cf_recs_for_user(user_id, movies_df, models, top_n=10):
    """User-Based KNN personalized recommendations for a MovieLens userId."""
    cf_map = models["cf_mappings"]
    if user_id not in cf_map["user_to_row"]:
        return pd.DataFrame()

    u_row = cf_map["user_to_row"][user_id]
    user_mat = models["user_item_matrix"]
    distances, indices = models["knn_user_model"].kneighbors(user_mat[u_row], n_neighbors=21)

    watched_cols = set(user_mat[u_row].nonzero()[1])
    weighted_sum = np.zeros(user_mat.shape[1], dtype=np.float32)
    sim_sum = np.zeros(user_mat.shape[1], dtype=np.float32)

    for dist, nbr_row in zip(distances.flatten(), indices.flatten()):
        if int(nbr_row) == u_row:
            continue
        sim = max(0.0, 1.0 - float(dist))
        if sim <= 0:
            continue
        nbr_ratings = user_mat[int(nbr_row)].toarray().flatten()
        mask = nbr_ratings > 0
        weighted_sum[mask] += sim * nbr_ratings[mask]
        sim_sum[mask] += sim

    pred_scores = weighted_sum / (sim_sum + 1.0)
    for col in watched_cols:
        pred_scores[col] = -1.0

    top_cols = np.argsort(pred_scores)[::-1][:top_n]
    max_pred = float(pred_scores[top_cols[0]]) if len(top_cols) > 0 and pred_scores[top_cols[0]] > 0 else 5.0
    rows = []
    for col in top_cols:
        if pred_scores[col] <= 0:
            continue
        mid = cf_map["col_to_movie"][int(col)]
        cat_idx = cf_map["movieId_to_catalog_idx"][mid]
        row = movies_df.iloc[cat_idx]
        rel = float(pred_scores[col]) / (max_pred + 1e-9)
        rows.append({
            "tmdb_id": int(row["tmdb_id"]),
            "display_title": row["display_title"],
            "genres": row["genres"],
            "director": row["director"],
            "cast": row["cast"],
            "overview": row["overview"],
            "release_year": int(row["release_year"]),
            "runtime": int(row["runtime"]),
            "weighted_rating": float(row["weighted_rating"]),
            "score": round(float(pred_scores[col]), 3),
            "match_pct": min(99, max(65, int(round(65 + rel * 33)))),
        })
    return pd.DataFrame(rows)


def get_hybrid_recs_by_movie(movie_title, movies_df, models, alpha=AUTO_HYBRID_ALPHA, top_n=10):
    """Automatically blend content similarity and crowd rating patterns with cold-start fallback."""
    matches = movies_df[movies_df["display_title"].str.lower() == movie_title.strip().lower()]
    if len(matches) == 0:
        return pd.DataFrame(), ""

    target_idx = int(matches.index[0])
    target_movie_id = int(movies_df.loc[target_idx, "movieId"])

    content_scores = cosine_similarity(
        models["tfidf_matrix"][target_idx], models["tfidf_matrix"]
    ).flatten()

    cf_map = models["cf_mappings"]
    cf_scores = np.zeros(len(movies_df), dtype=np.float32)
    used_cf = False

    if target_movie_id in cf_map["movie_to_col"]:
        used_cf = True
        col_idx = cf_map["movie_to_col"][target_movie_id]
        item_mat = models["item_user_matrix"]
        k_query = min(200, item_mat.shape[0])
        distances, indices = models["knn_item_model"].kneighbors(item_mat[col_idx], n_neighbors=k_query)
        for dist, nbr_col in zip(distances.flatten(), indices.flatten()):
            nbr_mid = cf_map["col_to_movie"][int(nbr_col)]
            cat_idx = cf_map["movieId_to_catalog_idx"][nbr_mid]
            cf_scores[cat_idx] = max(0.0, 1.0 - float(dist))
    else:
        wr = movies_df["weighted_rating"].values.astype(np.float32)
        cf_scores = (wr - wr.min()) / (wr.max() - wr.min() + 1e-9)

    hybrid_scores = (alpha * content_scores) + ((1.0 - alpha) * cf_scores)
    hybrid_scores[target_idx] = -1.0

    top_indices = np.argsort(hybrid_scores)[::-1][:top_n]
    max_h = float(hybrid_scores[top_indices[0]]) if len(top_indices) > 0 and hybrid_scores[top_indices[0]] > 0 else 1.0
    mode_text = "Personalized Content & Viewer Ratings" if used_cf else "Content & Audience Quality Match"

    rows = []
    for idx in top_indices:
        row = movies_df.iloc[idx]
        rel = float(hybrid_scores[idx]) / (max_h + 1e-9)
        rows.append({
            "tmdb_id": int(row["tmdb_id"]),
            "display_title": row["display_title"],
            "genres": row["genres"],
            "director": row["director"],
            "cast": row["cast"],
            "overview": row["overview"],
            "release_year": int(row["release_year"]),
            "runtime": int(row["runtime"]),
            "weighted_rating": float(row["weighted_rating"]),
            "score": round(float(hybrid_scores[idx]), 4),
            "match_pct": min(99, max(65, int(round(65 + rel * 34)))),
        })
    return pd.DataFrame(rows), mode_text


def get_hybrid_recs_for_user(user_id, movies_df, ratings_df, models, alpha=AUTO_HYBRID_ALPHA, top_n=10):
    """Automatically generate personalized picks for a user using their watch history."""
    cf_map = models["cf_mappings"]
    if user_id not in cf_map["user_to_row"]:
        return pd.DataFrame()

    u_row = cf_map["user_to_row"][user_id]
    user_mat = models["user_item_matrix"]
    watched_cols = set(user_mat[u_row].nonzero()[1])
    watched_cat = {cf_map["movieId_to_catalog_idx"][cf_map["col_to_movie"][c]] for c in watched_cols}

    user_ratings = ratings_df[ratings_df["userId"] == user_id]
    liked = user_ratings[user_ratings["rating"] >= 3.5]
    if len(liked) == 0:
        liked = user_ratings

    liked_indices, liked_weights = [], []
    for _, r in liked.iterrows():
        mid = int(r["movieId"])
        if mid in cf_map["movieId_to_catalog_idx"]:
            liked_indices.append(cf_map["movieId_to_catalog_idx"][mid])
            liked_weights.append(float(r["rating"]))

    weights_arr = np.array(liked_weights, dtype=np.float32).reshape(-1, 1)
    user_profile = np.asarray((models["tfidf_matrix"][liked_indices].multiply(weights_arr)).mean(axis=0))
    content_scores = cosine_similarity(user_profile, models["tfidf_matrix"]).flatten()
    if content_scores.max() > 0:
        content_scores = content_scores / content_scores.max()

    distances, indices = models["knn_user_model"].kneighbors(user_mat[u_row], n_neighbors=21)
    weighted_sum = np.zeros(user_mat.shape[1], dtype=np.float32)
    sim_sum = np.zeros(user_mat.shape[1], dtype=np.float32)
    for dist, nbr_row in zip(distances.flatten(), indices.flatten()):
        if int(nbr_row) == u_row:
            continue
        sim = max(0.0, 1.0 - float(dist))
        if sim <= 0:
            continue
        nbr_ratings = user_mat[int(nbr_row)].toarray().flatten()
        mask = nbr_ratings > 0
        weighted_sum[mask] += sim * nbr_ratings[mask]
        sim_sum[mask] += sim

    raw_cf = weighted_sum / (sim_sum + 1.0)
    cf_scores = np.zeros(len(movies_df), dtype=np.float32)
    for col_idx, val in enumerate(raw_cf):
        if val > 0:
            cat_idx = cf_map["movieId_to_catalog_idx"][cf_map["col_to_movie"][col_idx]]
            cf_scores[cat_idx] = val
    if cf_scores.max() > 0:
        cf_scores = cf_scores / cf_scores.max()

    hybrid_scores = (alpha * content_scores) + ((1.0 - alpha) * cf_scores)
    for cat_idx in watched_cat:
        hybrid_scores[cat_idx] = -1.0

    top_indices = np.argsort(hybrid_scores)[::-1][:top_n]
    max_h = float(hybrid_scores[top_indices[0]]) if len(top_indices) > 0 and hybrid_scores[top_indices[0]] > 0 else 1.0

    rows = []
    for idx in top_indices:
        row = movies_df.iloc[idx]
        rel = float(hybrid_scores[idx]) / (max_h + 1e-9)
        rows.append({
            "tmdb_id": int(row["tmdb_id"]),
            "display_title": row["display_title"],
            "genres": row["genres"],
            "director": row["director"],
            "cast": row["cast"],
            "overview": row["overview"],
            "release_year": int(row["release_year"]),
            "runtime": int(row["runtime"]),
            "weighted_rating": float(row["weighted_rating"]),
            "score": round(float(hybrid_scores[idx]), 4),
            "match_pct": min(99, max(68, int(round(68 + rel * 31)))),
        })
    return pd.DataFrame(rows)


def render_movie_card(row, rank=None):
    """Render a cinema-themed movie card with gold rating pill, genre tags, and match badge."""
    title = html.escape(str(row["display_title"]))
    director = html.escape(str(row["director"]))
    overview = html.escape(str(row["overview"]))
    if len(overview) > 220:
        overview = overview[:217] + "..."

    year_text = str(int(row["release_year"])) if int(row["release_year"]) > 0 else "Unknown"
    runtime_text = f"{int(row['runtime'])} min"
    prefix = f"#{rank} " if rank is not None else ""

    # Top-right pills: Match % (if present) and IMDb-style gold rating
    right_badges = ""
    if "match_pct" in row and pd.notna(row["match_pct"]):
        right_badges += f"<span class='badge-match'>Relevance: {int(row['match_pct'])}%</span> "
    right_badges += f"<span class='badge-rating'>★ {row['weighted_rating']:.1f} / 10</span>"

    # Individual genre pills (up to 4)
    genre_pills = ""
    for g in str(row["genres"]).split(",")[:4]:
        g_clean = g.strip()
        if g_clean:
            genre_pills += f"<span class='badge-genre'>{html.escape(g_clean)}</span>"

    cast_line = ""
    if "cast" in row and str(row["cast"]) != "Unknown":
        top_cast = ", ".join([c.strip() for c in str(row["cast"]).split(",")[:3]])
        cast_line = f" &nbsp;|&nbsp; <b>Cast:</b> {html.escape(top_cast)}"

    st.markdown(
        f"""
        <div class="movie-card">
            <div class="movie-card-header">
                <div class="movie-title">{prefix}{title} <span class="movie-year">({year_text})</span></div>
                <div>{right_badges}</div>
            </div>
            <div class="badge-row">{genre_pills}</div>
            <div class="movie-meta">
                <b>Director:</b> {director} &nbsp;|&nbsp;
                <b>Runtime:</b> {runtime_text}{cast_line}
            </div>
            <div class="movie-overview">{overview}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
