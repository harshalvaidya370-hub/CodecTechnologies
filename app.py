import os
import json
import pandas as pd
from flask import Flask, render_template, request, session, jsonify, redirect, url_for
from recommender.content_based import ContentBasedRecommender
from recommender.collaborative import CollaborativeRecommender

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "movie-recommender-secret-2024"

# ---------------------------------------------------------------------------
# Load data & build models once at startup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "movies.csv")

movies_df = pd.read_csv(DATA_PATH)
# Ensure correct types
movies_df["id"] = movies_df["id"].astype(int)
movies_df["year"] = movies_df["year"].astype(int)
movies_df["avg_rating"] = movies_df["avg_rating"].astype(float)

content_rec = ContentBasedRecommender(movies_df)
collab_rec = CollaborativeRecommender(movies_df)

# All unique genres (flattened)
ALL_GENRES = sorted(
    set(
        g.strip()
        for genres in movies_df["genre"]
        for g in str(genres).split()
    )
)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def get_user_ratings() -> dict:
    """Return {movie_id: rating} from the session."""
    raw = session.get("ratings", {})
    return {int(k): int(v) for k, v in raw.items()}


def movies_to_dicts(df: pd.DataFrame) -> list:
    """Convert a DataFrame slice to a list of record dicts."""
    return df.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Landing / home page."""
    stats = {
        "total_movies": len(movies_df),
        "total_genres": len(ALL_GENRES),
        "total_users": 20,  # synthetic users
        "user_ratings": len(get_user_ratings()),
    }
    # Featured movies: top 6 by avg_rating
    featured = movies_df.nlargest(6, "avg_rating").to_dict(orient="records")
    return render_template("index.html", stats=stats, featured=featured, genres=ALL_GENRES)


@app.route("/movies")
def movies():
    """Browse & rate movies page."""
    genre_filter = request.args.get("genre", "").strip()
    search_query = request.args.get("q", "").strip().lower()

    filtered = movies_df.copy()
    if genre_filter:
        filtered = filtered[filtered["genre"].str.contains(genre_filter, case=False, na=False)]
    if search_query:
        filtered = filtered[
            filtered["title"].str.lower().str.contains(search_query, na=False)
            | filtered["description"].str.lower().str.contains(search_query, na=False)
        ]

    user_ratings = get_user_ratings()
    movie_list = filtered.to_dict(orient="records")
    # Attach user's existing rating to each movie
    for m in movie_list:
        m["user_rating"] = user_ratings.get(m["id"], 0)

    return render_template(
        "movies.html",
        movies=movie_list,
        genres=ALL_GENRES,
        selected_genre=genre_filter,
        search_query=search_query,
        user_ratings=user_ratings,
    )


@app.route("/rate", methods=["POST"])
def rate():
    """Submit or update a movie rating."""
    data = request.get_json()
    movie_id = int(data.get("movie_id", 0))
    rating = int(data.get("rating", 0))

    if movie_id <= 0 or rating < 1 or rating > 5:
        return jsonify({"success": False, "error": "Invalid input"}), 400

    if "ratings" not in session:
        session["ratings"] = {}
    session["ratings"][str(movie_id)] = rating
    session.modified = True

    return jsonify({
        "success": True,
        "movie_id": movie_id,
        "rating": rating,
        "total_rated": len(session["ratings"]),
    })


@app.route("/rate/clear", methods=["POST"])
def clear_ratings():
    """Clear all user ratings."""
    session.pop("ratings", None)
    return jsonify({"success": True})


@app.route("/recommendations")
def recommendations():
    """Personalized recommendations page."""
    method = request.args.get("method", "hybrid")  # content | collab | hybrid
    user_ratings = get_user_ratings()

    content_recs = []
    collab_recs = []
    hybrid_recs = []

    if method in ("content", "hybrid"):
        if user_ratings:
            # Use the highest-rated movie as the seed
            seed_id = max(user_ratings, key=user_ratings.get)
            exclude = list(user_ratings.keys())
            content_recs = content_rec.recommend(seed_id, top_n=12, exclude_ids=exclude)
        else:
            # Genre-based fallback
            content_recs = content_rec.recommend_for_genres(["Drama", "Action"], top_n=12)

    if method in ("collab", "hybrid"):
        collab_recs = collab_rec.recommend(user_ratings, top_n=12)

    if method == "hybrid":
        # Merge: normalise scores and combine
        seen = {}
        for r in content_recs:
            seen[r["id"]] = dict(r, hybrid_score=r["similarity_score"] * 0.5)
        for r in collab_recs:
            if r["id"] in seen:
                seen[r["id"]]["hybrid_score"] += r["predicted_rating"] / 5 * 0.5
                seen[r["id"]]["reason"] = "Recommended by both content & collaborative filtering"
            else:
                seen[r["id"]] = dict(r, hybrid_score=r["predicted_rating"] / 5 * 0.5)
        hybrid_recs = sorted(seen.values(), key=lambda x: x["hybrid_score"], reverse=True)[:12]

    # Seed movie info
    seed_movie = None
    if user_ratings:
        seed_id = max(user_ratings, key=user_ratings.get)
        seed_row = movies_df[movies_df["id"] == seed_id]
        if not seed_row.empty:
            seed_movie = seed_row.iloc[0].to_dict()

    display_recs = hybrid_recs if method == "hybrid" else (content_recs if method == "content" else collab_recs)

    return render_template(
        "recommendations.html",
        recommendations=display_recs,
        method=method,
        user_ratings=user_ratings,
        seed_movie=seed_movie,
        total_rated=len(user_ratings),
    )


# ---------------------------------------------------------------------------
# JSON API endpoints
# ---------------------------------------------------------------------------
@app.route("/api/movies")
def api_movies():
    genre = request.args.get("genre", "")
    q = request.args.get("q", "").lower()
    df = movies_df.copy()
    if genre:
        df = df[df["genre"].str.contains(genre, case=False, na=False)]
    if q:
        df = df[df["title"].str.lower().str.contains(q, na=False)]
    return jsonify(df.to_dict(orient="records"))


@app.route("/api/recommend")
def api_recommend():
    method = request.args.get("method", "hybrid")
    user_ratings = get_user_ratings()

    if not user_ratings:
        return jsonify({"recommendations": [], "message": "No ratings found. Rate some movies first."})

    if method == "content":
        seed_id = max(user_ratings, key=user_ratings.get)
        recs = content_rec.recommend(seed_id, top_n=10, exclude_ids=list(user_ratings.keys()))
    elif method == "collab":
        recs = collab_rec.recommend(user_ratings, top_n=10)
    else:
        seed_id = max(user_ratings, key=user_ratings.get)
        c_recs = content_rec.recommend(seed_id, top_n=10, exclude_ids=list(user_ratings.keys()))
        cf_recs = collab_rec.recommend(user_ratings, top_n=10)
        seen = {r["id"]: dict(r, score=r["similarity_score"]) for r in c_recs}
        for r in cf_recs:
            if r["id"] not in seen:
                seen[r["id"]] = dict(r, score=r["predicted_rating"] / 5)
        recs = sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:10]

    return jsonify({"recommendations": recs, "method": method, "total_rated": len(user_ratings)})


@app.route("/api/ratings")
def api_ratings():
    return jsonify(get_user_ratings())


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
