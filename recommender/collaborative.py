import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Synthetic user-rating matrix (20 users × 100 movies)
# Designed to reflect realistic genre-based tastes so the CF algorithm
# actually produces meaningful clusters.
# ---------------------------------------------------------------------------
SYNTHETIC_RATINGS = None  # lazily initialised


def _build_synthetic_ratings(num_movies: int) -> np.ndarray:
    """Return a (20 × num_movies) rating matrix with realistic patterns."""
    rng = np.random.default_rng(42)
    num_users = 20
    R = np.zeros((num_users, num_movies))

    # Define user "archetypes" – pairs of (preferred_movie_indices, rating_range)
    archetypes = [
        # Action/Superhero fans – movies 3,9,14,21,22,23,24,28,29,30 (0-indexed: 2,8,13,20,21,22,23,27,28,29)
        (list(range(0, 15)) + list(range(20, 32)), (4, 5)),
        # Drama/Oscar fans – 0,1,4,5,7,10,11,50,51,52
        ([0,1,4,5,7,10,11,50,51,52,55,57,62,63,64], (4, 5)),
        # Sci-Fi fans – 9,12,13,16,39,40,41,42,43,65
        ([9,12,13,16,39,40,41,42,43,65], (4, 5)),
        # Horror/Thriller fans – 11,34,35,36,37,38,54,55,58,59
        ([11,34,35,36,37,38,54,55,58,59], (4, 5)),
        # Animation fans – 17,18,19,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97
        ([17,18,19,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97], (4, 5)),
        # Crime/Thriller – 1,3,10,11,55,56,57,58,59,33,34
        ([1,3,10,11,55,56,57,58,59,33,34], (4, 5)),
        # War/History – 4,44,45,46,67,68,69,70,73,74,75
        ([4,44,45,46,67,68,69,70,73,74,75], (4, 5)),
        # Romance/Drama – 7,14,48,49,63,76,77,78,85
        ([7,14,48,49,63,76,77,78,85], (4, 5)),
        # International cinema – 30,79,80,75,76,77,78,81,82,83
        ([30,79,80,75,76,77,78,81,82,83], (4, 5)),
        # Family/Adventure – 17,18,19,90,91,92,93,94,95,96,97,98
        ([17,18,19,90,91,92,93,94,95,96,97,98], (4, 5)),
        # Mix Action + Sci-Fi – 2,3,8,9,13,25,26,27,28,29,39,40
        ([2,3,8,9,13,25,26,27,28,29,39,40], (4, 5)),
        # Psychological Thriller – 6,11,34,35,54,55,58,59,60,31,32
        ([6,11,34,35,54,55,58,59,60,31,32], (4, 5)),
        # Classic cinema lover – 62,63,64,65,66,67,68,75,77,78
        ([62,63,64,65,66,67,68,75,77,78], (4, 5)),
        # Blockbuster lover – 2,8,13,14,15,24,29,30,46,70,98
        ([2,8,13,14,15,24,29,30,46,70,98], (3, 5)),
        # Comedy lover – 50,33,48,49,77,26,27,47,97
        ([50,33,48,49,77,26,27,47,97], (4, 5)),
        # Adventure lover – 5,12,16,17,43,45,80,81,98,99
        ([5,12,16,17,43,45,80,81,98,99], (3, 5)),
        # Music/Art lover – 48,49,50,62,77,78
        ([48,49,50,62,77,78], (4, 5)),
        # Dark drama lover – 1,3,6,10,31,32,55,56,57,60,61
        ([1,3,6,10,31,32,55,56,57,60,61], (4, 5)),
        # General viewer 1 (wide tastes)
        (list(range(0, 50, 3)), (2, 5)),
        # General viewer 2 (wide tastes)
        (list(range(0, 100, 4)), (2, 4)),
    ]

    for user_idx, (movie_indices, rating_range) in enumerate(archetypes):
        for m_idx in movie_indices:
            if m_idx < num_movies:
                R[user_idx, m_idx] = rng.integers(rating_range[0], rating_range[1] + 1)

    return R.astype(float)


class CollaborativeRecommender:
    """
    User-Based Collaborative Filtering.

    The current session user's ratings are combined with a synthetic user
    matrix. Pearson-like cosine similarity is used to find similar users
    and derive predicted ratings for unseen movies.
    """

    def __init__(self, movies_df: pd.DataFrame):
        self.movies_df = movies_df.copy().reset_index(drop=True)
        self.num_movies = len(movies_df)
        self.base_ratings = _build_synthetic_ratings(self.num_movies)  # (20 × N)

    def _build_full_matrix(self, user_ratings: dict) -> np.ndarray:
        """
        Append the current user's ratings as a new row to the synthetic matrix.

        Args:
            user_ratings: {movie_id (1-indexed): rating (1-5)}

        Returns:
            Matrix of shape (21 × num_movies)
        """
        user_row = np.zeros(self.num_movies)
        for movie_id, rating in user_ratings.items():
            # movie_id is 1-indexed; DataFrame index is 0-indexed
            idx_series = self.movies_df.index[self.movies_df["id"] == movie_id]
            if not idx_series.empty:
                user_row[idx_series[0]] = rating
        full_matrix = np.vstack([self.base_ratings, user_row])
        return full_matrix, user_row

    def recommend(self, user_ratings: dict, top_n: int = 10) -> list:
        """
        Generate collaborative filtering recommendations.

        Args:
            user_ratings: {movie_id: rating} dict from the session.
            top_n: Number of movies to recommend.

        Returns:
            List of movie dicts with predicted_rating score.
        """
        if not user_ratings:
            # Cold-start: return top-rated movies
            top = self.movies_df.nlargest(top_n, "avg_rating")
            return [
                {
                    "id": int(r["id"]),
                    "title": r["title"],
                    "year": int(r["year"]),
                    "genre": r["genre"],
                    "description": r["description"],
                    "poster_url": str(r.get("poster_url", "")),
                    "avg_rating": float(r["avg_rating"]),
                    "predicted_rating": float(r["avg_rating"]),
                    "reason": "Top-rated movie (start rating movies for personalised picks!)",
                }
                for _, r in top.iterrows()
            ]

        full_matrix, current_user_row = self._build_full_matrix(user_ratings)
        current_user_idx = len(full_matrix) - 1

        # Cosine similarity between current user and all others
        sim_scores = cosine_similarity(
            full_matrix[current_user_idx].reshape(1, -1),
            full_matrix[:-1],  # exclude current user
        ).flatten()

        # Weighted average predicted rating for each unrated movie
        rated_indices = set()
        for movie_id in user_ratings:
            idx_series = self.movies_df.index[self.movies_df["id"] == movie_id]
            if not idx_series.empty:
                rated_indices.add(idx_series[0])

        predicted = []
        for movie_idx in range(self.num_movies):
            if movie_idx in rated_indices:
                continue
            # Only use neighbours who rated this movie
            neighbour_ratings = full_matrix[:-1, movie_idx]
            mask = neighbour_ratings > 0
            if not mask.any():
                continue
            weights = sim_scores[mask]
            ratings = neighbour_ratings[mask]
            if weights.sum() == 0:
                continue
            pred = np.dot(weights, ratings) / (np.abs(weights).sum() + 1e-9)
            predicted.append((movie_idx, pred))

        predicted.sort(key=lambda x: x[1], reverse=True)

        results = []
        for movie_idx, pred_rating in predicted[:top_n]:
            row = self.movies_df.iloc[movie_idx]
            results.append({
                "id": int(row["id"]),
                "title": row["title"],
                "year": int(row["year"]),
                "genre": row["genre"],
                "description": row["description"],
                "poster_url": str(row.get("poster_url", "")),
                "avg_rating": float(row["avg_rating"]),
                "predicted_rating": round(float(pred_rating), 2),
                "reason": "Users with similar taste loved this movie",
            })
        return results
