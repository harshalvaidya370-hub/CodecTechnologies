import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """
    Content-Based Filtering using TF-IDF on movie genres, tags, and descriptions.
    Computes cosine similarity between movie feature vectors to find similar movies.
    """

    def __init__(self, movies_df: pd.DataFrame):
        self.movies_df = movies_df.copy().reset_index(drop=True)
        self.similarity_matrix = None
        self._build_model()

    def _build_features(self) -> pd.Series:
        """Combine genre, tags, and description into a single text feature."""
        df = self.movies_df
        # Normalise and concatenate features
        features = (
            df["genre"].fillna("").str.lower().str.replace(" ", "_") + " "
            + df["tags"].fillna("").str.lower() + " "
            + df["description"].fillna("").str.lower()
        )
        return features

    def _build_model(self):
        """Fit TF-IDF vectoriser and compute cosine similarity matrix."""
        features = self._build_features()
        tfidf = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
        )
        tfidf_matrix = tfidf.fit_transform(features)
        self.similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    def recommend(self, movie_id: int, top_n: int = 10, exclude_ids: list = None) -> list:
        """
        Return top-N similar movies for a given movie_id.

        Args:
            movie_id: The ID of the seed movie (1-indexed as in CSV).
            top_n: Number of recommendations to return.
            exclude_ids: List of movie IDs to exclude from results.

        Returns:
            List of dicts with movie info and similarity score.
        """
        exclude_ids = set(exclude_ids or [])
        # Find index in DataFrame
        idx_series = self.movies_df.index[self.movies_df["id"] == movie_id]
        if idx_series.empty:
            return []
        idx = idx_series[0]

        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        # Skip the movie itself (score = 1.0)
        sim_scores = [s for s in sim_scores if self.movies_df.iloc[s[0]]["id"] != movie_id]
        # Exclude requested IDs
        sim_scores = [s for s in sim_scores if self.movies_df.iloc[s[0]]["id"] not in exclude_ids]

        results = []
        for matrix_idx, score in sim_scores[:top_n]:
            row = self.movies_df.iloc[matrix_idx]
            results.append({
                "id": int(row["id"]),
                "title": row["title"],
                "year": int(row["year"]),
                "genre": row["genre"],
                "description": row["description"],
                "poster_url": str(row.get("poster_url", "")),
                "avg_rating": float(row["avg_rating"]),
                "similarity_score": round(float(score), 4),
                "reason": f"Similar to your interest in {row['genre']} movies",
            })
        return results

    def recommend_for_genres(self, genres: list, top_n: int = 10) -> list:
        """
        Recommend movies for a list of genre preferences without a seed movie.

        Args:
            genres: List of genre strings (e.g., ['Action', 'Drama']).
            top_n: Number of results.

        Returns:
            List of movie dicts with relevance scores.
        """
        genre_query = " ".join(genres).lower()
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
        features = self._build_features()
        tfidf_matrix = tfidf.fit_transform(features)
        query_vec = tfidf.transform([genre_query])
        scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

        top_indices = np.argsort(scores)[::-1][:top_n]
        results = []
        for idx in top_indices:
            row = self.movies_df.iloc[idx]
            results.append({
                "id": int(row["id"]),
                "title": row["title"],
                "year": int(row["year"]),
                "genre": row["genre"],
                "description": row["description"],
                "poster_url": str(row.get("poster_url", "")),
                "avg_rating": float(row["avg_rating"]),
                "similarity_score": round(float(scores[idx]), 4),
                "reason": f"Matches your preferred genres: {', '.join(genres)}",
            })
        return results
