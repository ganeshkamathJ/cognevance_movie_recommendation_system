"""User-based collaborative filtering with a popularity fallback."""
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .config import MODEL

RESULT_COLUMNS = ["movieId", "title", "genres", "predicted_rating", "neighbour_support", "method"]


class Recommender:
    """Store aligned user, movie, rating and similarity arrays."""

    def __init__(self, users, movies, ratings, similarity, default_k=20):
        self.users = users
        self.movies = movies.reset_index(drop=True)
        self.ratings = ratings
        self.similarity = similarity
        self.default_k = default_k
        self.user_rows = {user: row for row, user in enumerate(users)}
        self.support = np.isfinite(ratings).sum(axis=0)
        self.means = np.divide(np.nansum(ratings, axis=0), self.support,
                               out=np.full(len(movies), np.nan), where=self.support > 0)

    @classmethod
    def fit(cls, movies: pd.DataFrame, ratings: pd.DataFrame, default_k: int = 20):
        matrix = ratings.pivot(index="userId", columns="movieId", values="rating")
        catalog = movies.sort_values("movieId")
        values = matrix.reindex(columns=catalog.movieId).to_numpy(dtype=np.float32, copy=True)
        return cls(matrix.index.to_numpy(), catalog, values,
                   cosine_similarity(np.nan_to_num(values)), default_k)

    def predict(self, row: int, k: int, min_support: int) -> tuple[np.ndarray, np.ndarray]:
        sims = self.similarity[row].copy()
        sims[row] = 0
        order = np.argsort(-sims, kind="stable")
        neighbours = order[sims[order] > 0][:k]
        values = self.ratings[neighbours]
        observed = np.isfinite(values)
        support = observed.sum(axis=0)
        weights = sims[neighbours]
        denominator = weights @ observed.astype(np.float32)
        numerator = weights @ np.nan_to_num(values)
        valid = (support >= min_support) & (denominator > 0) & np.isnan(self.ratings[row])
        scores = np.divide(numerator, denominator, out=np.full(len(self.movies), np.nan), where=valid)
        return scores, support

    def recommend_movies(self, user_id: int, top_n: int = 10, k: int = 20,
                         min_support: int = 3) -> pd.DataFrame:
        """Return up to top_n unseen movies or popularity picks for a new user."""
        for name, value in {"user_id": user_id, "top_n": top_n, "k": k,
                            "min_support": min_support}.items():
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        row = self.user_rows.get(user_id)
        if row is None:
            indices = np.lexsort((self.movies.movieId, -self.means, -self.support))
            indices = indices[self.support[indices] > 0][:top_n]
            scores, support, method = self.means, np.zeros_like(self.support), "Popularity"
        else:
            scores, support = self.predict(row, k, min_support)
            indices = np.lexsort((self.movies.movieId, -support, -scores))
            indices = indices[np.isfinite(scores[indices])][:top_n]
            method = "Collaborative filtering"
        result = self.movies.iloc[indices].assign(predicted_rating=scores[indices],
                                                  neighbour_support=support[indices], method=method)
        return result[RESULT_COLUMNS].reset_index(drop=True)

    def similar_movies(self, movie_id: int, top_n: int = 8) -> pd.DataFrame:
        """Rank movies by genre overlap and cosine similarity across shared viewers."""
        if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        source = self.movies.index[self.movies.movieId.eq(movie_id)]
        if source.empty:
            raise ValueError("Choose a movie from the catalog")
        source = source[0]
        genres = self.movies.genres.str.split("|").map(set)
        source_genres = genres.iloc[source] - {"(no genres listed)"}
        shared = genres.map(source_genres.intersection)
        overlaps = shared.map(len).to_numpy()
        unions = genres.map(lambda values: len(source_genres | (values - {"(no genres listed)"}))).to_numpy()
        genre_score = np.divide(overlaps, unions, out=np.zeros(len(genres)), where=unions > 0)

        source_ratings = self.ratings[:, source]
        viewers = np.isfinite(source_ratings)
        ratings = np.nan_to_num(self.ratings[viewers])
        co_ratings = np.count_nonzero(ratings, axis=0)
        other_norms = np.linalg.norm(ratings, axis=0)
        # Measure the source norm over the users who also rated each candidate.
        source_norms = np.sqrt(np.square(source_ratings[viewers]) @ (ratings > 0))
        denominator = other_norms * source_norms
        cosine = np.divide(source_ratings[viewers] @ ratings, denominator,
                           out=np.zeros(len(genres)), where=denominator > 0)
        agreement = cosine * co_ratings / (co_ratings + 20)
        scores = 0.65 * genre_score + 0.35 * agreement
        candidates = (overlaps > 0) | (co_ratings >= 5)
        candidates[source] = False
        order = np.lexsort((self.movies.movieId, -self.support, -scores))
        indices = order[candidates[order]][:top_n]
        return self.movies.iloc[indices].assign(
            shared_genres=shared.iloc[indices].map(lambda values: ", ".join(sorted(values))),
            shared_viewers=co_ratings[indices], average_rating=self.means[indices],
            rating_count=self.support[indices],
        ).reset_index(drop=True)

    def save(self, path: Path = MODEL) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, users=self.users, movie_ids=self.movies.movieId.to_numpy(),
                            titles=self.movies.title.to_numpy(dtype=str),
                            genres=self.movies.genres.to_numpy(dtype=str), ratings=self.ratings,
                            similarity=self.similarity, default_k=self.default_k)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path = MODEL):
        with np.load(path, allow_pickle=False) as data:
            movies = pd.DataFrame({"movieId": data["movie_ids"], "title": data["titles"],
                                   "genres": data["genres"]})
            return cls(data["users"], movies, data["ratings"], data["similarity"], int(data["default_k"]))


def recommend_movies(user_id: int, top_n: int = 10, k: int = 20,
                     min_support: int = 3) -> pd.DataFrame:
    """Recommend movies using the locally built serving artifact."""
    return Recommender.load().recommend_movies(user_id, top_n, k, min_support)
