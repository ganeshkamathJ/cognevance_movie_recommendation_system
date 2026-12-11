"""Measure held-out rating accuracy and catalog ranking quality."""
import numpy as np
import pandas as pd

from .recommender import Recommender

NEIGHBOURHOODS = (5, 10, 20, 30, 50)
RANK_K = 10
RELEVANCE = 4.0
MIN_SUPPORT = 3


def split_ratings(ratings: pd.DataFrame, seed: int = 42):
    """Split user histories with at least ten interactions kept for training."""
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    ratings = ratings.sort_values(["userId", "movieId"]).reset_index(drop=True)
    for indices in ratings.groupby("userId").indices.values():
        indices = rng.permutation(indices)
        holdout = min(len(indices) // 5, max(0, (len(indices) - 10) // 2))
        parts[0].extend(indices[2 * holdout:])
        parts[1].extend(indices[:holdout])
        parts[2].extend(indices[holdout:2 * holdout])
    return tuple(ratings.iloc[indices].reset_index(drop=True) for indices in parts)


def measure(model: Recommender, held_out: pd.DataFrame, k: int | None) -> dict:
    """Rank unseen catalog items and score held-out ratings with predictions."""
    positions = pd.Index(model.movies.movieId)
    errors, precisions, recalls = [], [], []
    total, covered = 0, 0
    for user, group in held_out.groupby("userId"):
        row = model.user_rows[user]
        indices = positions.get_indexer(group.movieId)
        actual = group.rating.to_numpy()
        if k is None:
            scores = np.where(np.isnan(model.ratings[row]), model.means, np.nan)
            support = model.support
        else:
            scores, support = model.predict(row, k, MIN_SUPPORT)

        predicted = scores[indices]
        mask = np.isfinite(predicted)
        errors.extend(predicted[mask] - actual[mask])
        total += len(actual)
        covered += int(mask.sum())
        relevant = indices[actual >= RELEVANCE]
        if len(relevant):
            order = np.lexsort((model.movies.movieId, -support, -scores))
            ranked = order[np.isfinite(scores[order])][:RANK_K]
            hits = np.intersect1d(ranked, relevant).size
            precisions.append(hits / RANK_K)
            recalls.append(hits / len(relevant))
    errors = np.asarray(errors)
    return {
        "MAE": float(np.abs(errors).mean()) if covered else None,
        "RMSE": float(np.sqrt(np.square(errors).mean())) if covered else None,
        "Coverage": covered / total if total else None,
        "Precision@10": float(np.mean(precisions)) if precisions else None,
        "Recall@10": float(np.mean(recalls)) if recalls else None,
        "predicted": covered, "held_out": total, "ranking_users": len(recalls),
    }


def evaluate(movies: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    train, validation, test = split_ratings(ratings)
    validation_model = Recommender.fit(movies, train)
    experiments = [{"k": k, **measure(validation_model, validation, k)} for k in NEIGHBOURHOODS]
    selected = max(experiments, key=lambda result: (result["Recall@10"] or 0,
                                                   result["Coverage"] or 0, -result["k"]))["k"]
    test_training = pd.concat([train, validation], ignore_index=True)
    test_model = Recommender.fit(movies, test_training)
    return {"seed": 42, "min_support": MIN_SUPPORT, "relevance": RELEVANCE, "rank_k": RANK_K,
            "split": {"training": len(train), "validation": len(validation), "test": len(test)},
            "selected_k": selected, "validation": experiments,
            "test": {"Collaborative filtering": measure(test_model, test, selected),
                     "Movie mean": measure(test_model, test, None)}}
