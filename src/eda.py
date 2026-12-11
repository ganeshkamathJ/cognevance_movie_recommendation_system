"""Generate the project charts from validated data."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CHARTS, METRICS
from .preprocessing import movie_stats, prepare
from .recommender import Recommender

ACCENT = "#6746bd"


def generate(movies: pd.DataFrame, ratings: pd.DataFrame, model: Recommender) -> dict:
    CHARTS.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    stats = movie_stats(ratings)
    popular = stats.sort_values(["rating_count", "movieId"], ascending=[False, True]).head(10)
    top = stats[stats.rating_count >= 50].sort_values(
        ["average_rating", "rating_count", "movieId"], ascending=[False, False, True]).head(10)
    genres = movies.set_index("movieId").genres.str.split("|").explode().value_counts()
    activity = ratings.groupby("userId").size()
    genre_activity = ratings.genres.str.split("|").explode().value_counts()
    yearly = ratings.groupby(ratings.timestamp.dt.year).size()

    def save(fig, ax, name, title, xlabel, ylabel):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(CHARTS / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    horizontal = [
        (popular.set_index("title").rating_count, "popular_movies", "Most rated movies", "Ratings"),
        (top.set_index("title").average_rating, "top_rated_movies", "Highest rated · 50+ ratings", "Mean rating"),
        (genres, "genre_distribution", "Catalog movies by genre", "Movies"),
        (genre_activity, "genre_activity", "Rating activity by genre", "Ratings"),
    ]
    for series, name, title, label in horizontal:
        fig, ax = plt.subplots(figsize=(9, 5))
        series.iloc[::-1].plot.barh(ax=ax, color=ACCENT)
        save(fig, ax, name, title, label, "")

    fig, ax = plt.subplots(figsize=(8, 4))
    ratings.rating.value_counts().sort_index().plot.bar(ax=ax, color=ACCENT, rot=0)
    save(fig, ax, "rating_distribution", "Distribution of movie ratings", "Stars", "Ratings")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(activity, bins=30, color=ACCENT)
    save(fig, ax, "user_activity", "Ratings per user", "Ratings submitted", "Users")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(yearly.index, yearly, color=ACCENT)
    save(fig, ax, "rating_trends", "MovieLens rating activity by year", "Year", "Ratings")

    rated = np.isfinite(model.ratings).sum()
    capacity = model.ratings.size
    fig, ax = plt.subplots(figsize=(8, 3))
    observed = 100 * rated / capacity
    ax.barh(["User–movie matrix"], [observed], color=ACCENT, label=f"Observed {observed:.2f}%")
    ax.barh(["User–movie matrix"], [100-observed], left=[observed],
            color="#ded6f4", label=f"Missing {100-observed:.2f}%")
    ax.legend()
    save(fig, ax, "matrix_sparsity", "Share of observed user–movie pairs", "Percent", "")

    count = min(len(model.users), 30)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(model.similarity[:count, :count], cmap="Purples", vmin=0, vmax=1)
    step = max(1, count // 6)
    ticks = range(0, count, step)
    ax.set_xticks(ticks, model.users[:count:step])
    ax.set_yticks(ticks, model.users[:count:step])
    fig.colorbar(image, ax=ax, label="Cosine similarity")
    save(fig, ax, "user_similarity", f"Cosine similarity · first {count} users", "User ID", "User ID")

    summary = {"mean_rating": float(ratings.rating.mean()), "most_common_rating": float(ratings.rating.mode().iloc[0]),
               "most_rated_movie": popular.iloc[0].title, "most_rated_count": int(popular.iloc[0].rating_count),
               "highest_rated_movie": top.iloc[0].title if not top.empty else None,
               "largest_genre": genres.index[0], "largest_genre_count": int(genres.iloc[0]),
               "median_user_ratings": float(activity.median()), "matrix_sparsity": float(1-rated/capacity),
               "first_year": int(yearly.index.min()), "last_year": int(yearly.index.max())}
    (METRICS / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluation_charts(metrics: dict) -> None:
    validation = pd.DataFrame(metrics["validation"]).set_index("k")
    test = pd.DataFrame(metrics["test"]).T
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ["RMSE", "Coverage", "Recall@10"]):
        ax.plot(validation.index, validation[metric], "o-", color=ACCENT)
        ax.set(title=metric, xlabel="Neighbours")
        ax.set_xticks(validation.index)
    fig.savefig(CHARTS / "validation_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    test[["MAE", "RMSE"]].astype(float).T.plot.bar(ax=axes[0], rot=0)
    test[["Coverage", "Precision@10", "Recall@10"]].astype(float).T.plot.bar(ax=axes[1], rot=0)
    axes[0].set_title("Rating prediction error")
    axes[1].set_title("Prediction coverage and ranking")
    fig.savefig(CHARTS / "test_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    movies, ratings, _ = prepare()
    generate(movies, ratings, Recommender.fit(movies, ratings))
