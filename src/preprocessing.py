"""Validate MovieLens files and produce a reproducible cleaned dataset."""
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd

from .config import DATA, METRICS

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
FILES = ("movies.csv", "ratings.csv", "links.csv", "tags.csv", "README.txt")


def download(data_dir: Path = DATA) -> None:
    """Download only expected files from the official archive."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if all((data_dir / name).exists() for name in FILES):
        return
    with urlopen(URL, timeout=60) as response:
        archive = ZipFile(BytesIO(response.read()))
        for name in FILES:
            path = data_dir / name
            if not path.exists():
                path.write_bytes(archive.read(f"ml-latest-small/{name}"))


def prepare(data_dir: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return validated movies, joined ratings and a cleaning summary."""
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    schemas = [(movies, ["movieId", "title", "genres"]),
               (ratings, ["userId", "movieId", "rating", "timestamp"])]
    summary = {}
    for (frame, columns), name in zip(schemas, ("movies", "ratings")):
        missing = sorted(set(columns) - set(frame.columns))
        if missing:
            raise ValueError(f"Missing {name} columns: {missing}")
        summary[f"{name}_input"] = len(frame)
        summary[f"{name}_missing"] = frame[columns].isna().sum().to_dict()

    movies = movies[schemas[0][1]].copy()
    ratings = ratings[schemas[1][1]].copy()
    for frame, columns in [(movies, ["movieId"]), (ratings, ["userId", "movieId"])]:
        for name in columns:
            values = pd.to_numeric(frame[name], errors="coerce")
            frame[name] = values.where(values.gt(0) & values.mod(1).eq(0))
    movies = movies.dropna()
    movies = movies[movies.title.str.strip().ne("") & movies.genres.str.strip().ne("")]
    summary["invalid_movies"] = summary["movies_input"] - len(movies)
    unique_movies = movies.drop_duplicates()
    if unique_movies.movieId.duplicated().any():
        raise ValueError("Conflicting metadata for a movie ID")
    summary["duplicate_movies"] = len(movies) - len(unique_movies)
    movies = unique_movies.astype({"movieId": "int64"})

    ratings["rating"] = pd.to_numeric(ratings.rating, errors="coerce")
    ratings["timestamp"] = pd.to_datetime(pd.to_numeric(ratings.timestamp, errors="coerce"),
                                         unit="s", utc=True, errors="coerce")
    valid = ratings.rating.between(0.5, 5) & np.isclose(ratings.rating * 2, (ratings.rating * 2).round())
    ratings = ratings[valid].dropna()
    summary["invalid_ratings"] = summary["ratings_input"] - len(ratings)
    ratings = ratings.astype({"userId": "int64", "movieId": "int64"})
    before = len(ratings)
    ratings = ratings.sort_values("timestamp", kind="stable").drop_duplicates(
        ["userId", "movieId"], keep="last")
    summary["duplicate_ratings"] = before - len(ratings)
    joined = ratings.merge(movies, on="movieId", validate="many_to_one")
    summary["orphan_ratings"] = len(ratings) - len(joined)
    summary.update(clean_ratings=len(joined), catalog_movies=len(movies),
                   rated_movies=joined.movieId.nunique(), users=joined.userId.nunique())
    if joined.empty:
        raise ValueError("No usable ratings")
    return movies, joined, summary


def movie_stats(ratings: pd.DataFrame) -> pd.DataFrame:
    return ratings.groupby(["movieId", "title", "genres"], as_index=False).agg(
        rating_count=("rating", "size"), average_rating=("rating", "mean"))


def write_prepared() -> tuple[pd.DataFrame, pd.DataFrame]:
    movies, ratings, summary = prepare()
    METRICS.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(DATA / "cleaned_movie_ratings.csv", index=False)
    (METRICS / "data_quality.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return movies, ratings


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        try:
            download()
        except URLError as error:
            parser.exit(1, f"Could not download MovieLens: {error.reason}\n"
                        f"Download {URL} and extract the files into {DATA}.\n")
    write_prepared()
