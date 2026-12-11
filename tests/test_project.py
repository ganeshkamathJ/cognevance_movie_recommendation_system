import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.evaluation import measure, split_ratings
from src.preprocessing import FILES, URL, download, prepare
from src.recommender import Recommender


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.movies = pd.DataFrame({"movieId": [1, 2, 3, 4],
                                    "title": ["A", "B", "C", "D"], "genres": ["Drama"] * 4})
        self.ratings = pd.DataFrame([(1, 1, 5), (2, 1, 5), (2, 2, 4),
                                     (3, 1, 5), (3, 2, 2), (3, 3, 4)],
                                    columns=["userId", "movieId", "rating"])
        self.model = Recommender.fit(self.movies, self.ratings)

    def test_loading_and_preprocessing(self):
        self.assertEqual(prepare()[2]["clean_ratings"], 100836)

    def test_download_extracts_expected_files_and_preserves_existing_data(self):
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            for name in FILES:
                archive.writestr(f"ml-latest-small/{name}", name)
            archive.writestr("ml-latest-small/extra.txt", "unused")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "README.txt").write_text("existing", encoding="utf-8")
            with patch("src.preprocessing.urlopen", return_value=BytesIO(buffer.getvalue())) as request:
                download(path)
                download(path)
            request.assert_called_once_with(URL, timeout=60)
            self.assertEqual({file.name for file in path.iterdir()}, set(FILES))
            self.assertEqual((path / "README.txt").read_text(encoding="utf-8"), "existing")
            self.assertEqual((path / "movies.csv").read_text(encoding="utf-8"), "movies.csv")

    def test_bad_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.movies.drop(columns="genres").to_csv(path / "movies.csv", index=False)
            self.ratings.to_csv(path / "ratings.csv", index=False)
            with self.assertRaisesRegex(ValueError, "genres"):
                prepare(path)

    def test_duplicate_invalid_and_orphan_handling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            pd.concat([self.movies, self.movies.iloc[:1]]).to_csv(path / "movies.csv", index=False)
            pd.DataFrame([(1, 1, 3, 10), (1, 1, 5, 20), (1, 2, 7, 20), (1, 999, 3, 20)],
                         columns=["userId", "movieId", "rating", "timestamp"]).to_csv(path / "ratings.csv", index=False)
            _, clean, summary = prepare(path)
            self.assertEqual(clean.rating.tolist(), [5])
            self.assertEqual(str(clean.timestamp.dt.tz), "UTC")
            self.assertEqual([summary[key] for key in
                              ("duplicate_movies", "duplicate_ratings", "invalid_ratings", "orphan_ratings")],
                             [1, 1, 1, 1])

    def test_cosine_and_missing_ratings(self):
        self.assertAlmostEqual(self.model.similarity[0, 1], 5 / np.sqrt(41), places=6)
        self.assertTrue(np.isnan(self.model.ratings[0, 1]))

    def test_weighted_prediction_and_min_support(self):
        a, b = 5 / np.sqrt(41), 5 / np.sqrt(45)
        result = self.model.recommend_movies(1, k=2, min_support=2)
        self.assertEqual(result.movieId.tolist(), [2])
        self.assertAlmostEqual(result.predicted_rating.iloc[0], (4*a+2*b)/(a+b), places=6)
        self.assertEqual(result.neighbour_support.iloc[0], 2)
        self.assertTrue(self.model.recommend_movies(1, k=1, min_support=2).empty)

    def test_top_n_and_rated_exclusion(self):
        result = self.model.recommend_movies(1, top_n=1, min_support=1)
        self.assertEqual(len(result), 1)
        self.assertNotIn(1, result.movieId.tolist())

    def test_unknown_user(self):
        result = self.model.recommend_movies(999)
        self.assertEqual(result.movieId.tolist(), [1, 2, 3])
        self.assertTrue(result.method.eq("Popularity").all())
        self.assertTrue(result.neighbour_support.eq(0).all())

    def test_similar_movies_uses_genres_and_excludes_the_selected_movie(self):
        movies = self.movies.assign(genres=["Drama|Romance", "Drama", "Action", "Drama|Romance"])
        model = Recommender.fit(movies, self.ratings)
        results = model.similar_movies(1, top_n=2)
        self.assertEqual(results.movieId.tolist(), [4, 2])
        self.assertEqual(results.shared_genres.tolist(), ["Drama, Romance", "Drama"])
        self.assertEqual(results.shared_viewers.tolist(), [0, 2])
        with self.assertRaisesRegex(ValueError, "catalog"):
            model.similar_movies(999)

    def test_invalid_parameters(self):
        for values in [(0,), (True,), (1, 0), (1, 1, 1.5), (1, 1, 1, -1)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.model.recommend_movies(*values)

    def test_split_and_training_only_inputs(self):
        movies = pd.DataFrame({"movieId": range(1, 22), "title": list("ABCDEFGHIJKLMNOPQRSTU"),
                               "genres": "Drama"})
        ratings = pd.DataFrame([(user, movie, 4.0) for user in (1, 2, 3) for movie in range(1, 22)],
                               columns=self.ratings.columns)
        train, validation, test = split_ratings(ratings)
        keys = [set(zip(part.userId, part.movieId)) for part in (train, validation, test)]
        self.assertEqual(len(set.union(*keys)), len(ratings))
        self.assertFalse(keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
        self.assertGreaterEqual(train.groupby("userId").size().min(), 10)
        model = Recommender.fit(movies, train)
        movie_rows = pd.Index(model.movies.movieId)
        for user, movie in keys[1] | keys[2]:
            self.assertTrue(np.isnan(model.ratings[model.user_rows[user], movie_rows.get_loc(movie)]))
        changed = validation.assign(rating=0.5)
        before = model.similarity.copy()
        measure(model, changed, 2)
        np.testing.assert_array_equal(model.similarity, before)

    def test_artifact_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            self.model.save(path)
            restored = Recommender.load(path)
            pd.testing.assert_frame_equal(restored.recommend_movies(1, min_support=1),
                                          self.model.recommend_movies(1, min_support=1))


if __name__ == "__main__":
    unittest.main()
