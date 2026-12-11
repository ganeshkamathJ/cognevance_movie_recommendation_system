import unittest

from streamlit.testing.v1 import AppTest

from src.config import METRICS, MODEL, ROOT


@unittest.skipUnless(MODEL.is_file() and (METRICS / "evaluation.json").is_file(),
                     "Run python -m src.train to build app fixtures")
class AppSmokeTests(unittest.TestCase):
    def test_navigation_and_recommendations(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(app.title[0].value, "Find your next movie")
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe), 0)
        app.selectbox[0].set_value(2571).run()
        self.assertFalse(app.exception)
        self.assertIn("Matrix", app.subheader[-1].value)
        self.assertEqual(len(app.dataframe[0].value), 8)
        self.assertTrue(app.dataframe[0].value.Movie.str.contains("Blade Runner").any())
        app.selectbox[0].set_value(1).run()
        self.assertFalse(app.exception)
        self.assertIn("Toy Story", app.subheader[-1].value)
        self.assertFalse(app.dataframe[0].value.Movie.eq("Toy Story (1995)").any())
        for page in app.sidebar.radio[0].options[1:]:
            with self.subTest(page=page):
                app.sidebar.radio[0].set_value(page).run()
                self.assertFalse(app.exception)
                if page == "Personalized Recommendations":
                    for user in (1, 305, 610, 0):
                        app.selectbox[0].set_value(user)
                        app.button[0].click().run()
                        self.assertFalse(app.exception)
                        self.assertEqual(len(app.dataframe), 1)
                        self.assertGreater(len(app.dataframe[0].value), 0)
                elif page == "Popular Movies":
                    app.selectbox[0].set_value("Drama")
                    app.selectbox[1].set_value("Highest average rating").run()
                    self.assertTrue(app.dataframe[0].value.Genres.str.contains("Drama").all())
                elif page == "Model Performance":
                    self.assertEqual(len(app.dataframe), 2)
