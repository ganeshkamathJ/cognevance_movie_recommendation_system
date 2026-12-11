# Movie Recommendation Engine

A Streamlit app that recommends movies from MovieLens ratings. This project was created for the Cognevance Technologies Level 1 AI and ML internship.

- **Find similar movies.** Choose a title to see movies with overlapping genres and similar ratings.
- **Personalized recommendations.** Choose a MovieLens user to get unwatched suggestions from similar viewers. The app also shows popular titles for new viewers.
- **Explore the data.** Filter popular movies by genre, see rating trends, and compare the recommender with a movie-mean baseline.

## Run on Windows

Open PowerShell in this folder. Use Python 3.13.

```powershell
py -3.13 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m src.preprocessing --download
.\venv\Scripts\python.exe -m src.train
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). If the dataset download fails, extract the four CSVs and `README.txt` from the [official MovieLens archive](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) into `data/`, then run training. To run the tests after training:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Data and results

GroupLens MovieLens Latest Small contains 100,836 ratings from 610 users and a catalog of 9,742 movies. The build creates the cleaned ratings and trained model locally. [Dataset and attribution](https://grouplens.org/datasets/movielens/latest/) · [Harper and Konstan (2015)](https://doi.org/10.1145/2827872)

| Held-out test model | MAE | RMSE | Coverage | Precision@10 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Collaborative filtering | 0.7157 | 0.9197 | 49.34% | 11.62% | 14.08% |
| Movie-mean baseline | 0.7448 | 0.9617 | 95.99% | 0.0334% | 0.0048% |

Validation selected 10 neighbours. Rating errors use the ratings each model could score. The [project report](reports/PROJECT_REPORT.pdf) explains the evaluation and its limitations.

## Project files

- `app.py` is the Streamlit entry point.
- `src/` contains data preparation, recommendation, evaluation, and chart generation.
- `notebooks/` contains preprocessing, exploratory analysis, and the [recommendation model walkthrough](notebooks/03_recommendation_model.ipynb). Install `jupyter` and `seaborn` in the project environment to run them.
- `outputs/` contains charts and evaluation results.
- `tests/` contains unit tests and a Streamlit smoke test.
- `reports/` contains the project report.

Ganesh Kamath J
