# Movie Recommendation System
## Personalized Movie Recommendation System

Ganesh Kamath J · Cognevance Technologies · Level 1 AI and ML Internship

### Abstract

Movie Recommendation System suggests unseen movies based on preferences expressed by similar MovieLens users. The project validates 100,836 ratings, explores catalog and viewer activity, evaluates a user-based collaborative filter against movie means, and serves recommendations in Streamlit. The validation-selected model achieved a test RMSE of 0.9197 across the 49.34% of held-out ratings it could predict.

### Introduction and objectives

A large catalog makes it difficult to decide what to watch next. Movie Recommendation System ranks titles using historical ratings, supplies popularity-based suggestions without a user history, and exposes charts and evaluation results through a local app. The internship objectives span data acquisition, cleaning, exploratory analysis, collaborative filtering, results for multiple users, and reproducible reporting.

### Dataset and preparation

MovieLens Latest Small contains 9,742 catalog movies and ratings from 610 anonymous viewers between 1996 and 2018. The model uses `movies.csv` for titles and genres and `ratings.csv` for user IDs, movie IDs, ratings, and timestamps. Tags and links are available from GroupLens. They are outside the model inputs.

The pipeline verifies required columns and positive integer identifiers, reports missing inputs, checks half-star values from 0.5 through 5.0, parses timestamps as UTC, and retains the newest valid rating for each user/movie pair. It detects conflicting catalog IDs, counts ratings with no matching movie, and validates the many-to-one join. The observed inputs contained zero invalid movie or rating rows, duplicate movie or rating keys, or orphan ratings. The merged output retained all 100,836 ratings across 9,724 rated movies.

### Method and implementation

The matrix has one row per user and one column per catalog movie. A missing rating stays as NaN. Only the vectors used to compute similarity are filled with zero. For users u and v, cosine similarity is the inner product of their vectors divided by the product of their Euclidean norms. For each user, the model chooses the top k other users with positive similarity. Movie i receives a prediction when at least three of those neighbours rated it.

```text
s(u,v) = dot(x_u, x_v) / (norm(x_u) * norm(x_v))
score(u,i) = sum(s(u,v) * rating(v,i)) / sum(s(u,v))
```

The sums include only selected neighbours who rated movie i. Scores are sorted by predicted stars, then by supporting neighbour count and movie ID. Already-rated movies are excluded. New viewers receive titles ranked by rating count with community means displayed as context. The full-data serving model uses compressed NumPy arrays containing stable IDs, metadata, ratings, similarity, and the selected k. Streamlit caches the model and serves six views.

### Exploratory analysis

- The average score was 3.50 stars, and 4.0 was the most frequent score.
- Forrest Gump (1994) had the most ratings, at 329. The Shawshank Redemption (1994) led on mean score among titles with at least 50 ratings.
- Drama was the largest catalog genre, with 4,361 movies. Multi-genre titles contribute to every listed genre in both genre charts.
- The median viewer rated 70.5 movies. The catalog-wide user–movie matrix was 98.30% sparse.
- The yearly activity chart covers 1996–2018. It reflects MovieLens activity in this historical sample. The similarity heatmap shows the first 30 user IDs and uses a common scale from zero to one.

### Evaluation protocol

A seeded per-user shuffle (seed 42) reserved about one fifth of each viewer’s ratings for validation and one fifth for test, while retaining at least 10 training interactions. The split contained 60,956 training interactions, 19,940 validation interactions and 19,940 test interactions. Candidate movies are the whole unseen catalog. Collaborative filtering scores candidates with three supporting neighbours. The baseline assigns each movie its mean training rating where available and breaks ties by rating count and movie ID. An unseen title with no training support receives no baseline score.

The validation search tried k values 5, 10, 20, 30 and 50. It maximized macro Recall@10, then preferred greater prediction coverage and smaller k for ties. After selecting k, we refit on training plus validation and used test interactions only for scoring. The app's model was fitted separately on all available ratings after evaluation.

MAE averages absolute rating errors. RMSE is the square root of mean squared errors. Both omit unscored ratings, whose effect is captured in coverage, the share of held-out ratings receiving a prediction. For ranking, held-out scores of at least 4 stars are relevant. Precision@10 divides relevant hits by ten, including short lists. Recall@10 divides hits by all relevant held-out movies for that viewer, including unscored relevant movies. Both are averaged over viewers with a relevant held-out rating. Unobserved items get no relevance credit, although some might be good recommendations.

### Results

| Validation neighbours | RMSE | Coverage | Recall@10 |
| ---: | ---: | ---: | ---: |
| 5 | 0.9128 | 11.43% | 8.05% |
| 10 | 0.9294 | 33.12% | 11.77% |
| 20 | 0.9340 | 54.18% | 7.89% |
| 30 | 0.9423 | 63.82% | 5.36% |
| 50 | 0.9460 | 73.16% | 3.18% |

| Test model | MAE | RMSE | Coverage | Precision@10 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Collaborative filtering | 0.7157 | 0.9197 | 49.34% | 11.62% | 14.08% |
| Movie mean | 0.7448 | 0.9617 | 95.99% | 0.0334% | 0.0048% |

Collaborative filtering ranked relevant titles higher by both measured ranking metrics in this split. The rating errors cover different subsets: 9,839 test ratings for collaborative filtering and 19,140 for movie mean. The difference in error therefore cannot establish better accuracy on a shared set. The baseline can rank extremely high averages from very few ratings near the top, which is one reason to compare a shrunk mean in future work. Example outputs were generated for three known users and a new viewer.

### Limitations and conclusion

Sparse overlap limits neighbour-based coverage. Zero-filled cosine mixes taste similarity with which movies users happened to rate. A random per-user split does not simulate recommending only from past interactions, and historical dataset performance cannot establish live user satisfaction. Possible improvements include a chronological split, overlap-aware similarity, regularized means, and a content-based component for films with little rating history.

The project delivers a reproducible path from MovieLens files through validation, exploration, held-out evaluation, and deployment in a local Streamlit interface. It demonstrates a measurable tradeoff between personalized ranking and prediction coverage.

### References

- GroupLens Research, University of Minnesota. [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/).
- Harper, F. M., and Konstan, J. A. (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19.
- Cognevance Technologies. Artificial Intelligence & Machine Learning internship project brief, Level 1.
