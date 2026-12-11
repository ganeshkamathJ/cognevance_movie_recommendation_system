# Submission checklist

| Cognevance Level 1 requirement | Verification evidence |
| --- | --- |
| Collect a Kaggle or MovieLens ratings dataset | GroupLens MovieLens Latest Small CSVs present locally. [Acquisition and attribution](../README.md#data-and-results) |
| Clean and preprocess using Python | [Preprocessing module](../src/preprocessing.py) and [quality summary](../outputs/metrics/data_quality.json). 100,836 ratings retained. |
| Analyze ratings and movie categories | [EDA summary](../outputs/metrics/eda_summary.json) and [genre distribution](../outputs/charts/genre_distribution.png) |
| Implement collaborative filtering | [Recommender](../src/recommender.py), local model artifact under `models/`, [unit tests](../tests/test_project.py) |
| Display recommendations for different users | [App](../app.py), generated local CSV `outputs/recommendation_examples.csv`, and verified app smoke test for users 1, 305, 610 and a new viewer |
| Visualize popular movies and trends | [Most rated](../outputs/charts/popular_movies.png), [yearly activity](../outputs/charts/rating_trends.png) and seven additional EDA charts |
| Explain workflow and outputs in a short report | [Project report](../reports/PROJECT_REPORT.md) and [PDF](../reports/PROJECT_REPORT.pdf) |

## Submission package

- The repository includes source, README, evaluation results, reports, model build instructions, and charts.
- The MovieLens data and trained serving arrays are kept local. The internship PDF requests uploads of both. If including them in the repository, distribute under the original GroupLens conditions with attribution, or confirm that reproducible acquisition and training satisfy the submission requirement.
- Planned repository name is `cognevance_movie_recommendation`. A live repository URL becomes available after publishing.
- After publication, submit the live repository link to `support@cognevance.online` together with your experience, review, and suggestions. Publishing and sending the submission are pending authorization.
