"""Build charts, evaluate on held-out data and persist the serving model."""
import json

import pandas as pd

from .config import METRICS, OUTPUTS
from .eda import evaluation_charts, generate
from .evaluation import evaluate
from .preprocessing import write_prepared
from .recommender import Recommender


def main() -> None:
    movies, ratings = write_prepared()
    metrics = evaluate(movies, ratings)
    (METRICS / "evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    evaluation_charts(metrics)
    model = Recommender.fit(movies, ratings, metrics["selected_k"])
    model.save()
    generate(movies, ratings, model)
    users = [model.users[0], model.users[len(model.users) // 2], model.users[-1], model.users[-1] + 1]
    examples = [model.recommend_movies(user, k=model.default_k).assign(userId=user) for user in users]
    pd.concat(examples, ignore_index=True).to_csv(OUTPUTS / "recommendation_examples.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
