from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.timing import TimeLogger

MODEL = Path("artifacts/model.pkl")


def fit(train: pd.DataFrame, neighbors: int, scale: bool) -> Pipeline:
    with TimeLogger("fit"):
        if type(neighbors) is not int or not 1 <= neighbors <= len(train):
            raise ValueError(f"neighbors must be between 1 and {len(train)}")
        if not isinstance(scale, bool):
            raise ValueError("scale must be true or false")
        model = Pipeline(
            [
                ("scale", StandardScaler() if scale else "passthrough"),
                ("knn", KNeighborsClassifier(n_neighbors=neighbors)),
            ]
        )
        return model.fit(train.drop(columns="cultivar"), train["cultivar"])


def scores(model: Pipeline, data: pd.DataFrame) -> dict[str, float]:
    with TimeLogger("score"):
        predicted = model.predict(data.drop(columns="cultivar"))
        actual = data["cultivar"]
        return {
            "accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, average="macro"),
        }
