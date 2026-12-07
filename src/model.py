import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.timing import TimeLogger


def fit(train: pd.DataFrame, neighbors: int, scale: bool) -> Pipeline:
    with TimeLogger("fit"):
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
