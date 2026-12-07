import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from src.get_data import RAW
from src.timing import TimeLogger

ARTIFACTS = Path("artifacts")


def main() -> None:
    with TimeLogger("train"):
        data = pd.read_csv(RAW, header=None)
        train, test = train_test_split(
            data, test_size=0.2, random_state=42, stratify=data[0]
        )
        with TimeLogger("fit"):
            model = KNeighborsClassifier(n_neighbors=5)
            model.fit(train.iloc[:, 1:], train[0])
        with TimeLogger("evaluate"):
            predicted = model.predict(test.iloc[:, 1:])
            scores = {
                "accuracy": accuracy_score(test[0], predicted),
                "macro_f1": f1_score(test[0], predicted, average="macro"),
            }
        ARTIFACTS.mkdir(exist_ok=True)
        (ARTIFACTS / "model.pkl").write_bytes(pickle.dumps(model))
        metrics = json.dumps(scores, indent=2)
        (ARTIFACTS / "metrics.json").write_text(metrics + "\n")
        print(metrics)


if __name__ == "__main__":
    main()
