import json
from urllib.request import Request, urlopen

import pandas as pd

from src.prepare import FEATURES, PREPARED

URL = "http://127.0.0.1:8000/predict"


def predict(row: list[float]) -> int:
    request = Request(
        URL,
        data=json.dumps(row).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=5) as response:
        return json.load(response)["cultivar"]


def main() -> None:
    test = pd.read_csv(PREPARED / "test.csv")
    predictions = [predict(row) for row in test[FEATURES].values.tolist()]
    actual = test["cultivar"]
    print(pd.crosstab(actual, pd.Series(predictions, name="predicted")))
    print(f"Correct: {sum(actual == predictions)}/{len(test)}")


if __name__ == "__main__":
    main()
