import json
import pickle

import pandas as pd

from src.model import MODEL, scores
from src.timing import TimeLogger


def main() -> None:
    with TimeLogger("evaluate"):
        model = pickle.loads(MODEL.read_bytes())
        test = pd.read_csv("data/prepared/test.csv")
        result = scores(model, test)
        payload = json.dumps(result, indent=2)
        MODEL.with_name("metrics.json").write_text(payload + "\n")
        print(payload)


if __name__ == "__main__":
    main()
