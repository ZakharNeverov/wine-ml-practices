import pandas as pd

from src.model import fit, scores
from src.prepare import PREPARED
from src.timing import TimeLogger


def main() -> None:
    train = pd.read_csv(PREPARED / "train.csv")
    valid = pd.read_csv(PREPARED / "valid.csv")
    trials = pd.read_csv("artifacts/ray/trials.csv")
    with TimeLogger("sequential"):
        results = [
            scores(fit(train, row.neighbors, row.scale), valid)
            for row in trials.itertuples()
        ]
    pd.testing.assert_frame_equal(
        pd.DataFrame(results), trials[["accuracy", "macro_f1"]]
    )
    print("Scores match")


if __name__ == "__main__":
    main()
