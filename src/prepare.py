from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.get_data import RAW
from src.timing import TimeLogger

PREPARED = Path("data/prepared")
FEATURES = (
    "alcohol malic_acid ash alcalinity magnesium total_phenols flavanoids "
    "nonflavanoid_phenols proanthocyanins color_intensity hue od280_od315 "
    "proline"
).split()


def main() -> None:
    with TimeLogger("prepare"):
        params = yaml.safe_load(Path("params.yaml").read_text())["prepare"]
        count = params["features"]
        if not 1 <= count <= len(FEATURES):
            raise ValueError("Invalid feature count")
        data = pd.read_csv(RAW, names=["cultivar", *FEATURES])
        data = data.loc[:, ["cultivar", *FEATURES[:count]]]
        with TimeLogger("split"):
            split = {"random_state": params["seed"]}
            rest, test = train_test_split(
                data, test_size=0.2, stratify=data.cultivar, **split
            )
            train, valid = train_test_split(
                rest, test_size=0.25, stratify=rest.cultivar, **split
            )
        PREPARED.mkdir(parents=True, exist_ok=True)
        for name, part in (("train", train), ("valid", valid), ("test", test)):
            part.to_csv(PREPARED / f"{name}.csv", index=False)
            print(f"{name}: {len(part)} rows, {count} features")


if __name__ == "__main__":
    main()
