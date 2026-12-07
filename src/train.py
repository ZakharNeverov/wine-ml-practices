import argparse
import pickle
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from src.model import MODEL, fit
from src.timing import TimeLogger


def train() -> None:
    with TimeLogger("train"):
        params = yaml.safe_load(Path("params.yaml").read_text())["model"]
        with TimeLogger("load_train"):
            parts = [
                pd.read_csv(f"data/prepared/{name}.csv")
                for name in ("train", "valid")
            ]
            data = pd.concat(parts, ignore_index=True)
        model = fit(data, **params)
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        MODEL.write_bytes(pickle.dumps(model))
        print(f"{MODEL}: {len(data)} train rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-only", action="store_true")
    if parser.parse_args().fit_only:
        train()
    else:
        with TimeLogger("pipeline"):
            subprocess.run(["dvc", "repro", "evaluate"], check=True)
