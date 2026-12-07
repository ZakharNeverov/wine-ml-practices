import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from src.model import fit, scores
from src.prepare import PREPARED
from src.timing import TimeLogger

VARIANTS = [
    ("raw-5", 5, False),
    ("scaled-5", 5, True),
    ("scaled-11", 11, True),
]


def data_tags() -> dict[str, str]:
    with TimeLogger("verify_data"):
        tag = "data-v2"
        tagged = subprocess.check_output(["git", "show", f"{tag}:dvc.lock"])
        current = yaml.safe_load(Path("dvc.lock").read_text())
        output = current["stages"]["prepare"]["outs"][0]["md5"]
        expected = yaml.safe_load(tagged)["stages"]["prepare"]["outs"][0]
        status = subprocess.check_output(
            ["dvc", "status", "prepare", "--json"]
        )
        if expected["md5"] != output or json.loads(status):
            raise ValueError("Restore data-v2 with dvc repro prepare")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"])
        return {
            "data_version": tag,
            "data_hash": output,
            "git_commit": commit.decode().strip(),
        }


def main() -> None:
    with TimeLogger("experiments"):
        tags = data_tags()
        train = pd.read_csv(PREPARED / "train.csv")
        valid = pd.read_csv(PREPARED / "valid.csv")
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("Wine")
        for name, neighbors, scale in VARIANTS:
            with mlflow.start_run(run_name=name, tags=tags):
                mlflow.log_params({"neighbors": neighbors, "scale": scale})
                model = fit(train, neighbors, scale)
                result = scores(model, valid)
                mlflow.log_metrics(result)
                with TimeLogger("log_model"), TemporaryDirectory() as tmp:
                    path = Path(tmp) / "model"
                    mlflow.sklearn.save_model(
                        model,
                        str(path),
                        serialization_format="pickle",
                        pip_requirements=[
                            f"scikit-learn=={version('scikit-learn')}",
                            f"pandas=={version('pandas')}",
                        ],
                    )
                    mlflow.log_artifacts(str(path), artifact_path="model")
                print(f"{name}: macro_f1={result['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
