import os
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import ray
from fastapi import Body, FastAPI
from pydantic import FiniteFloat
from ray import serve, tune
from sklearn.pipeline import Pipeline

from src.model import fit, scores
from src.prepare import FEATURES, PREPARED
from src.timing import TimeLogger

OUTPUT = Path("artifacts/ray")
app = FastAPI(title="Wine")
Sample = Annotated[
    list[FiniteFloat], Body(min_length=len(FEATURES), max_length=len(FEATURES))
]


def trial(config: dict, train: pd.DataFrame, valid: pd.DataFrame) -> None:
    model = fit(train, **config)
    tune.report(scores(model, valid))


def search(train: pd.DataFrame, valid: pd.DataFrame) -> dict:
    tuner = tune.Tuner(
        tune.with_parameters(trial, train=train, valid=valid),
        param_space={
            "neighbors": tune.grid_search([3, 5, 11]),
            "scale": tune.grid_search([False, True]),
        },
        tune_config=tune.TuneConfig(
            metric="macro_f1", mode="max", max_concurrent_trials=2
        ),
        run_config=tune.RunConfig(
            storage_path=str(OUTPUT.resolve()), verbose=0
        ),
    )
    with TimeLogger("tune"):
        results = tuner.fit()
    if results.errors:
        raise results.errors[0]
    table = pd.DataFrame(
        [
            {
                **result.config,
                "pid": result.metrics["pid"],
                "accuracy": result.metrics["accuracy"],
                "macro_f1": result.metrics["macro_f1"],
            }
            for result in results
        ]
    ).sort_values(["scale", "neighbors"])
    table.to_csv(OUTPUT / "trials.csv", index=False)
    print(table.round(4).to_string(index=False))
    return results.get_best_result().config


@serve.deployment
@serve.ingress(app)
class Wine:
    def __init__(self, model: Pipeline):
        self.model = model

    @app.post("/predict")
    def predict(self, sample: Sample) -> dict[str, int]:
        row = pd.DataFrame([sample], columns=FEATURES)
        return {"cultivar": int(self.model.predict(row)[0])}


def main() -> None:
    train = pd.read_csv(PREPARED / "train.csv")
    valid = pd.read_csv(PREPARED / "valid.csv")
    if sys.platform == "darwin":
        preload = Path(__file__).with_name("ray_macos")
        paths = [str(preload), os.getenv("PYTHONPATH")]
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    os.environ["TUNE_DISABLE_SIGINT_HANDLER"] = "1"
    ray.init(
        address="local",
        num_cpus=2,
        object_store_memory=100 * 1024**2,
        include_dashboard=True,
        dashboard_host="127.0.0.1",
        dashboard_port=8265,
        log_to_driver=False,
    )
    try:
        best = search(train, valid)
        print("Best:", best)
        model = fit(pd.concat([train, valid]), **best)
        test = pd.read_csv(PREPARED / "test.csv")
        print("Test:", scores(model, test))
        test[FEATURES].iloc[0].to_json(OUTPUT / "sample.json", orient="values")
        serve.run(Wine.bind(model), name="wine", blocking=True)
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
