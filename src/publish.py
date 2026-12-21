import json
import os
import pickle
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import RestException

from src.experiments import save_model
from src.model import MODEL
from src.timing import TimeLogger

NAME = "wine-knn"
VERSION = "0.1.0"


def registry_run(client: MlflowClient) -> str:
    with TimeLogger("registry"):
        try:
            return client.get_model_version(NAME, VERSION).run_id
        except RestException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
        models = client.search_registered_models()
        if not any(model.name == NAME for model in models):
            client.create_registered_model(NAME)
        version = client.create_model_version(
            NAME,
            source="",
            tags={"gitlab.version": VERSION},
            description=(
                "UCI Wine, 178 образцов, 13 признаков, 3 сорта. "
                "Обучение на 142 винах, оценка на 36. "
                "https://doi.org/10.24432/C5PC7J"
            ),
            await_creation_for=0,
        )
        return version.run_id


def log_result(client: MlflowClient, run_id: str, folder: Path) -> None:
    with TimeLogger("log_result"):
        params = yaml.safe_load(Path("params.yaml").read_text())
        metrics = json.loads((folder / "metrics.json").read_text())
        for key, value in (params["model"] | params["prepare"]).items():
            client.log_param(run_id, key, value)
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        client.set_tag(run_id, "gitlab.CI_JOB_ID", os.environ["CI_JOB_ID"])
        client.set_tag(run_id, "git_commit", os.environ["CI_COMMIT_SHA"])
        client.set_tag(run_id, "pipeline", os.environ["CI_PIPELINE_URL"])
        client.log_artifacts(run_id, str(folder))


def main() -> None:
    with TimeLogger("publish"), TemporaryDirectory() as tmp:
        if not all(
            os.getenv(key)
            for key in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_TOKEN")
        ):
            raise RuntimeError("Missing MLflow credentials")
        client = MlflowClient()
        folder = Path(tmp) / "model"
        save_model(pickle.loads(MODEL.read_bytes()), folder)
        copyfile(MODEL.with_name("metrics.json"), folder / "metrics.json")
        copyfile("data/README.md", folder / "dataset.md")
        mlflow.set_experiment("Wine")
        with mlflow.start_run(
            run_name=f"smoke-{os.environ['CI_JOB_ID']}"
        ) as run:
            log_result(client, run.info.run_id, folder)
            version_id = registry_run(client)
            if "source_run" not in client.get_run(version_id).data.tags:
                log_result(client, version_id, folder)
                client.set_tag(version_id, "source_run", run.info.run_id)
        print(f"{NAME} {VERSION}")


if __name__ == "__main__":
    main()
