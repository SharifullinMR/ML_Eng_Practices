"""run в GitLab MLflow и регистрация версии модели в Model registry"""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag
from mlflow.exceptions import MlflowException

MODEL_PATH = Path("artifacts/model.pkl")
TRAIN_METRICS_PATH = Path("artifacts/metrics.json")
EVAL_PATH = Path("reports/eval.json")
PARAMS_PATH = Path("params.yaml")

DATA_SOURCE = "https://archive.ics.uci.edu/dataset/186/wine+quality"
WINE_KIND = {1: "красное вино", 2: "белое вино"}

EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "wine-quality-ci")
MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "wine-quality")
MODEL_VERSION = os.environ.get("MLFLOW_MODEL_VERSION", "0.1.0")
MODEL_DESCRIPTION = (
    "Качество вина (quality >= 6) по признакам. "
    "Модель обучается пайплайном DVC и регистрируется CI от smoke-train."
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_params(params: dict) -> dict:
    return {
        f"{section}.{key}": value
        for section, options in params.items()
        for key, value in options.items()
    }


def git_commit() -> str:
    if os.getenv("CI_COMMIT_SHA"):
        return os.environ["CI_COMMIT_SHA"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"


def run_tags(params: dict, train_report: dict) -> dict[str, str]:
    tags = {
        "data_version": f"data-v{params['data']['version']}",
        "model": train_report["model"],
        "git_commit": git_commit(),
    }
    for name in ("CI_PIPELINE_URL", "CI_JOB_URL"):
        if os.getenv(name):
            tags[name] = os.environ[name]
    return tags


def dataset_description(params: dict, train_report: dict) -> str:
    version = params["data"]["version"]
    n_rows = train_report["n_train"] + train_report["n_test"]
    return (
        f"Датасет: Wine Quality ({WINE_KIND[version]}), версия данных data-v{version}, "
        f"источник {DATA_SOURCE}. "
        f"{n_rows} строк, 11 числовых признаков (показатели вина), "
        f"target = quality >= 6. "
        f"Разбиение train/test: {train_report['n_train']}/{train_report['n_test']} "
        f"(test_size={params['prepare']['test_size']}, stratify по target, "
        f"random_state={params['prepare']['random_state']}). "
        f"Модель: StandardScaler + {train_report['model']} "
        f"(max_iter={train_report['max_iter']}, random_state={train_report['random_state']})."
    )


def log_experiment_run(params: dict, train_report: dict, eval_report: dict) -> str:
    """ран в GitLab"""
    mlflow.set_experiment(EXPERIMENT_NAME)
    job_id = os.getenv("CI_JOB_ID", "")
    with mlflow.start_run(run_name="smoke-train" + (f" {job_id}" if job_id else "")) as run:
        mlflow.log_params(flatten_params(params))
        mlflow.log_metrics(eval_report["metrics"])
        mlflow.set_tags(run_tags(params, train_report))
        if os.getenv("GITLAB_CI"):
            mlflow.set_tag("gitlab.CI_JOB_ID", job_id)
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(EVAL_PATH))
        mlflow.log_artifact(str(TRAIN_METRICS_PATH))
    return run.info.run_id


def register_model_version(
    params: dict, train_report: dict, eval_report: dict, experiment_run_id: str
) -> str:
    client = MlflowClient()
    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException:
        client.create_registered_model(MODEL_NAME, description=MODEL_DESCRIPTION)

    try:
        client.get_model_version(MODEL_NAME, MODEL_VERSION)
    except MlflowException:
        client.create_model_version(
            MODEL_NAME,
            source=f"runs:/{experiment_run_id}",
            description=dataset_description(params, train_report),
            tags={"gitlab.version": MODEL_VERSION},
        )
    else:
        print(f"Model {MODEL_NAME}/{MODEL_VERSION} is already registered, skipping")
        return ""

    run_id = client.get_model_version(MODEL_NAME, MODEL_VERSION).run_id
    now = int(time.time() * 1000)
    client.log_batch(
        run_id,
        metrics=[Metric(key, value, now, 0) for key, value in eval_report["metrics"].items()],
        params=[Param(key, str(value)) for key, value in flatten_params(params).items()],
        tags=[RunTag(key, value) for key, value in run_tags(params, train_report).items()],
    )
    client.log_artifact(run_id, str(MODEL_PATH), artifact_path="")
    if os.getenv("GITLAB_CI"):
        client.set_tag(run_id, "gitlab.CI_JOB_ID", os.getenv("CI_JOB_ID"))
    return run_id


def main() -> None:
    missing = [
        name for name in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_TOKEN") if not os.getenv(name)
    ]
    if missing:
        raise SystemExit(f"Environment variables are not set: {', '.join(missing)}")

    with open(PARAMS_PATH, encoding="utf-8") as f:
        params = yaml.safe_load(f)
    train_report = read_json(TRAIN_METRICS_PATH)
    eval_report = read_json(EVAL_PATH)
    model_md5 = hashlib.md5(MODEL_PATH.read_bytes(), usedforsecurity=False).hexdigest()
    if eval_report["model_md5"] != model_md5:
        raise SystemExit(
            "reports/eval.json was computed for another model.pkl, run dvc repro first"
        )

    run_id = log_experiment_run(params, train_report, eval_report)
    print(f"Experiment '{EXPERIMENT_NAME}' run: {run_id}")
    version_run_id = register_model_version(params, train_report, eval_report, run_id)
    print(
        f"Model registry: {MODEL_NAME}/{MODEL_VERSION}, version run: {version_run_id or 'exists'}"
    )


if __name__ == "__main__":
    main()
