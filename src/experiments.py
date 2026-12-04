"""Сравнение baseline и двух изменений модели,
каждый run пишется в локальный MLflow."""

import hashlib
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "wine-quality-hw3"
TRAIN_PATH = Path("data/prepared/train.csv")
TEST_PATH = Path("data/prepared/test.csv")
PARAMS_PATH = Path("params.yaml")
RANDOM_STATE = 42
THRESHOLD = 0.5

# params каждой модельки/эксперимента попадают в MLflow как параметры run
EXPERIMENTS = [
    {
        "name": "baseline_logreg",
        "description": "Baseline: StandardScaler + LogisticRegression (модель из ДЗ-1 и ДЗ-2)",
        "params": {"model_type": "logistic_regression", "C": 1.0, "max_iter": 1000},
    },
    {
        "name": "random_forest",
        "description": "Изменение 1: Используется Случайный Лес",
        "params": {"model_type": "random_forest", "n_estimators": 200},
    },
    {
        "name": "gradient_boosting",
        "description": "Изменение 2: Используется бустинг",
        "params": {
            "model_type": "gradient_boosting",
            "n_estimators": 200,
            "learning_rate": 0.1,
            "max_depth": 3,
        },
    },
]


def load_data_version() -> str:
    """Версия данных по params.yaml"""
    with open(PARAMS_PATH, encoding="utf-8") as f:
        version = yaml.safe_load(f)["data"]["version"]
    return f"data-v{version}"


def get_git_commit() -> str:
    """Определение текущего коммита
    и запись в каждый MLFLOW run
    """
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"


def file_md5(path: Path) -> str:
    """md5 файла, проверка хэша"""
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def build_pipeline(params: dict) -> Pipeline:
    """scaler для моделек"""
    model_type = params["model_type"]
    if model_type == "logistic_regression":
        classifier = LogisticRegression(
            C=params["C"], max_iter=params["max_iter"], random_state=RANDOM_STATE
        )
    elif model_type == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=params["n_estimators"], random_state=RANDOM_STATE
        )
    else:
        classifier = GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            random_state=RANDOM_STATE,
        )
    return Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])


def evaluate(
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """метрики на тесте на кросс-валидации"""
    proba = model.predict_proba(x_test)[:, 1]
    preds = (proba >= THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def run_experiment(
    experiment: dict,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    tags: dict,
) -> tuple[str, dict]:
    """Обучение одной конфигурации и params, metrics, tags и модель в Flow"""
    name, params = experiment["name"], experiment["params"]
    model = build_pipeline(params)
    model.fit(x_train, y_train)
    metrics = evaluate(model, x_train, y_train, x_test, y_test)
    signature = infer_signature(x_train, model.predict(x_train))

    with mlflow.start_run(run_name=name, description=experiment["description"]) as run:
        mlflow.log_params({**params, "random_state": RANDOM_STATE, "threshold": THRESHOLD})
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    return run.info.run_id, metrics


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    x_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    x_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    # Общие теги
    tags = {
        "data_version": load_data_version(),
        "git_commit": get_git_commit(),
        "train_md5": file_md5(TRAIN_PATH),
        "test_md5": file_md5(TEST_PATH),
    }
    print(f"data_version={tags['data_version']} git_commit={tags['git_commit']}")

    metrics = {}
    for experiment in EXPERIMENTS:
        run_id, metrics[experiment["name"]] = run_experiment(
            experiment, x_train, y_train, x_test, y_test, tags
        )
        print(f"{experiment['name']}: run_id={run_id}")

    print(pd.DataFrame(metrics).T.round(4).to_string())
    print(f"\nTracking URI: {TRACKING_URI}")
    print("UI: uv run mlflow ui  (http://127.0.0.1:5000)")


if __name__ == "__main__":
    main()
