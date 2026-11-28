"""Обучение на подготовленных данных; артефакты идут в artifacts/."""

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_PATH = Path("data/prepared/train.csv")
TEST_PATH = Path("data/prepared/test.csv")
ARTIFACTS_DIR = Path("artifacts")
PARAMS_PATH = Path("params.yaml")


def load_params() -> dict:
    with open(PARAMS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["train"]


def main() -> None:
    params = load_params()
    random_state = params["random_state"]
    max_iter = params["max_iter"]

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    x_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    x_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=max_iter, random_state=random_state)),
        ]
    )
    model.fit(x_train, y_train)

    proba = model.predict_proba(x_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "f1": round(f1_score(y_test, preds), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / "model.pkl")

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_train": len(x_train),
        "n_test": len(x_test),
        "model": "LogisticRegression",
        "random_state": random_state,
        "max_iter": max_iter,
        "metrics": metrics,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
