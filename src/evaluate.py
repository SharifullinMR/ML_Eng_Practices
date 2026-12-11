"""Оценка обученной модели на тестовой выборке метрики пишутся в reports/eval.json"""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODEL_PATH = Path("artifacts/model.pkl")
TEST_PATH = Path("data/prepared/test.csv")
OUT_PATH = Path("reports/eval.json")
PARAMS_PATH = Path("params.yaml")


def load_params() -> dict:
    with open(PARAMS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["evaluate"]


def main() -> None:
    threshold = load_params()["threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError(f"evaluate.threshold должен быть в [0, 1], получено {threshold}")

    model = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(TEST_PATH)
    x_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    proba = model.predict_proba(x_test)[:, 1]
    preds = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    report = {
        "model": MODEL_PATH.as_posix(),
        "model_md5": hashlib.md5(MODEL_PATH.read_bytes(), usedforsecurity=False).hexdigest(),
        "data": TEST_PATH.as_posix(),
        "n_test": len(test_df),
        "threshold": threshold,
        "metrics": {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds), 4),
            "recall": round(recall_score(y_test, preds), 4),
            "f1": round(f1_score(y_test, preds), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
        },
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
