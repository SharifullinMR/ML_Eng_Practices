"Тесты на этапе обучения и получения метрик качества"

import hashlib
import json

import joblib
import pandas as pd
import pytest
import yaml

import src.evaluate as evaluate
import src.train as train


@pytest.fixture
def trained(monkeypatch, tmp_path, prepared, params_file):
    artifacts = tmp_path / "artifacts"
    monkeypatch.setattr(train, "TRAIN_PATH", prepared / "train.csv")
    monkeypatch.setattr(train, "TEST_PATH", prepared / "test.csv")
    monkeypatch.setattr(train, "ARTIFACTS_DIR", artifacts)
    monkeypatch.setattr(train, "PARAMS_PATH", params_file)
    monkeypatch.setattr(evaluate, "MODEL_PATH", artifacts / "model.pkl")
    monkeypatch.setattr(evaluate, "TEST_PATH", prepared / "test.csv")
    monkeypatch.setattr(evaluate, "OUT_PATH", tmp_path / "eval.json")
    monkeypatch.setattr(evaluate, "PARAMS_PATH", params_file)

    train.main()
    return artifacts


def test_train_saves_model(trained, prepared, params_file):
    params = yaml.safe_load(params_file.read_text(encoding="utf-8"))["train"]
    model = joblib.load(trained / "model.pkl")
    report = json.loads((trained / "metrics.json").read_text(encoding="utf-8"))

    # параметры из params.yaml дошли до обучения
    assert model.named_steps["classifier"].max_iter == params["max_iter"]
    assert report["max_iter"] == params["max_iter"]

    test_df = pd.read_csv(prepared / "test.csv")
    x_test, y_test = test_df.drop(columns=["target"]), test_df["target"]
    assert report["n_test"] == len(test_df)
    accuracy = model.score(x_test, y_test)
    assert accuracy > 0.8
    assert abs(report["metrics"]["accuracy"] - accuracy) < 1e-4
    for name in ("accuracy", "f1", "roc_auc"):
        assert 0.0 <= report["metrics"][name] <= 1.0


def test_evaluate_scores_the_model_from_train(trained, prepared, params_file, tmp_path):
    eval_path = tmp_path / "eval.json"
    evaluate.main()
    report = json.loads(eval_path.read_text(encoding="utf-8"))
    params = yaml.safe_load(params_file.read_text(encoding="utf-8"))["evaluate"]

    model_bytes = (trained / "model.pkl").read_bytes()
    model_md5 = hashlib.md5(model_bytes, usedforsecurity=False).hexdigest()
    assert report["model_md5"] == model_md5

    test_df = pd.read_csv(prepared / "test.csv")
    assert report["n_test"] == len(test_df)
    assert report["threshold"] == params["threshold"]
    assert sum(report["confusion_matrix"].values()) == len(test_df)
    assert set(report["metrics"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert report["metrics"]["roc_auc"] > 0.8
