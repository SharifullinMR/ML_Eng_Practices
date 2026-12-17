"Тесты для этапа подготовки prepare(полнота данных и разбиение)"

import pandas as pd
import yaml

EXPECTED_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
    "target",
]


def load_split(prepared):
    return pd.read_csv(prepared / "train.csv"), pd.read_csv(prepared / "test.csv")


def test_prepare_keeps_all(prepared, raw_wine):
    train, test = load_split(prepared)

    for part in (train, test):
        assert list(part.columns) == EXPECTED_COLUMNS
        assert not part.isna().any().any()
        assert set(part["target"].unique()) == {0, 1}

    assert len(train) + len(test) == len(raw_wine)
    positives = int(train["target"].sum()) + int(test["target"].sum())
    assert positives == int((raw_wine["quality"] >= 6).sum())


def test_split_size_and_stratification(prepared, params_file):
    train, test = load_split(prepared)
    params = yaml.safe_load(params_file.read_text(encoding="utf-8"))["prepare"]

    total = len(train) + len(test)
    assert abs(len(test) / total - params["test_size"]) < 0.01
    assert abs(train["target"].mean() - test["target"].mean()) < 0.05
