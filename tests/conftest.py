"""Генерация синтетических датасетов с теми же признаками, что и Wine Quality"""

import numpy as np
import pandas as pd
import pytest
import yaml

import src.prepare as prepare

# те же 12 колонок
RAW_COLUMNS = [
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
    "quality",
]

TEST_PARAMS = {
    "prepare": {"test_size": 0.25, "random_state": 7},
    "train": {"random_state": 0, "max_iter": 300},
    "evaluate": {"threshold": 0.5},
}


def make_raw_wine(n_rows: int = 600) -> pd.DataFrame:

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "fixed acidity": rng.uniform(4.0, 10.0, n_rows),
            "volatile acidity": rng.uniform(0.1, 0.8, n_rows),
            "citric acid": rng.uniform(0.0, 0.6, n_rows),
            "residual sugar": rng.uniform(0.5, 15.0, n_rows),
            "chlorides": rng.uniform(0.02, 0.2, n_rows),
            "free sulfur dioxide": rng.uniform(5.0, 60.0, n_rows),
            "total sulfur dioxide": rng.uniform(20.0, 150.0, n_rows),
            "density": rng.uniform(0.99, 1.005, n_rows),
            "pH": rng.uniform(2.8, 3.6, n_rows),
            "sulphates": rng.uniform(0.3, 0.9, n_rows),
            "alcohol": rng.uniform(8.0, 14.0, n_rows),
        }
    )
    quality = 4.0 + (df["alcohol"] - 8.0) * 0.7 + rng.normal(0.0, 0.5, n_rows)
    df["quality"] = quality.round().clip(3, 9).astype(int)
    return df[RAW_COLUMNS]


@pytest.fixture
def raw_wine() -> pd.DataFrame:
    return make_raw_wine()


@pytest.fixture
def raw_file(tmp_path, raw_wine):
    path = tmp_path / "raw.csv"
    raw_wine.to_csv(path, sep=";", index=False)
    return path


@pytest.fixture
def params_file(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(TEST_PARAMS), encoding="utf-8")
    return path


@pytest.fixture
def prepared(monkeypatch, tmp_path, raw_file, params_file):
    out_dir = tmp_path / "prepared"
    monkeypatch.setattr(prepare, "RAW_PATH", raw_file)
    monkeypatch.setattr(prepare, "PARAMS_PATH", params_file)
    monkeypatch.setattr(prepare, "PREPARED_DIR", out_dir)
    prepare.main()
    return out_dir
