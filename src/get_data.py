"""Загрузка датасета Wine Quality (red/white) по data.version из params.yaml."""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import yaml

RAW_DIR = Path("data/raw")
OUT_PATH = RAW_DIR / "winequality-red.csv"
PARAMS_PATH = Path("params.yaml")
ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"

FILES = {1: "winequality-red.csv", 2: "winequality-white.csv"}


def load_params() -> dict:
    with open(PARAMS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["data"]


def main() -> None:
    version = load_params()["version"]
    filename = FILES[version]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ARCHIVE_URL) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        with zf.open(filename) as f:
            df = pd.read_csv(f, sep=";")

    expected = {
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
    }
    if set(df.columns) != expected:
        raise ValueError(f"Unexpected columns: {set(df.columns) ^ expected}")

    df.to_csv(OUT_PATH, sep=";", index=False)
    print(
        f"Saved {len(df)} rows x {df.shape[1]} cols to {OUT_PATH} "
        f"(version={version}, source={filename})"
    )


if __name__ == "__main__":
    main()
