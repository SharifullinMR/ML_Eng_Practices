"""Подготовка данных: бинаризация таргета и разделение на train/test."""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw/winequality-red.csv")
PREPARED_DIR = Path("data/prepared")
PARAMS_PATH = Path("params.yaml")


def load_params() -> dict:
    with open(PARAMS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["prepare"]


def main() -> None:
    params = load_params()
    test_size = params["test_size"]
    random_state = params["random_state"]

    df = pd.read_csv(RAW_PATH, sep=";")
    if df.shape[1] != 12:
        raise ValueError(f"Expected 12 columns, got {df.shape[1]}: {list(df.columns)[:3]}...")

    df["target"] = (df["quality"] >= 6).astype(int)
    df = df.drop(columns=["quality"])

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["target"],
    )

    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PREPARED_DIR / "train.csv", index=False)
    test_df.to_csv(PREPARED_DIR / "test.csv", index=False)

    print(
        f"Train: {train_df.shape[0]}, Test: {test_df.shape[0]}, "
        f"target mean (train): {train_df['target'].mean():.3f}"
    )


if __name__ == "__main__":
    main()
