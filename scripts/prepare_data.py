"""Подготовка данных: категориальные признаки -> числовые.

Читает data/raw/churn.csv, пишет data/processed/churn_clean.csv —
на нём обучается модель.

Запуск: python scripts/prepare_data.py
"""

from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/churn.csv")
PROCESSED_PATH = Path("data/processed/churn_clean.csv")

BINARY_COLUMNS = ["partner", "dependents", "phone_service", "paperless_billing"]
DROP_COLUMNS = ["customer_id", "payment_method"]


def prepare(raw_path: Path = RAW_PATH, output_path: Path = PROCESSED_PATH) -> Path:
    """Кодирует категориальные признаки и сохраняет очищенный датасет."""
    df = pd.read_csv(raw_path)

    df = df.drop(columns=DROP_COLUMNS)
    for column in BINARY_COLUMNS:
        df[column] = (df[column] == "yes").astype(int)
    df["gender"] = (df["gender"] == "male").astype(int)
    df["internet_service"] = df["internet_service"].map({"none": 0, "DSL": 1, "fiber": 2})
    df["contract"] = df["contract"].map({"month-to-month": 0, "one_year": 1, "two_year": 2})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    saved_to = prepare()
    print(f"saved: {saved_to}")
