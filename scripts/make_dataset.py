"""Генерирует синтетический датасет в формате Telco Churn.

Главный герой статьи: детерминированный и воспроизводимый.
"""

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "customer_id",
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "tenure",
    "phone_service",
    "internet_service",
    "contract",
    "paperless_billing",
    "payment_method",
    "monthly_charges",
    "total_charges",
    "churn",
]


def generate(output: Path, rows: int = 1000, seed: int = 42) -> Path:
    """Генерирует и сохраняет CSV; возвращает путь к файлу."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(0, 73, size=rows)
    monthly = rng.uniform(18.0, 120.0, size=rows).round(2)
    contract = rng.choice(
        ["month-to-month", "one_year", "two_year"], size=rows, p=[0.55, 0.25, 0.20]
    )
    internet = rng.choice(["DSL", "fiber", "none"], size=rows, p=[0.35, 0.45, 0.20])

    logit = (
        -1.2
        + 1.6 * (contract == "month-to-month")
        + 0.9 * (internet == "fiber")
        + 0.02 * (monthly - 60.0)
        - 0.06 * (tenure - 24.0)
        + rng.normal(0.0, 0.5, size=rows)
    )
    churn = (rng.uniform(size=rows) < 1.0 / (1.0 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{idx:05d}" for idx in range(rows)],
            "gender": rng.choice(["male", "female"], size=rows),
            "senior_citizen": rng.integers(0, 2, size=rows),
            "partner": rng.choice(["yes", "no"], size=rows),
            "dependents": rng.choice(["yes", "no"], size=rows),
            "tenure": tenure,
            "phone_service": rng.choice(["yes", "no"], size=rows, p=[0.9, 0.1]),
            "internet_service": internet,
            "contract": contract,
            "paperless_billing": rng.choice(["yes", "no"], size=rows),
            "payment_method": rng.choice(
                ["electronic_check", "mailed_check", "bank_transfer", "credit_card"],
                size=rows,
            ),
            "monthly_charges": monthly,
            "total_charges": (monthly * np.maximum(tenure, 1)).round(2),
            "churn": churn,
        }
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return output


if __name__ == "__main__":
    generate(Path("data/raw/churn.csv"))
