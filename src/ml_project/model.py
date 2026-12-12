from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(*, n_estimators: int, max_depth: int | None, random_state: int) -> Pipeline:
    """Собирает пайплайн препроцессинга и модели."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_model(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> Pipeline:
    """Обучает пайплайн на тренировочных данных."""
    model.fit(features, target)
    return model


def evaluate_model(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    """Считает метрики качества на отложенной выборке."""
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "f1": float(f1_score(target, predictions)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }


def save_model(model: Pipeline, path: Path) -> None:
    """Сохраняет модель на диск, создавая каталог при необходимости."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Any:
    """Загружает модель с диска."""
    return joblib.load(path)
