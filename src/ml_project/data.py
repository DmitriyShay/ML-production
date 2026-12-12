from pathlib import Path

import pandas as pd
from loguru import logger
from pandas.api.types import is_integer_dtype, is_numeric_dtype

from ml_project.exceptions import DataValidationError

TARGET_COLUMN = "churn"


def load_dataframe(path: Path) -> pd.DataFrame:
    """Загружает датасет из CSV и проверяет схему.

    Raises:
        DataValidationError: если файл не найден или данные невалидны.
    """
    if not path.exists():
        msg = f"Файл с данными не найден: {path}"
        raise DataValidationError(msg)

    logger.info("Читаю датасет: {}", path)
    df = pd.read_csv(path)
    validate_schema(df)
    logger.info("Данные валидны: {} строк, {} признаков", *df.shape)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Минимальная валидация контракта данных перед обучением."""
    if df.empty:
        msg = "Датасет пуст"
        raise DataValidationError(msg)

    if TARGET_COLUMN not in df.columns:
        msg = f"Отсутствует целевая колонка '{TARGET_COLUMN}'"
        raise DataValidationError(msg)

    target = df[TARGET_COLUMN]
    if target.isna().any():
        msg = f"В целевой колонке '{TARGET_COLUMN}' есть пропуски"
        raise DataValidationError(msg)

    if not is_integer_dtype(target) or set(target.unique()) - {0, 1}:
        msg = f"Целевая колонка '{TARGET_COLUMN}' должна быть бинарной (0/1)"
        raise DataValidationError(msg)

    feature_columns = [c for c in df.columns if c != TARGET_COLUMN]
    if not feature_columns:
        raise DataValidationError("Нет признаков для обучения")
    if not all(is_numeric_dtype(df[c]) for c in feature_columns):
        raise DataValidationError("Все признаки должны быть числовыми")


def split_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Разделяет датафрейм на матрицу признаков и вектор цели."""
    features = df.drop(columns=[TARGET_COLUMN])
    target = df[TARGET_COLUMN].astype("int64")
    # NaN в признаках заполняем медианой: просто и воспроизводимо.
    features = features.fillna(features.median(numeric_only=True))
    return features, target
