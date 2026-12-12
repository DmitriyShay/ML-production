import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from ml_project.data import split_features_target
from ml_project.model import build_model, evaluate_model, load_model, save_model, train_model


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Небольшой синтетический датасет для тестов."""
    rng = np.random.default_rng(seed=0)
    size = 200
    tenure = rng.integers(1, 72, size=size)
    monthly_charges = rng.uniform(20, 120, size=size).round(2)
    # Цель зависит от признаков -> модель должна учиться не на шум.
    churn = ((tenure < 12) & (monthly_charges > 70)).astype(int)
    return pd.DataFrame({"tenure": tenure, "monthly_charges": monthly_charges, "churn": churn})


@pytest.fixture
def trained_model(sample_df):
    features, target = split_features_target(sample_df)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=0, stratify=target
    )
    model = build_model(n_estimators=50, max_depth=4, random_state=0)
    train_model(model, x_train, y_train)
    return model, x_test, y_test


def test_evaluate_returns_expected_metrics(trained_model) -> None:
    model, features, target = trained_model
    metrics = evaluate_model(model, features, target)
    assert set(metrics) == {"accuracy", "f1", "roc_auc"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
    assert metrics["accuracy"] > 0.9


def test_save_and_load_roundtrip(trained_model, tmp_path) -> None:
    model, features, _ = trained_model
    path = tmp_path / "nested" / "model.joblib"
    save_model(model, path)
    assert path.exists()
    loaded = load_model(path)
    np.testing.assert_array_equal(loaded.predict(features), model.predict(features))
