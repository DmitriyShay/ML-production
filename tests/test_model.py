import numpy as np
import pandas as pd
import pytest

from ml_project.config import Settings
from ml_project.data import load_dataframe, validate_schema
from ml_project.exceptions import DataValidationError
from ml_project.train import run_training


def test_validate_schema_rejects_missing_target(sample_df) -> None:
    with pytest.raises(DataValidationError, match="churn"):
        validate_schema(sample_df.drop(columns=["churn"]))


def test_validate_schema_rejects_empty() -> None:
    with pytest.raises(DataValidationError, match="пуст"):
        validate_schema(pd.DataFrame())


def test_validate_schema_rejects_non_binary_target(sample_df) -> None:
    broken = sample_df.assign(churn=sample_df["churn"] + 2)
    with pytest.raises(DataValidationError, match="бинарной"):
        validate_schema(broken)


def test_validate_schema_rejects_non_numeric_features(sample_df) -> None:
    broken = sample_df.assign(tenure="не число")
    with pytest.raises(DataValidationError, match="числовыми"):
        validate_schema(broken)


def test_settings_reads_env(monkeypatch) -> None:
    monkeypatch.setenv("MLP_N_ESTIMATORS", "7")
    monkeypatch.setenv("MLP_TEST_SIZE", "0.3")
    settings = Settings()
    assert settings.n_estimators == 7
    assert settings.test_size == pytest.approx(0.3)


def test_settings_rejects_bad_test_size(monkeypatch) -> None:
    monkeypatch.setenv("MLP_TEST_SIZE", "1.5")
    with pytest.raises(ValueError, match="test_size"):
        Settings()


def test_train_and_predict_end_to_end(sample_df, tmp_path) -> None:
    data_path = tmp_path / "data" / "churn.csv"
    data_path.parent.mkdir(parents=True)
    sample_df.to_csv(data_path, index=False)
    settings = Settings(
        data_path=data_path,
        artifacts_dir=tmp_path / "artifacts",
        model_name="test_rf",
        n_estimators=30,
        max_depth=4,
    )

    metrics = run_training(settings)

    assert metrics["accuracy"] > 0.85
    assert (tmp_path / "artifacts" / "test_rf.joblib").exists()


def test_load_dataframe_ok(sample_df, tmp_path) -> None:
    path = tmp_path / "churn.csv"
    sample_df.to_csv(path, index=False)
    df = load_dataframe(path)
    np.testing.assert_array_equal(df.columns, sample_df.columns)
