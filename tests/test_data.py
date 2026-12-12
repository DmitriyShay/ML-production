import pytest

from ml_project.config import Settings
from ml_project.data import TARGET_COLUMN, load_dataframe, split_features_target
from ml_project.exceptions import DataValidationError


def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.random_state == 42
    assert 0 < settings.test_size < 1


def test_load_dataframe_missing_file(tmp_path) -> None:
    with pytest.raises(DataValidationError, match="не найден"):
        load_dataframe(tmp_path / "no_such_file.csv")


def test_load_dataframe_wrong_target(tmp_path, sample_df) -> None:
    broken = sample_df.drop(columns=[TARGET_COLUMN])
    path = tmp_path / "broken.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match=TARGET_COLUMN):
        load_dataframe(path)


def test_split_features_target(sample_df) -> None:
    features, target = split_features_target(sample_df)
    assert TARGET_COLUMN not in features.columns
    assert features.notna().all().all()
    assert set(target.unique()) <= {0, 1}
