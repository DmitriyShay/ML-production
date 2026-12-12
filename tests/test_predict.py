from pathlib import Path

import pytest
from sklearn.model_selection import train_test_split

from ml_project.data import split_features_target
from ml_project.model import build_model, save_model, train_model
from ml_project.predict import predict


@pytest.fixture
def project_dir(sample_df, tmp_path, monkeypatch):
    """Готовит мини-проект: данные + обученная модель на диске."""
    data_path = tmp_path / "data" / "churn.csv"
    data_path.parent.mkdir(parents=True)
    sample_df.to_csv(data_path, index=False)

    features, target = split_features_target(sample_df)
    x_train, _, y_train, _ = train_test_split(
        features, target, test_size=0.25, random_state=0, stratify=target
    )
    model = build_model(n_estimators=20, max_depth=3, random_state=0)
    train_model(model, x_train, y_train)

    artifacts = tmp_path / "artifacts"
    save_model(model, artifacts / "churn_rf.joblib")

    monkeypatch.setenv("MLP_DATA_PATH", str(data_path))
    monkeypatch.setenv("MLP_ARTIFACTS_DIR", str(artifacts))
    return tmp_path


def test_predict_returns_int(project_dir: Path) -> None:
    result = predict()
    assert isinstance(result, int)
    assert 0 <= result <= 200


def test_predict_with_explicit_path(project_dir: Path) -> None:
    model_path = project_dir / "artifacts" / "churn_rf.joblib"
    assert predict(model_path) >= 0


def test_predictions_are_deterministic(project_dir: Path) -> None:
    model_path = project_dir / "artifacts" / "churn_rf.joblib"
    assert predict(model_path) == predict(model_path)


def test_predict_missing_model_raises(project_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        predict(project_dir / "artifacts" / "nope.joblib")
