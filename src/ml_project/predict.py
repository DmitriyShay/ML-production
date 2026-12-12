from pathlib import Path

from ml_project.config import Settings
from ml_project.data import load_dataframe, split_features_target
from ml_project.model import load_model


def predict(model_path: Path | None = None) -> int:
    """Загружает модель и считает предсказания для всех объектов датасета."""
    settings = Settings()
    path = model_path or settings.artifacts_dir / f"{settings.model_name}.joblib"
    model = load_model(path)
    features, _ = split_features_target(load_dataframe(settings.data_path))
    predictions = model.predict(features)
    return int(predictions.sum())


if __name__ == "__main__":
    print(f"predicted churners: {predict()}")
