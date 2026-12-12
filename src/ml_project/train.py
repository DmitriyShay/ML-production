import sys

from loguru import logger
from sklearn.model_selection import train_test_split

from ml_project.config import Settings
from ml_project.data import load_dataframe, split_features_target
from ml_project.model import build_model, evaluate_model, save_model, train_model


def _setup_logging() -> None:
    """Настраивает loguru: цветной вывод в stderr."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")


def run_training(settings: Settings) -> dict[str, float]:
    """Полный цикл обучения: данные -> модель -> метрики -> артефакт."""
    df = load_dataframe(settings.data_path)
    features, target = split_features_target(df)

    train_features, valid_features, train_target, valid_target = train_test_split(
        features,
        target,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=target,
    )

    model = build_model(
        n_estimators=settings.n_estimators,
        max_depth=settings.max_depth,
        random_state=settings.random_state,
    )
    train_model(model, train_features, train_target)
    logger.info("Модель обучена на {} объектах", len(train_features))

    metrics = evaluate_model(model, valid_features, valid_target)
    for metric_name, value in metrics.items():
        logger.info("{}: {:.4f}", metric_name, value)

    model_path = settings.artifacts_dir / f"{settings.model_name}.joblib"
    save_model(model, model_path)
    logger.success("Модель сохранена: {}", model_path)
    return metrics


def main() -> None:
    _setup_logging()
    try:
        run_training(Settings())
    except Exception:
        logger.exception("Обучение завершилось с ошибкой")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
