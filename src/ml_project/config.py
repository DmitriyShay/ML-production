from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Конфигурация проекта.

    Все поля можно переопределить переменными окружения с префиксом ``MLP_``
    или через файл ``.env``, например::

        MLP_DATA_PATH=data/raw/churn.csv
        MLP_N_ESTIMATORS=500
    """

    model_config = SettingsConfigDict(
        env_prefix="MLP_",
        env_file=".env",
        env_file_encoding="utf-8",
        frozen=True,
    )

    data_path: Path = Path("data/processed/churn_clean.csv")
    artifacts_dir: Path = Path("artifacts")
    model_name: str = "churn_rf"

    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    random_state: int = 42
    n_estimators: int = Field(default=300, ge=1)
    max_depth: int | None = Field(default=12, ge=1)
