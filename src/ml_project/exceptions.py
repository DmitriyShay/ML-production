class MLProjectError(Exception):
    """Базовое исключение проекта."""


class DataValidationError(MLProjectError):
    """Данные не прошли валидацию (схема, пропуски, типы)."""
