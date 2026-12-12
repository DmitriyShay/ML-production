# ML-проект: churn prediction (production-стандарты)

Учебный, но полностью рабочий пример того, как привести ML-проект к production-стандартам:
структура пакета, Poetry, линтеры, pre-commit, интеграция окружения в Git.

```
ml-project/
├── pyproject.toml            # единая точка: зависимости, ruff, mypy, pytest, coverage
├── poetry.lock               # ЗАМОРОЖЕННЫЕ версии зависимостей — коммитится!
├── poetry.toml               # virtualenvs.in-project = true — коммитится
├── .pre-commit-config.yaml   # хуки: файлы, ruff, mypy, nbstripout
├── .gitignore                # не коммитим: .venv/, data/raw, artifacts/, кэши
├── Makefile                  # make install / hooks / lint / test / train
├── src/ml_project/           # пакет (src-layout — стандарт для production)
│   ├── config.py             # pydantic-settings: все параметры из env/файлов
│   ├── data.py               # загрузка + валидация данных (контракт)
│   ├── model.py              # пайплайн sklearn, метрики, save/load
│   ├── train.py              # оркестрация обучения, loguru
│   ├── predict.py            # инференс
│   └── exceptions.py         # доменные исключения
├── scripts/                  # одноразовые/CLI-скрипты вне пакета
│   ├── make_dataset.py       # генерация синтетического датасета
│   └── prepare_data.py       # препроцессинг -> data/processed/
├── tests/                    # pytest + покрытие >= 80%
└── train_old.py              # легаси-пример «ДО рефакторинга» для сравнения
```

---

## Быстрый старт

```bash
git clone <repo> && cd ml-project

# 1. Окружение (создаст .venv/ в папке проекта)
poetry config virtualenvs.in-project true --local
poetry install

# 2. Хуки
poetry run pre-commit install --install-hooks

# 3. Данные + обучение + метрики
make train
```

---

## 1. Рефакторинг под production-стандарты

Что и зачем меняем — сравните `train_old.py` (ДО) с `src/ml_project/` (ПОСЛЕ):

| Проблема в `train_old.py` | Решение в `src/ml_project/` |
|---|---|
| Всё в одной функции `main()` | Слои: `data.py`, `model.py`, `train.py`, `predict.py` |
| `"data/raw/churn.csv"` и `0.2` захардкожены | `config.py` на **pydantic-settings**: env `MLP_DATA_PATH`, `MLP_TEST_SIZE`… |
| `print(...)` | **loguru**: уровни, время, модуль, стек |
| Нет аннотаций типов | Полная типизация + `mypy --strict` |
| `dropna()` молча портит данные | Явная **валидация** с `DataValidationError` и понятными сообщениями |
| Нет тестов | `pytest` + `pytest-cov`, покрытие ≥ 80 % (гейт в `addopts`) |
| `pickle` небезопасен | `joblib` + сохранение в `artifacts/` с именем из конфига |
| Магические числа метрик | `evaluate_model()` возвращает `dict[str, float]` (accuracy, f1, roc_auc) |
| Нет обработки ошибок | `try/except` в `main()` с логом стека и `exit code 1` |
| нет `__init__.py`, пакет не импортируется | src-layout + `[tool.poetry] packages` — `poetry install` ставит проект editable |

Ключевое правило: **параметры — только через конфиг**, код ничего не знает про пути и размеры.
```bash
MLP_N_ESTIMATORS=500 MLP_MAX_DEPTH=20 poetry run python -m ml_project.train
```

---

## 2. Poetry + линтеры

### Poetry: init и зависимости

```bash
poetry init                     # или: poetry new ml-project
poetry add pandas scikit-learn pydantic pydantic-settings loguru
poetry add --group dev ruff pytest pytest-cov mypy pre-commit pandas-stubs
```

- Версии фиксируются в **`poetry.lock`** — он коммитится, `pip install` по нему не нужен.
- `poetry.toml` (in-project) делает `.venv` внутри папки проекта — удобно для IDE и Docker.
- Poetry 2.x хранит dev-зависимости в `[dependency-groups]` (стандарт PEP 735).

### Ruff (линтер + форматтер, заменяет flake8+isort+black)

```bash
poetry run ruff check --fix .
poetry run ruff format .
```

Настройка — в `pyproject.toml` (`[tool.ruff]`). Включены правила `E, W, F, I, B, UP, SIM, PTH, PL, RUF`.
Для русскоязычных проектов отключите `RUF001–003` (ложные срабатывания на кириллицу).

### mypy

```bash
poetry run mypy src        # strict-режим включён
```

`pandas-stubs` — обязательно, иначе `import-untyped`. Для sklearn/joblib — `ignore_missing_imports`.

### pytest

```bash
poetry run pytest          # покрытие считается автоматически, порог 80 %
```

---

## 3. Pre-commit

```bash
poetry run pre-commit install --install-hooks   # один раз на клон репозитория
poetry run pre-commit run --all-files           # проверить весь проект
poetry run pre-commit autoupdate                # обновить версии хуков
```

Что делает цепочка при каждом `git commit`:

| Хук | Что проверяет |
|---|---|
| `trailing-whitespace`, `end-of-file-fixer` | гигиена файлов |
| `check-yaml`, `check-toml` | синтаксис конфигов |
| `check-added-large-files` (`--maxkb=1024`) | не даст закоммитить датасет/модель |
| `detect-private-key`, `check-merge-conflict` | безопасность |
| `no-commit-to-branch` | запрет прямых коммитов в `main`/`master` |
| `ruff-check --fix` + `ruff-format` | стиль и автофиксы |
| `mypy` (только `src/`) | типы |
| `nbstripout` | убирает outputs из `.ipynb` — в ML это критично |

**Обход (осознанно и редко):** `git commit --no-verify`. В команде лучше добавить в CI
`pre-commit run --all-files` как гейт для PR.

Подводные камни, проверенные на практике:
- mypy-хук работает в **изолированном окружении** — все импорты пакета (`pydantic-settings`, `loguru`) и стабы (`pandas-stubs`) перечисляйте в `additional_dependencies`.
- Если зафиксирован `default_language_version: python: python3.12`, на машинах с другой версией хук упадёт — либо не фиксируйте, либо используйте `python3` из окружения.
- Первый запуск скачивает окружения хуков — это нормально (~1–2 мин).

---

## 4. «Интеграция виртуального окружения в Git»

**Главный тезис: `.venv/` в Git НЕ коммитится.** Виртуальное окружение — это производная
от `pyproject.toml` + `poetry.lock`, артефакт на сотни МБ с абсолютными путями. Правильная
«интеграция» = **воспроизводимость**: в репозиторий кладутся файлы, из которых окружение
собирается одной командой.

### Что коммитим

| Файл | Зачем |
|---|---|
| `pyproject.toml` | декларация зависимостей и настроек |
| `poetry.lock` | точные версии всех транзитивных зависимостей |
| `poetry.toml` | `virtualenvs.in-project = true` (чтобы `.venv` создавался локально) |
| `.pre-commit-config.yaml` | хуки одинаковы у всех |
| `.gitignore` | защищает от случайного коммита `.venv/`, данных, артефактов |
| `Makefile` | `make install` = `poetry install` |

### Что НЕ коммитим

`.venv/`, `data/raw/`, `data/processed/`, `artifacts/`, `*.joblib`, `.env`, кэши (`__pycache__`, `.ruff_cache`, `.mypy_cache`, `.pytest_cache`).

### Как новый разработчик получает «то же окружение»

```bash
git clone <repo> && cd ml-project
poetry install          # создаст .venv/ и поставит версии 1-в-1 из poetry.lock
poetry run pre-commit install --install-hooks
```

Проверка, что окружение не попало в индекс:

```bash
git status --ignored --short | grep .venv    # должен быть !! .venv/
git ls-files | grep .venv                    # пусто = правильно
```

### Если очень нужно «прикрепить» окружение к репозиторию

Легитимные варианты (по возрастанию строгости):

1. **Только lock-файл** — стандарт индустрии (этот репозиторий).
2. **Docker**: `FROM python:3.12-slim; COPY poetry.lock pyproject.toml; RUN pip install poetry && poetry install --no-root` —
   окружение едет вместе с репозиторием, но не как файлы `.venv`.
3. **Venv как артефакт CI**, не в Git: собирается на runner и кэшируется (`actions/cache` по хешу `poetry.lock`).
4. **Nix/uv/DVC** — тот же принцип: манифест в Git, окружение восстанавливается.

Анти-паттерны: `git add .venv`, `git add -f .venv`, venv-папка в репозитории «чтобы работало на сервере».
Приведёт к конфликтам бинарников, абсолютным путям, раздуванию истории и дырам в безопасности.

---

## Команды (Makefile)

| Команда | Действие |
|---|---|
| `make install` | `poetry install` |
| `make hooks` | включить pre-commit |
| `make lint` | `ruff check` без фиксов |
| `make format` | `ruff format` + `ruff check --fix` |
| `make typecheck` | `mypy src` |
| `make test` | `pytest` (покрытие ≥ 80 %) |
| `make train` | генерация данных → препроцессинг → обучение → метрики |
| `make clean` | удалить кэши |

## Результат прогона

```
INFO  | Читаю датасет: data/processed/churn_clean.csv
INFO  | Данные валидны: 1000 строк, 12 признаков
INFO  | Модель обучена на 800 объектах
INFO  | accuracy: 0.7500 | f1: 0.7283 | roc_auc: 0.8216
SUCCESS | Модель сохранена: artifacts/churn_rf.joblib

ruff check ..... All checks passed!
ruff format .... 14 files already formatted
mypy ........... Success: no issues found in 7 source files
pytest ......... 16 passed, coverage 90 %
pre-commit ..... все хуки Passed
```
