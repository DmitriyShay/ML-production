.PHONY: install hooks lint format typecheck test train clean

install:        ## создать окружение из poetry.lock
	poetry install

hooks:          ## включить pre-commit в git
	poetry run pre-commit install --install-hooks

lint:           ## проверка стиля без изменений
	poetry run ruff check src tests scripts

format:         ## автоформатирование + автофиксы
	poetry run ruff format src tests scripts
	poetry run ruff check --fix src tests scripts

typecheck:      ## статическая типизация
	poetry run mypy src

test:           ## тесты с покрытием
	poetry run pytest

train:          ## полный пайплайн: данные -> модель -> метрики
	poetry run python scripts/make_dataset.py
	poetry run python scripts/prepare_data.py
	poetry run python -m ml_project.train

clean:          ## удалить кэши
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
