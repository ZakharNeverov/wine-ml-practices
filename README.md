# Классификация вина

[Подбор параметров и запуск API с Ray](RAY.md)

Модель определяет сорт винограда по химическому составу вина.
В выборке 178 образцов, 13 признаков и три сорта.
Выбрал потому что регистрироваться не нужно и обучение секундное

S. Aeberhard и M. Forina, 1992. [UCI Wine](https://doi.org/10.24432/C5PC7J).
Лицензия данных [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Запуск

Установите [uv](https://docs.astral.sh/uv/getting-started/installation/).
Клонируйте репозиторий и перейдите в его папку.

```sh
git clone https://github.com/ZakharNeverov/wine-ml-practices.git
cd wine-ml-practices
uv sync --locked
uv run pre-commit install
uv run python -m src.get_data
uv run pre-commit run --all-files
uv run python -m src.train
```

Модель и метрики сохраняются в `artifacts/model.pkl` и `artifacts/metrics.json`.

[Отчёт 1](reports/hw-1.md)

## Версии данных

```sh
uv run dvc repro prepare
uv run dvc push get_data prepare
uv run dvc status prepare
```

DVC хранит копии в локальной папке `.dvc-store/`.
В новом клоне заполните хранилище для обеих версий:

```sh
git switch --detach data-v1
uv sync --locked
uv run dvc repro prepare
uv run dvc push
git switch --detach data-v2
uv run dvc repro prepare
uv run dvc push
git switch main
uv sync --locked
```

Для восстановления выберите тег и выполните `uv run dvc pull`.
Описание признаков и разбиения приведено в [data/README.md](data/README.md).

[Отчёт 2](reports/hw-2.md)

## Сравнение моделей

```sh
uv run dvc repro prepare
uv run python -m src.experiments
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050
```

Откройте [MLflow](http://127.0.0.1:5050), затем эксперимент Wine.
Для каждого запуска сохранены параметры, метрики, версия данных, коммит и модель.

[Отчёт 3](reports/hw-3.md)

## Пайплайн

```sh
uv run dvc dag
uv run dvc repro
uv run dvc metrics show
```

DVC загружает данные, готовит выборки, обучает модель и считает метрики на 36 тестовых винах.
Для финальной модели объединены обучающая и валидационная выборки.
Параметры `model.neighbors` и `model.scale` задаются в `params.yaml`.
После изменения повторите `uv run dvc repro`. Без изменений DVC пропустит все этапы.

[Отчёт 4](reports/hw-4.md)

## GitLab CI

[Последний успешный пайплайн](https://gitlab.com/Lev1afan/wine-ml-practices/-/pipelines/3226139242) · [Отчёт 5](reports/hw-5.md)

Проверки запускаются при отправке кода в [GitLab](https://gitlab.com/Lev1afan/wine-ml-practices).
`lint` проверяет код, `test` проверяет разбиение данных и обучение.
После обеих проверок `smoke-train` запускает DVC и сохраняет `artifacts/metrics.json`.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked dvc repro prepare
uv run --locked python -m unittest discover -s tests -v
uv run --locked dvc repro
```

Для публикации в GitLab нужен токен проекта с ролью Developer и правом `api`.
Сохраните его в скрытой переменной CI/CD `MLFLOW_TRACKING_TOKEN`.
Адрес `MLFLOW_TRACKING_URI` задан в `.gitlab-ci.yml`.
Команда `uv run --locked python -m src.publish` записывает запуск в эксперимент Wine.
При первой публикации она регистрирует модель `wine-knn` версии `0.1.0`.

## Документация

[Сайт проекта](https://zakharneverov.github.io/wine-ml-practices/) · [Отчёт 6](reports/hw-6.md)

Установите [Quarto](https://quarto.org/docs/get-started/). Соберите сайт из корня проекта.

```sh
quarto render docs
```

Откройте `docs/_site/index.html`.

![Главная страница сайта](reports/images/home.jpg)
