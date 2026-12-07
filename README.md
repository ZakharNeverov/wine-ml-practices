# Классификация вина

Модель определяет сорт винограда по химическому составу вина.
В выборке 178 образцов, 13 признаков и три сорта.

S. Aeberhard и M. Forina, 1992. [UCI Wine](https://doi.org/10.24432/C5PC7J).
Лицензия данных [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Запуск

Установите [uv](https://docs.astral.sh/uv/getting-started/installation/).
Выполните из корня репозитория:

```sh
uv sync --locked
uv run pre-commit install
uv run python -m src.get_data
uv run pre-commit run --all-files
uv run python -m src.train
```

Модель и метрики сохраняются в `artifacts/model.pkl` и `artifacts/metrics.json`.

[Отчёт 1](reports/hw-1.md)
