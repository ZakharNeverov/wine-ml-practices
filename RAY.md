# Ray Tune и Serve

Подготовка на macOS или Linux с Python 3.12 и [uv](https://docs.astral.sh/uv/).

```sh
git clone -b ray-demo https://github.com/ZakharNeverov/wine-ml-practices.git
cd wine-ml-practices
uv run --locked dvc repro prepare
uv sync --locked --group ray
```

Для показа нужны два терминала в корне проекта.

## Подбор и запуск сервиса

```sh
RAY_USAGE_STATS_ENABLED=0 .venv/bin/python -u -m src.ray_demo
```

Tune проверяет 3, 5 и 11 соседей со стандартизацией признаков и без неё.
Одновременно идут до двух запусков. Выбираем максимум macro-F1 на валидации.
Затем обучаем модель на 142 примерах и передаём её в Serve.

Откройте [Ray Dashboard](http://127.0.0.1:8265/).
В Jobs видны задачи. В Actors введите `trial` в поле `repr` и сравните PID
с таблицей опытов. В Serve проверьте статусы `wine` и `Wine`.
На macOS скрипт загружает PyArrow до создания процессов панели.
Если нужен токен, на macOS скопируйте его до показа экрана
командой `.venv/bin/ray get-auth-token | pbcopy`.
После входа очистите буфер командой `printf '' | pbcopy`.

## Проверка во втором терминале

```sh
column -s, -t artifacts/ray/trials.csv
.venv/bin/python -m src.check_trials
curl -sS --json @artifacts/ray/sample.json http://127.0.0.1:8000/predict
.venv/bin/python -m src.check_api
```

Первая проверка повторяет шесть опытов в цикле и сверяет метрики с Tune.
Вторая отправляет все 36 тестовых примеров в API и выводит матрицу ошибок.
Для одного запроса нужен массив из 13 чисел в [порядке признаков](data/README.md).
Для первого примера ответ `{"cultivar":1}`. При неверной длине массива код ответа 422.

Для остановки нажмите Ctrl+C в первом терминале.

[Ray Tune](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.Tuner.html) ·
[Ray Serve](https://docs.ray.io/en/latest/serve/http-guide.html)
