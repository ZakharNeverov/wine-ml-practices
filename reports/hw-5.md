# ДЗ 5. GitLab CI

В [пайплайне](https://gitlab.com/Lev1afan/wine-ml-practices/-/pipelines/3226139242) прошли Ruff и два теста. После них `smoke-train` обучил модель и сохранил [metrics.json](https://gitlab.com/Lev1afan/wine-ml-practices/-/jobs/19167108814/artifacts/raw/artifacts/metrics.json).

![Проверки и обучение](images/gitlab-pipeline.jpg)

[Запуск Wine](https://gitlab.com/Lev1afan/wine-ml-practices/-/ml/candidates/4) связан с заданием `smoke-train`. Модель с 11 соседями верно определила сорт всех 36 тестовых вин. Accuracy и macro-F1 равны 1.

![Параметры, метрики и задание CI](images/gitlab-run.jpg)

В реестре сохранена [версия 0.1.0](https://gitlab.com/Lev1afan/wine-ml-practices/-/ml/models/3009528/versions/3028770) с моделью, метриками и описанием данных. Карточки запуска и модели доступны участникам проекта.

![Карточка wine-knn](images/gitlab-registry.jpg)

![Файлы версии 0.1.0](images/gitlab-artifacts.jpg)
