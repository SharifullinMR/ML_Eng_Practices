# Отчёт HW 5. CI для ML-проекта

## Что сделано

- .gitlab-ci.yml: три job lint, test, smoke-train
- smoke-train выполняет обучение (uv run dvc repro) и записывает результаты в GitLab:

- MLFLOW_TRACKING_URI задан в .gitlab-ci.yml
  MLFLOW_TRACKING_TOKEN вручную в GitLab
- metrics.json и eval.json сохраняются как CI artifacts
- Добавлены тесты tests/ 4 теста для данных и обучения.
- pipeline выполняется на собственном GitLab Runner

## Собственный GitLab Runner
pipeline выполняется на собственном runner(т.к в GitLab нужна карта зарубежная и телефон)
Установка и запуск:

```bash
mkdir C:\GitLab-Runner
cd C:\GitLab-Runner
Invoke-WebRequest -Uri "https://gitlab-runner-downloads.s3.amazonaws.com/latest/binaries/gitlab-runner-windows-amd64.exe" -OutFile gitlab-runner.exe
.\gitlab-runner.exe register --non-interactive --url https://gitlab.com --token glrt-<мой токен> --executor shell
.\gitlab-runner.exe verify
.\gitlab-runner.exe run
```


## Содержательные тесты

- **test_prepare_keeps_all** - prepare сохраняет все строки, схему и бинаризует таргет
- **test_split_size_and_stratification** - размер теста и стратификация из params.yaml
- **test_train_saves_model** - модель обучена с параметрами из конфига
- **test_evaluate_scores_the_model_from_train** - evaluate оценивает именно ту модель, которую сохранил train

Тесты работают на синтетическом датасете с теми же признаками

## Скриншоты

### 1. Успешный pipeline

CI/CD - Pipelines: все три job зелёные:

![pipeline](images/pipeline_HW-5.png)

### 2. GitLab experiment / run

Analyze > Model experiments > эксперимент `wine-quality-ci`: run `smoke-train <job id>`
с параметрами и метриками; на странице run — связь с CI job (pipeline, автор):

![experiment_run](images/experiment_run_HW-5.png)

### 3. Метрики и артефакты run'а

Параметры/метрики run'а и артефакты `model.pkl`, `metrics.json`, `eval.json`:

![run_artifacts](images/run_artifacts_HW-5.png)

### 4. Версия модели в Model registry

Deploy > Model registry > модель `wine-quality` > версия `0.1.0`:
метрики, описание использованного датасета и артефакты:

![model_registry](images/model_registry_HW-5.png)

## Теги

- `hw-5` — финальный коммит сдачи ДЗ-5
