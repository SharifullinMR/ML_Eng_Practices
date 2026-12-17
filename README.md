# ДЗ 1. Воспроизводимый ML-проект.
# Качество вина (Wine Quality)

Учебный воспроизводимый ML-проект (ДЗ-1).

Задача: по химическим показателям предсказать, является ли красное вино «хорошим»
target - (quality >= 6).

## Датасет

- **Источник:** [Machine Learning Repository Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)
- Размер: 1599 строк (красное вино), 12 колонок, 11 признаков и таргет.
- Скрипт `src.get_data` скачивает данные с нуля по прямой ссылке.

## Установка

```bash
git clone https://github.com/SharifullinMR/ML_Eng_Practices.git
cd ml-project
uv sync
```

`uv sync` создаёт виртуальное окружение `.venv` и ставит точные зависимости из `uv.lock`.

## Загрузка данных

```bash
uv run python -m src.get_data
```

Скачиваетcя архив, конечный распакованный файл в  `data/raw/winequality-red.csv`
и проверяется файл (1599 строк, 12 колонок).

## Проверка кода командами

(если нужно run после коммита или в проекте настроен автоматически сам с git commit)

```bash
uv run pre-commit run --all-files
uv run ruff check .
```

## Обучение ML модели и её сохранение

```bash
uv run python -m src.train
```

Сохраненные модели и метрики
- `artifacts/model.pkl`  модель (StandardScaler + LogisticRegression)
- `artifacts/metrics.json`метрики текущего запуска (accuracy, F1, ROC AUC)

## Последовательность команд для проверки проекта:
```bash
cd %USERPROFILE%
git clone https://github.com/SharifullinMR/ML_Eng_Practices.git ML-project-check
cd ML-project-check
uv sync
uv run python -m src.get_data
uv run python -m src.train
```

### Если все отработало без ошибок, то можно удалить за собой:
```bash
cd %USERPROFILE%
rmdir /s /q ML-project-check
```


## Структура всего проекта после ДЗ №1

```
ml-project/
├── pyproject.toml          # зависимости и настройки Ruff
├── uv.lock                 # зафиксированные версии
├── .pre-commit-config.yaml # конфиг для pre-commit, запуск Ruff перед коммитом
├── src/
│   ├── get_data.py         # загрузка и валидация датасета
│   └── train.py            # обучение данных и сохранение модели/артефактов
├── data/raw/               # создаётся скриптом, лежат данные, в git не попадает
├── artifacts/              # создаётся скриптом, лежает различные артефакты, в git не попадает
└── reports/hw-1.md         # отчёт по ДЗ-1
```

# ДЗ 2. Версионирование данных

### Что проделано:
 Версионирование и воспроизводимая подготовку датасета, выбранного в ДЗ 1, с помощью DVC.

- Сырые данные хранятся в DVC-кэше и remote, в Git попадают только (`dvc.yaml`, `dvc.lock`).
- remote настроен локально (`.dvc/config`), без секретов.
- Две версии данных: `data-v1` (красное вино, 1599 строк) и`data-v2` (белое вино, 4898 строк).

## Установка и запуск

```bash
git clone https://github.com/SharifullinMR/ML_Eng_Practices.git
cd ML_Eng_Practices
```
```bash
#зависимости
uv sync
```
```bash
#восстановить данные из DVC remote
uv run dvc pull
```
```bash
# воспроизвести пайплайн: get_data, prepare, train
uv run dvc repro
```
```bash
#проверка кода
uv run pre-commit run --all-files
uv run ruff check .
```

##

## Новая/Обновленная структура всего проекта после ДЗ №2
```
ml-project/
├── pyproject.toml # зависимости и настройки Ruff
├── uv.lock # зафиксированные версии
├── .pre-commit-config.yaml # конфиг для pre-commit, запуск Ruff перед коммитом
├── dvc.yaml # этапы пайплайна: get_data -> prepare -> train
├── dvc.lock # хэши данных/параметров
├── params.yaml # параметры этапов (data.version, prepare., train.)
├── .dvc/ # конфиг DVC и remote
├── src/
│ ├── get_data.py # загрузка red/white по data.version
│ ├── prepare.py # обучение данных и сохранение модели/артефактов
│ └── train.py # обучение, artifacts/model.pkl, metrics.json
├── data/
│ ├── README.md # источник, признаки, target, версии
│ ├── raw/ # DVC output, в Git не попадает
│ └── prepared/ # DVC output, в Git не попадает
├── artifacts/ # model.pkl, metrics.json (DVC output)
└── reports/
    ├── hw-1.md # отчёт по ДЗ-1
    ├── hw-2.md # отчёт по ДЗ-2
    └── images/ # скриншоты по домашним работам

```

## Промужеточный итог после двух ДЗ

- ДЗ-1: [tag `hw-1`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-1), отчёт в [`reports/hw-1.md`](reports/hw-1.md)
- ДЗ-2: [tag `hw-2`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-2), отчёт в [`reports/hw-2.md`](reports/hw-2.md)

# ДЗ 3. Трекинг экспериментов (MLflow)

### Что проделано:
 Трекинг экспериментов на подготовленной версии датасета (data-v2, белое вино) из ДЗ-2.

- src/experiments.py: один запуск создаёт три run в локальном MLflow
  baseline (LogisticRegression, модель из ДЗ 1/2) и две новых (RandomForest, GradientBoosting).
- Для каждого run записаны параметры, метрики (accuracy, f1, precision, recall, ROC AUC),
  модель и теги: data version, git_commit, train_md/test_md5
- Локальный MLflow: данные в mlflow.db, артефакты моделей в mlruns/
  Оба пути в .gitignore, в Git не попадают.

## Установка и запуск

```bash
uv sync
```
```bash
#восстановить данные из DVC remote (как в ДЗ 2)
uv run dvc pull
```

```bash
#создать все три эксперимента одной командой
uv run python -m src.experiments
```
```bash
#открыть MLflow UI
uv run mlflow ui
```

UI: [http://127.0.0.1:5000](http://127.0.0.1:5000), эксперимент `wine-quality-hw3`.

## Проверка кода

```bash
uv run pre-commit run --all-files
uv run ruff check .
```

## Обновленная структура всего проекта после ДЗ №3

```
ml-project/
├── pyproject.toml # зависимости и настройки Ruff
├── uv.lock # зафиксированные версии
├── .pre-commit-config.yaml # конфиг для pre-commit, запуск Ruff перед коммитом
├── dvc.yaml # этапы пайплайна: get_data -> prepare -> train
├── dvc.lock # хэши данных/параметров
├── params.yaml # параметры этапов (data.version, prepare., train.)
├── .dvc/ # конфиг DVC и remote
├── src/
│ ├── get_data.py # загрузка red/white по data.version
│ ├── prepare.py # обучение данных и сохранение модели/артефактов
│ └── train.py # обучение, artifacts/model.pkl, metrics.json
│ └── experiments.py # baseline + 2 изменения, трекинг в MLflow
├── data/
│ ├── README.md # источник, признаки, target, версии
│ ├── raw/ # DVC output, в Git не попадает
│ └── prepared/ # DVC output, в Git не попадает
├── artifacts/ # model.pkl, metrics.json (DVC output)
├── mlflow.db              # локальный MLflow , в Git не попадает
├── mlruns/                # артефакты моделей MLflow, в Git не попадает
└── reports/
    ├── hw-1.md # отчёт по ДЗ-1
    ├── hw-2.md # отчёт по ДЗ-2
    ├── hw-3.md # отчёт по ДЗ-3
    └── images/ # скриншоты по домашним работам
```

## Итог по трём ДЗ

- ДЗ-1: [tag `hw-1`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-1), отчёт в [`reports/hw-1.md`](reports/hw-1.md)
- ДЗ-2: [tag `hw-2`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-2), отчёт в [`reports/hw-2.md`](reports/hw-2.md)
- ДЗ-3: [tag `hw-3`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-3), отчёт в [`reports/hw-3.md`](reports/hw-3.md)

# ДЗ 4. Автоматизация ML-пайплайна

### Что проделано:
 Загрузка данных, подготовка, обучение и оценка модели объединены в один DVC-пайплайн.

- Пайплайн занесён в dvc.yaml: get_data - prepare - train - evaluate. Добавлен этап evaluate
- Параметры модели вынесены в yaml
- src/evaluate рассчитает метрики модели на тестовой выборке и сохраняет в reports/eval.json.
- uv run dvc repro без изменений ничего не пересчитывает, при изменении параметра
  перезапускаются только зависящие от него этапы.

## Установка и запуск

```bash
uv sync
```
```bash
#восстановить данные из DVC remote (как в ДЗ 2)
uv run dvc pull
```
```bash
#граф пайплайна
uv run dvc dag
```
```bash
#весь пайплайн одной командой первыый запуск, когда ещё ни разу их не было
uv run dvc repro
```
```bash
#опция как выполнить все этапы заново принудительно даже если ничего не поменялось
uv run dvc repro -f
```
```bash
#метрики этапов train и evaluate
uv run dvc metrics show
```

## Проверка кода

```bash
uv run pre-commit run --all-files
```

## Обновленная структура всего проекта после ДЗ №4

```
ml-project/
├── pyproject.toml # зависимости и настройки Ruff
├── uv.lock # зафиксированные версии
├── .pre-commit-config.yaml # конфиг для pre-commit, запуск Ruff перед коммитом
├── dvc.yaml # этапы пайплайна: get_data -> prepare -> train -> evaluate
├── dvc.lock # хэши данных/параметров
├── params.yaml # параметры этапов (data.version, prepare., train, evaluate)
├── .dvc/ # конфиг DVC и remote
├── src/
│ ├── get_data.py # загрузка red/white по data.version
│ ├── prepare.py # подготовка данных и сохранение модели/артефактов
│ └── train.py # обучение, artifacts/model.pkl, metrics.json
│ └── experiments.py # baseline + 2 изменения, трекинг в MLflow
| └── evaluate.py # оценка модели, report/eval.json
├── data/
│ ├── README.md # источник, признаки, target, версии
│ ├── raw/ # DVC output, в Git не попадает
│ └── prepared/ # DVC output, в Git не попадает
├── artifacts/ # model.pkl, metrics.json (DVC output)
├── mlflow.db              # локальный MLflow , в Git не попадает
├── mlruns/                # артефакты моделей MLflow, в Git не попадает
└── reports/
    ├── hw-1.md # отчёт по ДЗ-1
    ├── hw-2.md # отчёт по ДЗ-2
    ├── hw-3.md # отчёт по ДЗ-3
    ├── hw-3.md # отчёт по ДЗ-4
    ├── eval.json # метрики этапа evaluate
    └── images/ # скриншоты по домашним работам
```

## Итог по четырем ДЗ

- ДЗ-1: [tag `hw-1`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-1), отчёт в [`reports/hw-1.md`](reports/hw-1.md)
- ДЗ-2: [tag `hw-2`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-2), отчёт в [`reports/hw-2.md`](reports/hw-2.md)
- ДЗ-3: [tag `hw-3`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-3), отчёт в [`reports/hw-3.md`](reports/hw-3.md)
- ДЗ-4: [tag `hw-4`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-4), отчёт в [`reports/hw-4.md`](reports/hw-4.md)

# ДЗ 5. CI для ML-проекта

### Что проделано:
 Настроен GitLab CI проверки и короткое обучение датасета выполняются автоматически при каждом push

- .gitlab-ci.yml: три job lint, test, smoke-train
- lint это uv run pre-commit run --all-files, test  это uv run pytest
- smoke-train это uv run dvc repro и  uv run python -m src.smoke_train
- metrics.json и eval.json сохраняются как artifacts
- pipeline выполняется на собственном GitLab Runner(т.к в GitLab иначе нужно подтверждать номер и ещё карту зарубежную) на локальной машине:
- Тесты tests/ 4 теста для данных - полнота данных и обучение и для обучения - воспроизводимость обучения и оценки модели

## Собственный GitLab Runner

pipeline выполняется на собственном runner.
Установка и запуск:

```bash
mkdir C:\GitLab-Runner
cd C:\GitLab-Runner
Invoke-WebRequest -Uri "https://gitlab-runner-downloads.s3.amazonaws.com/latest/binaries/gitlab-runner-windows-amd64.exe" -OutFile gitlab-runner.exe
.\gitlab-runner.exe register --non-interactive --url https://gitlab.com --token glrt-<мой токен> --executor shell
.\gitlab-runner.exe verify
.\gitlab-runner.exe run
```

## Локальный запуск тех же команд

```bash
uv sync
uv run pre-commit run --all-files
uv run pytest -v
uv run dvc repro
```

## Последний успешный pipeline

- https://gitlab.com/SharifullinMR/ml_eng_practices/-/pipelines/3213266349

## Обновленная структура всего проекта после ДЗ №5
```
ml-project/
├── pyproject.toml          # зависимости, настройки Ruff + конфиг pytest
├── uv.lock                 # зафиксированные версии
├── .pre-commit-config.yaml # конфиг для pre-commit, запуск Ruff перед коммитом
├── .gitattributes          # reports/eval.json
├── .gitlab-ci.yml          # pipeline GitLab CI
├── dvc.yaml                # этапы пайплайна: get_data -> prepare -> train -> evaluate
├── dvc.lock                # хэши данных/параметров
├── params.yaml             # параметры этапов (data.version, prepare., train, evaluate)
├── .dvc/                   # конфиг DVC и remote
├── src/
│ ├── get_data.py           # загрузка red/white по data.version
│ ├── prepare.py            # подготовка данных: бинаризация таргета, сплит train/test
│ ├── train.py              # обучение, artifacts/model.pkl, metrics.json
│ ├── experiments.py        # baseline + 2 изменения, трекинг в локальном MLflow
│ ├── evaluate.py           # оценка модели, reports/eval.json
│ └── smoke_train.py        # run в GitLab MLflow + версия 0.1.0 в Model registry
├── tests/                  # тесты для
│ ├── conftest.py           #   синтетический датасет
│ ├── test_data.py          #   2 теста этапа prepare
│ └── test_train.py         #   2 теста этапов train и evaluate
├── data/
│ ├── README.md             # источник, признаки, target, версии
│ ├── raw/                  # DVC output, в Git не попадает
│ └── prepared/             # DVC output, в Git не попадает
├── artifacts/              # model.pkl, metrics.json
├── mlflow.db               # локальный MLflow (ДЗ-3), в Git не попадает
├── mlruns/                 # артефакты моделей MLflow, в Git не попадает
└── reports/
    ├── hw-1.md             # отчёт по ДЗ-1
    ├── hw-2.md             # отчёт по ДЗ-2
    ├── hw-3.md             # отчёт по ДЗ-3
    ├── hw-4.md             # отчёт по ДЗ-4
    ├── hw-5.md             # отчёт по ДЗ-5
    ├── eval.json           # метрики этапа evaluate
    └── images/             # скриншоты по домашним работам
```

## Итог по пяти ДЗ

- ДЗ-1: [tag `hw-1`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-1), отчёт в [`reports/hw-1.md`](reports/hw-1.md)
- ДЗ-2: [tag `hw-2`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-2), отчёт в [`reports/hw-2.md`](reports/hw-2.md)
- ДЗ-3: [tag `hw-3`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-3), отчёт в [`reports/hw-3.md`](reports/hw-3.md)
- ДЗ-4: [tag `hw-4`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-4), отчёт в [`reports/hw-4.md`](reports/hw-4.md)
- ДЗ-5: [tag `hw-5`](https://github.com/SharifullinMR/ML_Eng_Practices/tree/hw-5), отчёт в [`reports/hw-5.md`](reports/hw-5.md)
