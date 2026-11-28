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
git clone https://github.com/SharifullinMR/ml-project.git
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
git clone https://github.com/USERNAME/ml-project.git ML-project-check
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
