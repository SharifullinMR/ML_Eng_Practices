# Отчёт HW 4. Автоматизация ML-пайплайна

## Что сделано

- Загрузка данных, подготовка, обучение и оценка объединены в один DVC-пайплайн через dvc.yaml:
  `get_data - prepare - train - evaluate`, в конец добавлен этап evaluate
  (скрипт src/evaluate.py).
- Параметры вынесены в params.yaml
- uv run dvc repro запускает весь пайплайн одной командой. Без изменений ни один этап не выполняется.

evaluate берёт модель, сохранённую этапом train, и тестовую выборку этапа prepare,
считает метрики при пороге из params.yaml и сохраняет в reports/eval.json

## Запуск

```bash
uv run dvc dag            # граф пайплайна
uv run dvc repro          # весь пайплайн
uv run dvc metrics show   # метрики всех этапов
```
## Скриншоты
### 1. Граф пайплайна

Вывод **uv run dvc dag**, граф из dvc.yaml

![DVC_DAG](images/DVC_DAG_HW-4.png)

### 2. Первый запуск

**uv run dvc repro -f** выполняет все этапы подряд в порядке графа

![first_run](images/first_run_HW-4.png)

### 3. Запуск из cache

Повторный **uv run dvc repro** без изменений, ни один этап не выполняется, модель не переобучается

![cache_run](images/cache_run_HW-4.png)

### 4. Пересчёт после изменения параметров

#### 4.1 В params.yaml изменён параметр модели train.max_iter с 1000 на 500 и затем запущен **uv run dvc repro**

Перезапустились только train (изменился его параметр) и evaluate, чтобы получить метрики после нового обучения

![rerun_param_parameters](images/rerun_param_v1_HW-4.png)

#### 4.2 Изменим набор данных с белого вина на красное в params.yaml data.version на 1

Перезапустится с этим prepare, train, evaluete т.к новый набор данных и его нужно обработать, обучить и посчитать метрики

![rerun_param_data](images/rerun_param_v2_HW-4.png)

## Теги

- `hw-4` - финальный коммит сдачи ДЗ-4
