# Отчёт HW 2. Версионирование данных

## Что сделано
- Инициализирован DVC, настроен локальный remote `storage`.
- Три этапа в `dvc.yaml`: `get_data и prepare и train`.
- Две версии данных: `data-v1` (красное вино, 1599 строк), `data-v2` (белое, 4898 строк).
- Параметры в `params.yaml`, `dvc.lock` фиксирует хэши и параметры.
- `dvc push` / `dvc pull` работают по remote


## Скриншоты  показаны DVC DAG, remote без секретов, status и восстановление двух версий данных
### 1. DVC DAG
![DVC_DAG](images/success_DVC_DAG_HW-2.png)

### 2. Remote без секретов
Конфиг `.dvc/config` (локальный путь, токенов нет):
![no_secrets](images/remote_no_secrets_HW-2.png)

### 3. status
Чистый статус и измененный по version данных, то есть статус с data version 1, потом после смены на data.version: 1 на 2, видно, что есть изменения  и откат на 1 назад
![DVC_status](images/DVC_status_HW-2.png)


### 4. Восстановление двух версий данных
**data-v1: красное вино:**

```bash
git checkout data-v1
uv run dvc checkout
uv run python -c "import pandas as pd; print(pd.read_csv('data/raw/winequality-red.csv', sep=';').shape)"
```
![version_datav1](images/version_recovery_v1_HW-2.png)

**data-v2: белое вино:**

```bash
git checkout data-v2
uv run dvc checkout
uv run python -c "import pandas as pd; print(pd.read_csv('data/raw/winequality-red.csv', sep=';').shape)"
```

![version_datav2](images/version_recovery_v2_HW-2.png)

## Теги

- `data-v1` - красное вино
- `data-v2` - белое вино
- `hw-2` - финальный коммит сдачи ДЗ-2
