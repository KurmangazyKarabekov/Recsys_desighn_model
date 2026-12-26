# hh-recsys

Двухстадийная рекомендательная система на данных hh.ru: генерация кандидатов и ранжирование вакансий для соискателя. Учебный проект для подготовки к собеседованиям по рекомендательным системам и поиску.

## Задача

По истории действий пользователя за 1–14 ноября 2023 предсказать вакансии, с которыми он провзаимодействует в сессии на следующей неделе (15–21 ноября).

## Данные

Kaggle-датасет [`kazahkshogun/hh-data`](https://www.kaggle.com/datasets/kazahkshogun/hh-data), 2,25 GB.

| Файл | Строк | Содержимое |
|---|---|---|
| `hh_recsys_train_hh.pq` | 3 463 064 сессии | 21,5 млн действий, 882 409 пользователей, 1 458 353 вакансии |
| `hh_recsys_test_hh.pq` | 83 189 сессий | по одной сессии на пользователя |
| `hh_recsys_vacancies.pq` | 2 734 129 вакансий | название, описание (HTML), навыки, зарплата, регион, занятость, график, опыт |
| `hh_recsys_sample.pq` | 83 189 | пример формата предсказаний |

Одна строка train/test — сессия: `user_id`, `session_id` и три параллельных списка `vacancy_id`, `action_type`, `action_dt`.

## Установка

Нужен Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt
```

PyTorch в `requirements.txt` не входит: он нужен только для эмбеддингов и нейросетевых моделей, версию подбирают под драйвер GPU.

## Загрузка данных

1. Создайте токен на kaggle.com (Settings → API) и сохраните его в `~/.kaggle/access_token` с правами `600`.
2. Скачайте датасет:

```bash
.venv/bin/kaggle datasets download kazahkshogun/hh-data -p data/full --unzip
```

3. Пересохраните файл вакансий в чистый parquet:

```bash
.venv/bin/python scripts/clean_vacancies.py data/full/hh_recsys_vacancies.pq data/prepared
```

Шаг 3 обязателен: исходный `hh_recsys_vacancies.pq` записан не по спецификации parquet, и polars с pyarrow его не читают (см. «Известные проблемы»). На выходе два файла: `vacancies_meta.pq` (96 MB, всё кроме описаний) и `vacancies_text.pq` (1,7 GB, названия и описания).

## Сэмпл для слабой машины

Если памяти меньше 8 GB, работайте на сэмпле — доле пользователей с полной историей:

```bash
.venv/bin/python scripts/make_sample.py data/full data/sample 0.05
```

Сэмпл 5%: 44 106 пользователей, 1,1 млн действий, 379 352 вакансии, 325 MB. Пересборка занимает около двух минут и 2 GB памяти. ALS и LightGBM-ранкер на нём обучаются на двух ядрах за минуту в пределах 1,5 GB.

В тесте сэмпла всего 4 256 сессий, метрики на нём шумные. Гипотезы сравнивайте на holdout, вырезанном из train.

## Структура

```
scripts/
  clean_vacancies.py   пересохранение файла вакансий в чистый parquet
  make_sample.py       сборка сэмпла пользователей
kaggle/
  prep_vacancies/      Kaggle-ноутбук: чистые файлы вакансий как подключаемый вывод
notebooks/             рабочие ноутбуки
data/                  не в репозитории
  full/                исходные файлы с Kaggle
  prepared/            чистые файлы вакансий и производные таблицы
  sample/              сэмпл
```

## План

1. Подготовка и EDA: длинный формат интеракций с числовыми id, разбор таргета и распределений.
2. Валидация: временной сплит train, метрики recall@k, MRR, NDCG.
3. Генерация кандидатов: популярное, co-occurrence, ALS / item2item, two-tower с ANN-поиском.
4. Ранжирование: LightGBM / CatBoost ranker, сбор обучающей выборки без утечек.

## Запуск на общих и слабых машинах

**Общий сервер с GPU.** Ограничьте потоки и выберите свою карту до запуска Python или Jupyter:

```bash
export CUDA_VISIBLE_DEVICES=2      # номер своей карты
export POLARS_MAX_THREADS=32
export OMP_NUM_THREADS=32
export OPENBLAS_NUM_THREADS=1      # требование implicit
export DUCKDB_THREADS=32 DUCKDB_MEMORY=16GB
```

**Машина, где нельзя занимать всю память.** Запускайте с жёстким лимитом — при превышении упадёт ваш процесс, а не соседние:

```bash
systemd-run --user --scope -p MemoryMax=2500M -p MemorySwapMax=0 .venv/bin/jupyter lab
```

## Известные проблемы

- **Файл вакансий не читается.** `hh_recsys_vacancies.pq` содержит несколько dictionary-страниц в одном column chunk. pyarrow отвечает `Column cannot have more than one dictionary`, polars — `File out of specification`, DuckDB 1.3.2 падает с segfault. Читает только DuckDB 2.0 и новее; `scripts/clean_vacancies.py` проверяет версию.
- **На Kaggle стоит DuckDB 1.3.2.** В ноутбуке падение выглядит как «Kernel Restarting». Либо включите Internet и обновите DuckDB с перезапуском ядра, либо подключите готовые файлы из вывода ноутбука `kazahkshogun/hh-prep-vacancies` (Add Input → Notebooks).
- **Чтение с `/kaggle/input` медленное.** Датасет смонтирован по сети: train читается 446 секунд напрямую и 3,6 секунды после `shutil.copyfile` в `/tmp`.
