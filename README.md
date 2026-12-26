# hh-recsys

A two-stage recommender system on hh.ru data: candidate generation and ranking of job vacancies for job seekers. A study project for preparing for recommender systems and search interviews.

## Task

Given a user's actions from November 1–14, 2023, predict the vacancies they will interact with in a session during the following week (November 15–21).

## Data

The hh.ru dataset consists of four parquet files, 2.25 GB in total.

| File | Rows | Contents |
|---|---|---|
| `hh_recsys_train_hh.pq` | 3,463,064 sessions | 21.5M actions, 882,409 users, 1,458,353 vacancies |
| `hh_recsys_test_hh.pq` | 83,189 sessions | one session per user |
| `hh_recsys_vacancies.pq` | 2,734,129 vacancies | title, description (HTML), skills, salary, region, employment type, schedule, experience |
| `hh_recsys_sample.pq` | 83,189 | example of the prediction format |

Each row of train/test is a session: `user_id`, `session_id`, and three parallel lists `vacancy_id`, `action_type`, `action_dt`.

## Installation

Requires Python 3.12+.

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt
```

PyTorch is not in `requirements.txt`: it is only needed for embeddings and neural models, and the version depends on the GPU driver.

## Data preparation

1. Put the four dataset files into `data/full/`.
2. Re-save the vacancies file as clean parquet:

```bash
.venv/bin/python scripts/clean_vacancies.py data/full/hh_recsys_vacancies.pq data/prepared
```

Step 2 is required: the original `hh_recsys_vacancies.pq` does not follow the parquet specification, so polars and pyarrow cannot read it. The script needs DuckDB 2.0 or newer and produces two files: `vacancies_meta.pq` (96 MB, everything except descriptions) and `vacancies_text.pq` (1.7 GB, titles and descriptions).

## Sample for a low-memory machine

With less than 8 GB of RAM, work on a sample — a fraction of users with their full history:

```bash
.venv/bin/python scripts/make_sample.py data/full data/sample 0.05
```

The 5% sample has 44,106 users, 1.1M actions, and 379,352 vacancies, and takes 325 MB. Building it takes about two minutes and 2 GB of memory. ALS and a LightGBM ranker train on it in about a minute on two cores within 1.5 GB.

The sample's test set has only 4,256 sessions, so metrics on it are noisy. Compare hypotheses on a holdout cut from train.

## Structure

```
scripts/
  clean_vacancies.py   re-saves the vacancies file as clean parquet
  make_sample.py       builds the user sample
notebooks/             working notebooks
data/                  not in the repository
  full/                source dataset files
  prepared/            clean vacancies files and derived tables
  sample/              the sample
```

## Plan

1. Preparation and EDA: long-format interactions with numeric ids, analysis of the target and distributions.
2. Validation: time-based split of train; recall@k, MRR, NDCG.
3. Candidate generation: popularity, co-occurrence, ALS / item2item, two-tower with ANN search.
4. Ranking: LightGBM / CatBoost ranker, building the training set without leakage.

## Running on shared and low-memory machines

**Shared GPU server.** Limit threads and select your GPU before starting Python or Jupyter:

```bash
export CUDA_VISIBLE_DEVICES=2      # index of your GPU
export POLARS_MAX_THREADS=32
export OMP_NUM_THREADS=32
export OPENBLAS_NUM_THREADS=1      # required by implicit
export DUCKDB_THREADS=32 DUCKDB_MEMORY=16GB
```

**A machine where you must not use all the memory.** Run with a hard limit, so that your process fails instead of its neighbours when the limit is exceeded:

```bash
systemd-run --user --scope -p MemoryMax=2500M -p MemorySwapMax=0 .venv/bin/jupyter lab
```
