"""Сэмпл для отладки на слабой машине: доля пользователей с полной историей и их вакансии.

    python scripts/make_sample.py data/full data/sample 0.05

Пользователи отбираются по хэшу user_id, поэтому сэмпл детерминированный, а один
и тот же пользователь попадает и в train, и в test.

Результат в <out_dir>:
    train.pq, test.pq   — сессии отобранных пользователей в исходном формате
    vacancies_meta.pq   — вакансии из этих сессий без description
    vacancies_text.pq   — vacancy_id, name, description
"""
import os
import sys

import duckdb
import polars as pl

SEED = 42
THREADS = int(os.environ.get("DUCKDB_THREADS", "2"))
MEMORY = os.environ.get("DUCKDB_MEMORY", "1500MB")


def main(full: str, out: str, frac: float) -> None:
    os.makedirs(out, exist_ok=True)
    keep = pl.col("user_id").hash(seed=SEED) % round(1 / frac) == 0
    train = pl.scan_parquet(f"{full}/hh_recsys_train_hh.pq").filter(keep).collect()
    test = pl.scan_parquet(f"{full}/hh_recsys_test_hh.pq").filter(keep).collect()
    train.write_parquet(f"{out}/train.pq")
    test.write_parquet(f"{out}/test.pq")
    for name, df in (("train", train), ("test", test)):
        print(f"{name}: сессий {df.height}, пользователей {df['user_id'].n_unique()}, "
              f"действий {df['vacancy_id'].list.len().sum()}")

    ids = pl.concat([train["vacancy_id"].explode(), test["vacancy_id"].explode()]).unique().to_frame("vacancy_id")
    del train, test

    # Файл вакансий читает только DuckDB >= 2.0, см. scripts/clean_vacancies.py
    tmp = f"{out}/_vacancies_tmp.pq"
    con = duckdb.connect()
    con.execute(f"SET threads={THREADS}; SET memory_limit='{MEMORY}'; SET preserve_insertion_order=false")
    con.register("ids", ids.to_arrow())
    con.execute(f"""
        COPY (SELECT v.* FROM read_parquet('{full}/hh_recsys_vacancies.pq') v
              SEMI JOIN ids USING (vacancy_id))
        TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
    """)
    lf = pl.scan_parquet(tmp)
    lf.drop("description").sink_parquet(f"{out}/vacancies_meta.pq", compression="zstd")
    lf.select("vacancy_id", "name", "description").sink_parquet(f"{out}/vacancies_text.pq", compression="zstd")
    os.remove(tmp)
    n = pl.scan_parquet(f"{out}/vacancies_meta.pq").select(pl.len()).collect().item()
    print(f"вакансий: {n} из {ids.height} запрошенных")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.05)
