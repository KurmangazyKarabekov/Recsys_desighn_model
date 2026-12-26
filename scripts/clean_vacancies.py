"""Пересохраняет hh_recsys_vacancies.pq в два чистых parquet-файла.

Исходный файл записан не по спецификации parquet (несколько dictionary-страниц
в одном column chunk): pyarrow и polars падают с ошибкой, DuckDB < 2.0 — с segfault.

    python scripts/clean_vacancies.py data/full/hh_recsys_vacancies.pq data/prepared

Результат:
    vacancies_meta.pq  — все колонки, кроме description (~96 MB)
    vacancies_text.pq  — vacancy_id, name, description (~1.7 GB)
"""
import os
import sys

import duckdb

THREADS = int(os.environ.get("DUCKDB_THREADS", "4"))
MEMORY = os.environ.get("DUCKDB_MEMORY", "4GB")


def main(src: str, out: str) -> None:
    if int(duckdb.__version__.split(".")[0]) < 2:
        sys.exit(f"Нужен DuckDB >= 2.0, установлен {duckdb.__version__}: на этом файле он упадёт")
    os.makedirs(out, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET threads={THREADS}; SET memory_limit='{MEMORY}'; SET preserve_insertion_order=false")
    con.execute(f"""
        COPY (SELECT * EXCLUDE (description) FROM read_parquet('{src}'))
        TO '{out}/vacancies_meta.pq' (FORMAT parquet, COMPRESSION zstd)
    """)
    con.execute(f"""
        COPY (SELECT vacancy_id, name, description FROM read_parquet('{src}'))
        TO '{out}/vacancies_text.pq' (FORMAT parquet, COMPRESSION zstd)
    """)
    for name in ("vacancies_meta.pq", "vacancies_text.pq"):
        n, u = con.execute(
            f"SELECT count(*), count(DISTINCT vacancy_id) FROM read_parquet('{out}/{name}')"
        ).fetchone()
        print(f"{name}: строк {n}, уникальных vacancy_id {u}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
