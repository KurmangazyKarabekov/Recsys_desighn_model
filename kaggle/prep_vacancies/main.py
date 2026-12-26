# Пересохраняет hh_recsys_vacancies.pq (записан не по спецификации parquet) в два чистых файла.
# Нужен DuckDB >= 2.0: версия 1.3.2 из образа Kaggle падает на этом файле с segfault.
import os, shutil, subprocess, sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "duckdb"], check=True)
import duckdb, polars as pl
print("duckdb", duckdb.__version__)
assert int(duckdb.__version__.split(".")[0]) >= 2

SRC = "/kaggle/input/datasets/kazahkshogun/hh-data/hh_recsys_vacancies.pq"
TMP = "/tmp/hh/vac.pq"
OUT = "/kaggle/working"
os.makedirs("/tmp/hh", exist_ok=True)
shutil.copyfile(SRC, TMP)  # с сетевого диска читать напрямую очень медленно

duckdb.execute(f"""COPY (SELECT * EXCLUDE (description) FROM read_parquet('{TMP}'))
    TO '{OUT}/vacancies_meta.pq' (FORMAT parquet, COMPRESSION zstd)""")
duckdb.execute(f"""COPY (SELECT vacancy_id, name, description FROM read_parquet('{TMP}'))
    TO '{OUT}/vacancies_text.pq' (FORMAT parquet, COMPRESSION zstd)""")

for f in ["vacancies_meta.pq", "vacancies_text.pq"]:
    lf = pl.scan_parquet(f"{OUT}/{f}")
    n, u = lf.select(pl.len(), pl.col("vacancy_id").n_unique()).collect().row(0)
    print(f, "rows", n, "unique ids", u, "cols", lf.collect_schema().names(), round(os.path.getsize(f"{OUT}/{f}") / 1e6), "MB")
    assert n == u == 2734129
