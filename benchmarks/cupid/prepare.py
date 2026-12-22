"""Run with DuckDB installed and the official CUPID test parquet."""
import hashlib
import sys
from pathlib import Path
import duckdb

if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    expected = "6d68af09f7fbe52df0a3bd621604104696d0f481f166be5c06dd65bbb089aaae"
    if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
        raise ValueError("Different CUPID version. Check schema and labels before rerunning.")
    records = duckdb.execute("select to_json(t) from read_parquet(?) t", [str(src)]).fetchall()
    assert len(records) == 756
    dst.write_text("".join(r[0] + "\n" for r in records), encoding="utf-8")
