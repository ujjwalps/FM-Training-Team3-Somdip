"""Print schema, row count and a sample row for every table in a folder of parquet tables."""
import sys
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

root = Path(sys.argv[1])
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    files = sorted(d.glob("*.parquet"))
    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    lf = pl.scan_parquet([str(f) for f in files])
    schema = lf.collect_schema()
    print(f"\n=== {d.name}  rows={rows:,}  files={len(files)}")
    for c, t in schema.items():
        print(f"    {c:40s} {t}")
    head = lf.head(2).collect()
    for r in head.iter_rows(named=True):
        print("    sample:", {k: (str(v)[:40] if v is not None else None) for k, v in r.items()})
