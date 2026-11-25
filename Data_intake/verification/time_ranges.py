"""Min/max/null counts of every date/datetime column, per table (reads only those columns)."""
import sys
from pathlib import Path

import polars as pl

root = Path(sys.argv[1])
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    lf = pl.scan_parquet([str(f) for f in sorted(d.glob("*.parquet"))])
    sch = lf.collect_schema()
    tcols = [c for c, t in sch.items() if t == pl.Date or isinstance(t, pl.Datetime)]
    if not tcols:
        continue
    aggs = []
    for c in tcols:
        aggs += [pl.col(c).min().cast(pl.String).alias(f"{c}|min"), pl.col(c).max().cast(pl.String).alias(f"{c}|max"),
                 pl.col(c).null_count().alias(f"{c}|nulls")]
    r = lf.select(aggs).collect().row(0, named=True)
    n = lf.select(pl.len()).collect().item()
    print(f"\n=== {d.name} ({n:,} rows)")
    for c in tcols:
        print(f"    {c:32s} {str(r[c+'|min'])[:19]:20s} -> {str(r[c+'|max'])[:19]:20s} nulls={r[c+'|nulls']:,}")
