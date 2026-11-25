"""Copy the first N customers (by sorted id) of every table into a new folder, for quick A/B runs."""
import sys
from pathlib import Path

import polars as pl

src, dst, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
scan = lambda t: pl.scan_parquet(str(src / t / "*.parquet"))
ids = scan("customer_profile").select("customer_id").sort("customer_id").head(n).collect()["customer_id"]
keep = {}
for t in sorted(p.name for p in src.iterdir() if p.is_dir()):
    cols = scan(t).collect_schema().names()
    if "customer_id" in cols:
        df = scan(t).filter(pl.col("customer_id").is_in(ids.implode())).collect()
    elif t == "fraud_case_snapshot":
        df = scan(t).filter(pl.col("alert_id").is_in(keep["fraud_case"]["alert_id"].implode())).collect()
    elif t == "collections_case_snapshot":
        df = scan(t).filter(pl.col("collection_case_id").is_in(
            keep["collections_case"]["collection_case_id"].implode())).collect()
    else:
        df = scan(t).collect()          # merchant dimension: whole table
    keep[t] = df
    (dst / t).mkdir(parents=True, exist_ok=True)
    df.write_parquet(dst / t / "part-0.parquet")
    print(f"{t:28s} {df.height:>10,}")
