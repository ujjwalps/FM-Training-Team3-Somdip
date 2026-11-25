"""V5: one customer's raw rows vs their events - counts per table and one txn row field by field."""
import sys
from pathlib import Path

import polars as pl

src, out, cid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ev = pl.scan_parquet(out / "events.parquet").filter(pl.col("user_id") == cid).collect()
print(f"{cid}: {ev.height:,} events; by source:", dict(ev.group_by("source").len().iter_rows()))
txn = (pl.scan_parquet(str(src / "txn_event" / "*.parquet")).filter(pl.col("customer_id") == cid)
         .sort("record_available_timestamp", "txn_event_id").collect())
inter = pl.scan_parquet(str(src / "interaction_event" / "*.parquet")).filter(pl.col("customer_id") == cid).select(pl.len()).collect().item()
print(f"raw txn rows {txn.height:,}, raw interaction rows {inter:,}")
row = txn.row(0, named=True)
e = ev.filter((pl.col("source") == "transaction") & (pl.col("ts") == row["record_available_timestamp"])).row(0, named=True)
fields = {d["key"]: d["value"] for d in e["fields"]}
print("first txn row  ts:", row["record_available_timestamp"], "| event ts:", e["ts"])
for k in ("amount", "category", "decision", "txn_channel", "transaction_type", "is_fraud_flagged"):
    print(f"   {k:18s} raw={row[k]!s:12s} event={fields.get(k)}")
print("   dropped ids absent:", all(k not in fields for k in ("txn_event_id", "merchant_id", "event_timestamp")))
print("   event keys in order:", list(fields))
