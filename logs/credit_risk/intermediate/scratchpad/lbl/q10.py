import polars as pl
from datetime import datetime
pl.Config.set_tbl_rows(60)
S='/tmp/claude-1011/s/405217226457/scratchpad/lbl/'
d = pl.read_parquet(S+'tx.parquet').with_columns(pl.col("days_delinquent").cast(pl.Int64).alias("dpd"))
print("dpd rows on 2025-10-01:", d.filter((pl.col("ts")==datetime(2025,10,1))&pl.col("dpd").is_not_null()).height, "customers", d.filter((pl.col("ts")==datetime(2025,10,1))&pl.col("dpd").is_not_null())["user_id"].n_unique())
print("product_type rows (=first snapshot per product):", d["product_type"].drop_nulls().len(), " status rows on first date:", d.filter((pl.col("ts")==datetime(2025,10,1))&pl.col("product_status").is_not_null()).height)
p = pl.read_parquet('data/intake_out_10k/profiles.parquet')
print(p.schema)
a = p.select("user_id","attributes").explode("attributes").unnest("attributes")
print(a.group_by("key").agg(pl.len(), pl.col("value").n_unique().alias("nuniq")).sort("key"))
