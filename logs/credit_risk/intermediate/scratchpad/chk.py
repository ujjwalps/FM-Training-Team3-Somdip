import polars as pl
E="/home/somdip.sen/FM-Training-Team3-Somdip/data/intake_out_10k/events.parquet"
ev=pl.scan_parquet(E)
def field(n): return pl.col("fields").list.eval(pl.element().filter(pl.element().struct.field("key")==n).struct.field("value")).list.first()
ids=["CIN0009926062","CIN0009920419","CIN0009927053"]
d=(ev.filter(pl.col("user_id").is_in(ids)&pl.col("source").is_in(["transaction","communication"]))
   .select("user_id","ts","source",field("days_delinquent").alias("dpd"),field("dpd_at_action").alias("dpa"),field("product_status").alias("st"),field("product_type").alias("pt"))
   .filter(pl.col("dpd").is_not_null()|pl.col("dpa").is_not_null()|pl.col("st").is_not_null()).sort("user_id","ts").collect())
pl.Config.set_tbl_rows(400)
for u in ids:
    x=d.filter(pl.col("user_id")==u)
    print(u); print(x.filter((pl.col("ts")>pl.datetime(2025,9,1))))
