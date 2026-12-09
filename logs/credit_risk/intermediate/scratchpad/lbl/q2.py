import polars as pl
pl.Config.set_tbl_rows(80); pl.Config.set_fmt_str_lengths(50)
ev = pl.scan_parquet('data/intake_out_10k/events.parquet')
def field(name):
    return (pl.col("fields").list.eval(pl.element().filter(pl.element().struct.field("key") == name)
                                       .struct.field("value")).list.first())
def has(name):
    return pl.col("fields").list.eval(pl.element().struct.field("key") == name).list.any()
tx = ev.filter((pl.col("source")=="transaction") & (has("days_delinquent")|has("product_status")|has("event_type")|has("last_payment_status")|has("instalments_missed_count")|has("dpd_reset_flag")))
d = tx.select("user_id","ts", *[field(k).alias(k) for k in ["days_delinquent","product_status","event_type","initiated_by","product_type","last_payment_status","instalments_missed_count","dpd_reset_flag","current_balance","overdue_amount"]]).collect(engine="streaming")
d.write_parquet('/tmp/claude-1011/s/405217226457/scratchpad/lbl/tx.parquet')
print(d.height)
print("dpd raw sample non-int:", d.filter(pl.col("days_delinquent").is_not_null() & pl.col("days_delinquent").cast(pl.Int64, strict=False).is_null())["days_delinquent"].unique().head(10).to_list())
print(d["days_delinquent"].drop_nulls().head(10).to_list())
print(d["product_status"].value_counts().sort("count",descending=True))
print(d.filter(pl.col("event_type").is_not_null())["event_type"].value_counts().sort("count",descending=True))
print(d["last_payment_status"].value_counts().sort("count",descending=True))
print(d["dpd_reset_flag"].value_counts())
