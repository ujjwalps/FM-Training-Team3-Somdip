import polars as pl
pl.Config.set_tbl_rows(80); pl.Config.set_fmt_str_lengths(30); pl.Config.set_tbl_cols(20)
d = pl.read_parquet('/tmp/claude-1011/s/405217226457/scratchpad/lbl/tx.parquet').with_columns(pl.col("days_delinquent").cast(pl.Int64).alias("dpd"))
bad = d.filter((pl.col("dpd")>=90)|(pl.col("product_status")=="CHARGED_OFF"))
u = bad["user_id"].unique().sort()[5]
print(d.filter((pl.col("user_id")==u) & (pl.col("dpd").is_not_null()|pl.col("product_status").is_not_null()|pl.col("event_type").is_in(["WRITE_OFF","DELINQUENCY_TRANSITION","RESTRUCTURE"]))).select("ts","dpd","product_status","event_type","product_type","overdue_amount","instalments_missed_count").sort("ts"))
# counts of dpd sequences: diffs between consecutive dpd values per customer
im = d.filter(pl.col("instalments_missed_count").cast(pl.Float64)>=3)["user_id"].unique().to_list()
badu = set(bad["user_id"].to_list())
nb = [x for x in im if x not in badu]
m = d.filter(pl.col("user_id").is_in(nb)).group_by("user_id").agg(pl.col("dpd").max().alias("maxdpd"))
print(m["maxdpd"].describe())
