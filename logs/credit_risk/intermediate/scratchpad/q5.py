import polars as pl
pl.Config.set_tbl_rows(60); pl.Config.set_fmt_str_lengths(50); pl.Config.set_tbl_cols(20)
d = pl.read_parquet('/tmp/claude-1011/s/405217226457/scratchpad/tx.parquet').with_columns(pl.col("days_delinquent").cast(pl.Int64).alias("dpd"))
c = pl.read_parquet('/tmp/claude-1011/s/405217226457/scratchpad/comm.parquet').with_columns(
    pl.col("dpd_at_action").cast(pl.Float64).alias("dpa"), pl.col("case_open_dpd").cast(pl.Float64).alias("cod"))
bad = d.filter((pl.col("dpd")>=90)|(pl.col("product_status")=="CHARGED_OFF"))
fb = bad.group_by("user_id").agg(pl.col("ts").min().alias("first_bad"))
badset=set(fb["user_id"])
sig = {
 "comm dpd_at_action>=90": c.filter(pl.col("dpa")>=90),
 "comm case_open_dpd>=90": c.filter(pl.col("cod")>=90),
 "comm writeoff_amount": c.filter(pl.col("writeoff_amount").is_not_null()),
 "comm close WRITTEN_OFF": c.filter(pl.col("case_close_reason")=="WRITTEN_OFF"),
 "comm stage LEGAL/AGENCY": c.filter(pl.col("collection_stage").is_in(["LEGAL","AGENCY"])),
 "tx WRITE_OFF event": d.filter(pl.col("event_type")=="WRITE_OFF"),
 "tx RESTRUCTURE": d.filter(pl.col("event_type")=="RESTRUCTURE"),
 "tx instalments_missed>=3": d.filter(pl.col("instalments_missed_count").cast(pl.Float64)>=3),
}
for n,s in sig.items():
    g = s.group_by("user_id").agg(pl.col("ts").min().alias("first_sig")).join(fb,on="user_id",how="left")
    miss = g.filter(pl.col("first_bad").is_null())
    early = g.filter(pl.col("first_bad").is_not_null() & (pl.col("first_sig") < pl.col("first_bad")))
    lag = (g.filter(pl.col("first_bad").is_not_null()).select(((pl.col("first_sig")-pl.col("first_bad")).dt.total_days()).alias("lag")))
    print(f"{n:28s} custs={g.height:4d} not_in_label={miss.height:4d} signal_before_first_bad={early.height:4d} lag_days(sig-bad) q={lag['lag'].quantile(0.1)},{lag['lag'].median()},{lag['lag'].quantile(0.9)}")
print("dpd_at_action dist", c["dpa"].drop_nulls().describe())
