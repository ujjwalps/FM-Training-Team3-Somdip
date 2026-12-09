import polars as pl
from datetime import datetime
S='/tmp/claude-1011/s/405217226457/scratchpad/lbl/'
d = pl.read_parquet(S+'tx.parquet').with_columns(pl.col("days_delinquent").cast(pl.Int64).alias("dpd")).filter(pl.col("dpd").is_not_null()).sort("user_id","ts")
bad = d.filter(pl.col("dpd")>=90)
for c in [datetime(2026,4,1),datetime(2026,7,1),datetime(2026,10,1),datetime(2027,10,1)]:
    pr = bad.filter(pl.col("ts")<c).group_by("user_id").agg(pl.col("ts").max().alias("last"))
    # cured: latest dpd row before cut has dpd==0
    last = d.filter(pl.col("ts")<c).group_by("user_id").agg(pl.col("dpd").last().alias("ld"))
    j = pr.join(last,on="user_id")
    print(c.date(), "prior-default excluded", pr.height, "| last dpd before cut ==0 (looks cured):", j.filter(pl.col("ld")==0).height,
          "| last 90+ row >12m before cut:", pr.filter(pl.col("last") < pl.lit(c).dt.offset_by("-12mo")).height)
from dateutil.relativedelta import relativedelta
for c in [datetime(2026,4,1),datetime(2026,7,1),datetime(2026,10,1),datetime(2027,10,1)]:
    e=c+relativedelta(months=12)
    pr = bad.filter(pl.col("ts")<c)["user_id"].unique()
    last = d.filter(pl.col("ts")<c).group_by("user_id").agg(pl.col("dpd").last().alias("ld"))
    cured = last.filter((pl.col("ld")==0) & pl.col("user_id").is_in(pr.implode()))["user_id"]
    redef = bad.filter((pl.col("ts")>=c)&(pl.col("ts")<e)&pl.col("user_id").is_in(cured.implode()))["user_id"].n_unique()
    print(c.date(), "cured prior defaulters", cured.len(), "re-defaulting in window (dropped positives):", redef)
