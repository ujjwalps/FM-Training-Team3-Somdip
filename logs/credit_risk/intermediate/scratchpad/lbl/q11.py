import polars as pl
from datetime import datetime
from dateutil.relativedelta import relativedelta
S='/tmp/claude-1011/s/405217226457/scratchpad/lbl/'
d = pl.read_parquet(S+'tx.parquet').with_columns(pl.col("days_delinquent").cast(pl.Int64).alias("dpd"))
bad = d.filter((pl.col("dpd")>=90)|(pl.col("product_status")=="CHARGED_OFF")).select("user_id","ts")
ev = pl.scan_parquet('data/intake_out_10k/events.parquet').select("user_id","ts")
span = ev.group_by("user_id").agg(pl.col("ts").min().alias("f")).collect()
lab = pl.concat([pl.read_parquet('data/credit_risk/labels/default_12m_train.parquet').select("user_id","eval_ts","label"),
                 pl.read_parquet('data/credit_risk/labels/default_12m_test.parquet').select("user_id","eval_ts","label")])
for c in [datetime(2026,4,1),datetime(2026,7,1),datetime(2026,10,1),datetime(2027,10,1)]:
    e=c+relativedelta(months=12)
    prior=set(bad.filter(pl.col("ts")<c)["user_id"]); pos=set(bad.filter((pl.col("ts")>=c)&(pl.col("ts")<e))["user_id"])
    obs=set(ev.filter((pl.col("ts")>=c)&(pl.col("ts")<e)).select("user_id").unique().collect()["user_id"])
    elig={u for u in span.filter(pl.col("f")<c)["user_id"] if u not in prior and u in obs}
    L=lab.filter(pl.col("eval_ts")==c); got=dict(zip(L["user_id"],L["label"]))
    mism=sum(1 for u in elig if got.get(u,-1)!=(1 if u in pos else 0)) + len(set(got)-elig)
    # positives with cut-day default row
    onc = bad.filter(pl.col("ts")==c)["user_id"].n_unique()
    print(c.date(), "eligible", len(elig), "pos", len(elig&pos), "mismatch vs file", mism, "| default rows dated exactly on cut:", onc)
