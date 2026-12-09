import polars as pl
from datetime import datetime
pl.Config.set_tbl_rows(60); pl.Config.set_fmt_str_lengths(50); pl.Config.set_tbl_cols(20)
d = pl.read_parquet('/tmp/claude-1011/s/405217226457/scratchpad/lbl/tx.parquet').with_columns(pl.col("days_delinquent").cast(pl.Int64).alias("dpd"))
c = pl.read_parquet('/tmp/claude-1011/s/405217226457/scratchpad/lbl/comm.parquet').with_columns(pl.col("dpd_at_action").cast(pl.Float64).alias("dpa"))
tr = pl.read_parquet('data/credit_risk/labels/default_12m_train.parquet'); te = pl.read_parquet('data/credit_risk/labels/default_12m_test.parquet')
print(tr.schema, te.schema)
lab = pl.concat([tr.select("user_id","eval_ts","label"), te.select("user_id","eval_ts","label")])
print(lab.group_by("eval_ts").agg(pl.len(), pl.col("label").sum()).sort("eval_ts"))
commbad = c.filter((pl.col("dpa")>=90)|pl.col("collection_stage").is_in(["LEGAL","AGENCY"])|pl.col("writeoff_amount").is_not_null()).select("user_id","ts")
j = lab.join(commbad, on="user_id").filter(pl.col("ts")<pl.col("eval_ts")).group_by("user_id","eval_ts","label").agg(pl.col("ts").max().alias("last_comm_bad_before_cut"))
print("labelled rows with collections dpd>=90/LEGAL/AGENCY BEFORE cut:", j.height, "of which label=1:", j["label"].sum())
print(j.sort("eval_ts"))
# dpd>=60 pre-cut and label
# bad rows day of month
bad = d.filter((pl.col("dpd")>=90)|(pl.col("product_status")=="CHARGED_OFF"))
print(bad.group_by(pl.col("ts").dt.day().alias("dom")).len().sort("len",descending=True).head(5))
# instalments missed>=3 never-bad customers: their max dpd
im = d.filter(pl.col("instalments_missed_count").cast(pl.Float64)>=3)["user_id"].unique()
badu = bad["user_id"].unique()
nb = im.filter(~im.is_in(badu))
print("max dpd among instalments_missed>=3 but never 90:", d.filter(pl.col("user_id").is_in(nb)).group_by("user_id").agg(pl.col("dpd").max()).select(pl.col("dpd").describe()) )
