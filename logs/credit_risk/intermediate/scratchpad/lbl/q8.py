import polars as pl
pl.Config.set_tbl_rows(80); pl.Config.set_fmt_str_lengths(30); pl.Config.set_tbl_cols(20)
S='/tmp/claude-1011/s/405217226457/scratchpad/lbl/'
d = pl.read_parquet(S+'tx.parquet').with_columns(pl.col("days_delinquent").cast(pl.Int64).alias("dpd"))
c = pl.read_parquet(S+'comm.parquet').with_columns(pl.col("dpd_at_action").cast(pl.Float64).alias("dpa"))
lab = pl.concat([pl.read_parquet('data/credit_risk/labels/default_12m_train.parquet').select("user_id","eval_ts","label"),
                 pl.read_parquet('data/credit_risk/labels/default_12m_test.parquet').select("user_id","eval_ts","label")])
commbad = c.filter((pl.col("dpa")>=90)|pl.col("collection_stage").is_in(["LEGAL","AGENCY"])|pl.col("writeoff_amount").is_not_null()).select("user_id","ts")
fn = (lab.filter(pl.col("label")==0).join(commbad,on="user_id")
      .filter((pl.col("ts")>=pl.col("eval_ts")) & (pl.col("ts")<pl.col("eval_ts").dt.offset_by("12mo")))
      .group_by("user_id","eval_ts").agg(pl.col("ts").min()))
print("label=0 rows with collections dpd>=90/LEGAL/AGENCY INSIDE window:"); print(fn)
for u in ["CIN0009920023","CIN0009927053","CIN0009926062"]+fn["user_id"].unique().to_list():
    print(u)
    print(d.filter((pl.col("user_id")==u)&pl.col("dpd").is_not_null()).select("ts","dpd").sort("ts").filter(pl.col("dpd")>=30))
    print(c.filter((pl.col("user_id")==u)&(pl.col("dpa").is_not_null()|pl.col("collection_stage").is_not_null())).select("ts","dpa","collection_stage","case_close_reason").sort("ts").tail(6))
