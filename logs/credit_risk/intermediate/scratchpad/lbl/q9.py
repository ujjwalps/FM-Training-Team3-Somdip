import polars as pl
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(20)
S='/tmp/claude-1011/s/405217226457/scratchpad/lbl/'
d = pl.read_parquet(S+'tx.parquet').with_columns(pl.col("days_delinquent").cast(pl.Int64).alias("dpd")).filter(pl.col("dpd").is_not_null()).sort("user_id","ts")
d = d.with_columns(pl.col("ts").shift(-1).over("user_id").alias("nts"), pl.col("dpd").shift(-1).over("user_id").alias("nd"))
imp = d.filter((pl.col("dpd")>=60)&(pl.col("dpd")<90)&(pl.col("nd")<pl.col("dpd")) & ((pl.col("dpd")+(pl.col("nts")-pl.col("ts")).dt.total_days())>=90))
bad = d.filter(pl.col("dpd")>=90)["user_id"].unique()
print("episodes implying a 90+ crossing between snapshots (dpd 60-89 then drop, gap pushes past 90):", imp.height, "customers", imp["user_id"].n_unique(),
      "customers never recorded 90+:", imp.filter(~pl.col("user_id").is_in(bad.implode()))["user_id"].n_unique())
print(imp.select("user_id","ts","dpd","nts","nd").head(10))
