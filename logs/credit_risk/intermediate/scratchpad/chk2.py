import polars as pl, glob
ids=["CIN0009926062","CIN0009920419","CIN0009927053"]
for f in sorted(glob.glob("/home/somdip.sen/FM-Training-Team3-Somdip/data/credit_risk/labels/default_12m_*.parquet")):
    d=pl.read_parquet(f); print(f, d.columns); print(d.filter(pl.col("user_id").is_in(ids)).sort("user_id","eval_ts"))
