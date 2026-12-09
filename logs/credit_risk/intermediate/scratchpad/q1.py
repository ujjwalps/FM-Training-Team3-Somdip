import polars as pl
ev = pl.scan_parquet('data/intake_out_10k/events.parquet')
# key counts by source
k = (ev.select("source", pl.col("fields").list.eval(pl.element().struct.field("key")).alias("k"))
       .explode("k").group_by("source","k").len().sort("source","len",descending=[False,True]).collect(engine="streaming"))
with pl.Config(tbl_rows=400, fmt_str_lengths=60):
    print(k)
