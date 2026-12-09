import polars as pl
pl.Config.set_tbl_rows(60); pl.Config.set_fmt_str_lengths(50); pl.Config.set_tbl_cols(20)
ev = pl.scan_parquet('data/intake_out_10k/events.parquet')
def field(name):
    return (pl.col("fields").list.eval(pl.element().filter(pl.element().struct.field("key") == name)
                                       .struct.field("value")).list.first())
ks=["case_status","collection_stage","dpd_at_action","case_open_dpd","writeoff_amount","collections_outcome","case_close_reason","recovery_amount","strategy_segment_code","collections_action_type","alert_status"]
c = ev.filter(pl.col("source")=="communication").select("user_id","ts",*[field(k).alias(k) for k in ks]).collect()
c.write_parquet('/tmp/claude-1011/s/405217226457/scratchpad/lbl/comm.parquet')
for k in ["case_status","collection_stage","collections_outcome","case_close_reason","collections_action_type"]:
    print(c[k].value_counts().sort("count",descending=True))
