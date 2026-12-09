import os, sys, time, resource
os.environ["TQDM_DISABLE"]="1"
import polars as pl, pandas as pd
from pragmatiq.data.dataset import ShardDataset
from pragmatiq.models.pragmatiq import PragmaModel
from pragmatiq.training.probe import embed_users
import pyarrow as pa
tr=pl.read_parquet('data/credit_risk/labels/default_12m_train.parquet')
model=PragmaModel.from_pretrained('runs/fm_10k',device='cuda')
ds=ShardDataset('data/credit_risk/tok_pit',cache_bytes=2<<30)
rss=lambda: open('/proc/self/status').read().split('VmRSS:')[1].split('\n')[0].strip()
for cut in sorted(tr['eval_ts'].unique().to_list())[:2]:
    u=tr.filter(pl.col('eval_ts')==cut)['user_id'].to_list()
    cu=int(pd.Timestamp(cut).value//1000); t=time.time()
    e=embed_users(model,ds,device='cuda',user_ids=u,cutoffs={x:cu for x in u})
    print(cut,len(e),f'{time.time()-t:.0f}s','rss',rss(),'arrow pool',pa.total_allocated_bytes()/1e9,'maxrss GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,flush=True)
