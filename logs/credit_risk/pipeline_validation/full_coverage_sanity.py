"""Full-coverage sanity check of the tok_pit sequenced shards without pandas.

Reads only parquet metadata/schema plus ONE column at a time (pyarrow), so the
large band5 shards never need all columns in memory at once. band5 files are
read only when MemAvailable > MIN_AVAIL_MB at that moment.

Run from repo root:
  .FM_pretraining/bin/python logs/credit_risk/pipeline_validation/full_coverage_sanity.py
"""
import gc
import glob
import json
import os

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = "data/credit_risk/tok_pit"
MIN_AVAIL_MB = 4000
TOKEN_COLS = ["key_ids", "value_ids", "prof_key_ids", "prof_value_ids"]
TS_COLS = ["event_ts", "prof_ts"]
PAD, MASK, UNK = 0, 1, 2  # pragmatiq/data/tokenizer.py


def avail_mb():
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return -1


manifest = json.load(open(f"{ROOT}/shard_manifest.json"))
tok = json.load(open(f"{ROOT}/tokenizer/tokenizer.json"))
vocab_size = int(tok["vocab_size"])
print(f"manifest n_users={manifest['n_users']} n_shards={manifest['n_shards']} "
      f"total_events={manifest['total_events']} total_tokens={manifest['total_tokens']}")
print(f"tokenizer vocab_size={vocab_size}; manifest has vocab_size: {'vocab_size' in manifest}")
hash_file = open(f"{ROOT}/tokenizer/tokenizer.hash").read().strip()
print(f"tokenizer.hash == manifest tokenizer_hash: {hash_file == manifest['tokenizer_hash']}")

files = sorted(glob.glob(f"{ROOT}/shards/*.parquet"))
schemas = set()
total_rows = 0
print("\nfile | rows | row_groups | size_MB")
for f in files:
    md = pq.read_metadata(f)
    schemas.add(pq.read_schema(f).remove_metadata().to_string())
    total_rows += md.num_rows
    print(f"{f.split('/')[-1]} | {md.num_rows} | {md.num_row_groups} | {round(os.path.getsize(f)/1e6, 2)}")
print(f"files={len(files)} (manifest n_shards={manifest['n_shards']}); distinct schemas={len(schemas)}")
print(f"sum rows={total_rows}; manifest n_users={manifest['n_users']}; match={total_rows == manifest['n_users']}")

all_users = []
tot = {"tokens": 0, "events": 0}
agg = {c: {"min": None, "max": None, "pad": 0, "mask": 0, "unk": 0, "n": 0} for c in TOKEN_COLS}
ts_agg = {c: {"min": None, "max": None, "neg": 0, "n": 0} for c in TS_COLS}
skipped = []
print("\nper-file token stats (one column at a time)")
for f in files:
    name = f.split("/")[-1]
    if name.startswith("band5"):
        a = avail_mb()
        if a < MIN_AVAIL_MB:
            print(f"{name}: SKIPPED (MemAvailable {a} MB < {MIN_AVAIL_MB} MB)")
            skipped.append(name)
            continue
        print(f"{name}: MemAvailable {a} MB, proceeding")
    users = pq.read_table(f, columns=["user_id"]).column("user_id").to_pylist()
    all_users.extend(users)
    for c in TOKEN_COLS + TS_COLS + ["event_offsets"]:
        col = pq.read_table(f, columns=[c]).column(c)
        flat = pc.list_flatten(col)
        if c == "event_offsets":
            tot["events"] += int(pc.sum(pc.list_value_length(col)).as_py()) - len(col)
        elif c in TS_COLS:
            mm = pc.min_max(flat)
            lo, hi = mm["min"].as_py(), mm["max"].as_py()
            ts_agg[c]["n"] += len(flat)
            ts_agg[c]["neg"] += int(pc.sum(pc.less(flat, 0)).as_py() or 0)
            if lo is not None:
                d = ts_agg[c]
                d["min"] = lo if d["min"] is None else min(d["min"], lo)
                d["max"] = hi if d["max"] is None else max(d["max"], hi)
        else:
            mm = pc.min_max(flat)
            lo, hi = mm["min"].as_py(), mm["max"].as_py()
            d = agg[c]
            d["n"] += len(flat)
            if c == "key_ids":
                tot["tokens"] += len(flat)
            for k, tid in (("pad", PAD), ("mask", MASK), ("unk", UNK)):
                d[k] += int(pc.sum(pc.equal(flat, tid)).as_py() or 0)
            if lo is not None:
                d["min"] = lo if d["min"] is None else min(d["min"], lo)
                d["max"] = hi if d["max"] is None else max(d["max"], hi)
            print(f"  {name} {c}: n={len(flat)} min={lo} max={hi}")
        del col, flat
        gc.collect()
        pa.default_memory_pool().release_unused()  # hand freed Arrow memory back to the OS

print("\nTOKEN COLUMN TOTALS (files covered: %d of %d)" % (len(files) - len(skipped), len(files)))
for c, d in agg.items():
    ok = d["min"] is not None and d["min"] >= 0 and d["max"] < vocab_size
    print(f"{c}: n={d['n']} min={d['min']} max={d['max']} < vocab_size {vocab_size}: {ok}; "
          f"[PAD]={d['pad']} [MASK]={d['mask']} [UNK]={d['unk']} ({d['unk']/max(d['n'],1):.4%})")
import datetime as dt
for c, d in ts_agg.items():
    if d["min"] is not None:
        conv = lambda v: dt.datetime.fromtimestamp(v / 1e6 if v > 1e14 else v / 1e3 if v > 1e11 else v, dt.timezone.utc)
        print(f"{c}: n={d['n']} raw {d['min']}..{d['max']} -> {conv(d['min'])} .. {conv(d['max'])}; "
              f"negative (sentinel) values={d['neg']}")
print(f"total key tokens={tot['tokens']} (manifest total_tokens={manifest['total_tokens']}); "
      f"total events={tot['events']} (manifest total_events={manifest['total_events']})")
print(f"user_id: {len(all_users)} read, {len(set(all_users))} unique, duplicates={len(all_users) - len(set(all_users))}")
print("skipped files:", skipped or "none")
