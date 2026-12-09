"""Builds notebook/05_credit_risk_labels_split.ipynb (cells as plain strings)."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 05 · Credit risk: labels, cut-date split, leakage-safe embeddings (fm_10k)

**Goal:** get everything ready to train a **head** on the fm_10k foundation model for:

> Will this customer default in the 12 months after the cut date?

This notebook builds the data for that task from the local 10k sample and checks it. It stops just before
the head itself. Every step says **what** it does and **why**.

| # | step | output |
|---|---|---|
| 1 | Load the delinquency signal from `events.parquet` | one row per product-state change with `dpd` and `status` |
| 2 | Define **default** | 90+ days past due, or charged off |
| 3 | Choose **cut dates** (out-of-time split) | 3 train cuts in 2026, 1 test cut on 2027-10-01 |
| 4 | Label every eligible customer at every cut | `labels/default_12m_{train,test}.parquet` |
| 5 | Split train into train / val **by customer** | the `split` column |
| 6 | Remove leaky profile attributes | `intake_pit/profiles.parquet` |
| 7 | Tokenize with the **fm_10k tokenizer** | `tok_pit/` |
| 8 | Embed every (customer, cut) with history **cut at `eval_ts`** | `embeddings/{train,val,test}.parquet` |
| 9 | Leakage and sanity checks | assertions + tables |
| 10 | Smoke check: LR on the embeddings | evidence there is signal (this is not the head) |
| 11 | What to do next (head training) and known limits | |

**Runs on:** this machine, `.FM_pretraining` venv, A10G GPU (about 10 min end to end).
""")

code(r"""
import os
os.environ["TQDM_DISABLE"] = "1"      # no progress bars: thousands of lines would bloat the notebook
import gc
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from dateutil.relativedelta import relativedelta
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pragmatiq import api
from pragmatiq.data.dataset import ShardDataset
from pragmatiq.data.tokenizer import truncate_record
from pragmatiq.models.pragmatiq import PragmaModel
from pragmatiq.training.probe import embed_users

pd.set_option("display.width", 200)

ROOT = Path.cwd().parent if Path.cwd().name == "notebook" else Path.cwd()
INTAKE = ROOT / "data/intake_out_10k"          # intake output used for pretraining
FM_RUN = ROOT / "runs/fm_10k"                  # the pretrained foundation model
OUT = ROOT / "data/credit_risk"                # everything this notebook writes
for d in ("labels/pragmatiq", "embeddings", "intake_pit"):
    (OUT / d).mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
print("root  :", ROOT)
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
for p in (INTAKE / "events.parquet", INTAKE / "profiles.parquet", FM_RUN / "checkpoints/last.pt",
          FM_RUN / "tokenizer/tokenizer.json"):
    assert p.exists() and p.stat().st_size > 1000, f"missing or a git-lfs pointer: {p}"
    print("ok", p.relative_to(ROOT))
""")

md(r"""
---
## 1. Where the label comes from

**What:** we read the delinquency signal out of `events.parquet`, not out of the raw tables.

**Why:**
- The 12 raw tables in `data/batch3_10k/` are git-lfs pointers here (never pulled). `events.parquet` is real
  and is exactly what the model was trained on.
- The intake mapped `product_snapshot` to `transaction` events with `emit: changes_only`. A row is written
  whenever a product's state changes, and it holds only the fields that changed. `days_delinquent` goes up
  every month while a product is behind, so every move into 90+ shows up as an event. That is all the label
  needs.
- **Collections actions** (`collections_case`, intake source `communication`) also record `dpd_at_action`. A
  few 90+ crossings appear there between two product snapshots, so we use both sources.
- `product_id` was dropped by the intake, so we can't follow one product over time. We work per customer:
  "did **any** of the customer's products go 90+?". That is the same definition notebook 04 uses.
""")

code(r"""
def field(name):
    return (pl.col("fields").list.eval(pl.element().filter(pl.element().struct.field("key") == name)
                                       .struct.field("value")).list.first())

events = pl.scan_parquet(INTAKE / "events.parquet")
has_dpd = pl.col("fields").list.eval(pl.element().struct.field("key") == "days_delinquent").list.any()
has_status = pl.col("fields").list.eval(pl.element().struct.field("key") == "product_status").list.any()
has_dpa = pl.col("fields").list.eval(pl.element().struct.field("key") == "dpd_at_action").list.any()

dq = (events.filter(((pl.col("source") == "transaction") & (has_dpd | has_status))
                    | ((pl.col("source") == "communication") & has_dpa))     # collections actions
      .select("user_id", "ts", "source",
              pl.coalesce(field("days_delinquent"), field("dpd_at_action")).cast(pl.Int64).alias("dpd"),
              field("product_status").alias("status"),
              field("product_type").alias("product_type"))
      .collect())

# per-customer activity span over ALL sources (used for eligibility below)
span = (events.group_by("user_id")
        .agg(pl.col("ts").min().alias("first_ts"), pl.col("ts").max().alias("last_ts"), pl.len().alias("n_events"))
        .collect())
all_ts = events.select(pl.col("ts").min().alias("lo"), pl.col("ts").max().alias("hi")).collect().row(0)

print(dq.group_by("source").len().to_pandas().to_string(index=False))
print(f"{dq.height:,} delinquency rows from {dq['user_id'].n_unique():,} customers")
print(f"product-state rows span {dq['ts'].min()} -> {dq['ts'].max()}")
print(f"all events span          {all_ts[0]} -> {all_ts[1]}   ({span.height:,} customers with events)")
print("\nday of month of product-state rows (are snapshots monthly on the 1st?):")
display(dq.group_by(pl.col("ts").dt.day().alias("day")).len().sort("len", descending=True).head(5).to_pandas())
print("product_status values:")
display(dq["status"].value_counts().sort("count", descending=True).to_pandas())
""")

md(r"""
**Things to notice:**
- The product-state rows end in late 2028-09. That **data end** limits how late a 12-month label window can
  start.
- `status` is null on most rows because of `changes_only`: the row holds only what changed.

---
## 2. Definition of default

**Default** = a product-state row with `days_delinquent >= 90` **or** `product_status == CHARGED_OFF`.

**Why:**
- 90+ days past due is the usual regulatory definition (Basel / IFRS 9), and notebook 04 uses it too.
- `CHARGED_OFF` is added because a written-off product is a default even if no 90+ row was written for it
  (for example when `days_delinquent` stops updating after the write-off). The cell below counts how many
  defaulters only this rule finds.
""")

code(r"""
DPD_DEFAULT = 90
HORIZON = relativedelta(months=12)

bad = dq.filter((pl.col("dpd") >= DPD_DEFAULT) | (pl.col("status") == "CHARGED_OFF"))
by_rule = bad.group_by("user_id").agg((pl.col("dpd") >= DPD_DEFAULT).any().alias("dpd90"),
                                      (pl.col("status") == "CHARGED_OFF").any().alias("chargeoff"))
print(f"default rows: {bad.height:,} from {bad['user_id'].n_unique():,} customers (ever, whole data)")
print(f"  customers caught only by CHARGED_OFF: {by_rule.filter(~pl.col('dpd90')).height}")
print(f"  customers caught only by dpd>=90    : {by_rule.filter(~pl.col('chargeoff')).height}")
print(f"  customers caught only through collections dpd_at_action: "
      f"{bad.group_by('user_id').agg((pl.col('source') == 'communication').all().alias('c')).filter('c').height}")
display(bad.group_by("product_type").len().sort("len", descending=True).to_pandas())
""")

md(r"""
---
## 3. Choosing the cut dates (the train/test split)

A **cut date** (`eval_ts`) is the moment we predict. The model sees only events with `ts < eval_ts`. The
label is computed from `[eval_ts, eval_ts + 12 months)`.

We split **on cut date (out of time)**, not at random:

| set | cut dates | label windows | history before the cut |
|---|---|---|---|
| **train** (+ val) | 2026-04-01, 2026-07-01, 2026-10-01 | end on 2027-04-01 … **2027-10-01** | 6, 9, 12 months |
| **test** | **2027-10-01** | 2027-10-01 → 2028-10-01 | 24 months |

**Why these dates:**
1. **Out of time is how a credit model is used.** It is trained on the past and scored on the future. A
   random split mixes 2026 and 2028 rows and gives optimistic results.
2. **No label window in train reaches past the test cut.** The latest train window ends exactly on
   2027-10-01. If a train window overlapped the test window, the same default event could be a train label
   and a test label at once (leakage). That is why cuts in 2027-01 and 2027-04 are **not** used.
3. **The test window has to fit inside the data.** The data ends in late 2028-09, so 2027-10-01 is the
   latest cut with a complete 12-month window.
4. **Several train cuts, because defaults are rare.** One cut gives only about 40 defaulters, too few to
   train a head. Three quarterly cuts roughly triple the labelled default rows. The same customer can appear
   at several cuts. That is fine for training, but it means the val split **must be done by customer**
   (step 5).
5. **At least 6 months of history.** The data starts 2025-10-01, so a cut before 2026-04 would leave the
   model almost nothing to read.
""")

code(r"""
TRAIN_CUTS = [datetime(2026, 4, 1), datetime(2026, 7, 1), datetime(2026, 10, 1)]
TEST_CUT = datetime(2027, 10, 1)
DATA_END = dq["ts"].max()

for c in TRAIN_CUTS:      # rule 2: no train label window past the test cut
    assert c + HORIZON <= TEST_CUT, c
assert TEST_CUT + HORIZON <= DATA_END + relativedelta(days=1), "test window runs past the data"   # rule 3
print("data end:", DATA_END, "| test window ends:", TEST_CUT + HORIZON)
""")

md(r"""
---
## 4. Labelling every eligible customer at every cut

At each cut a customer is **eligible** only if:

| rule | why |
|---|---|
| has at least one event **before** the cut | the model needs some history to read. A customer who joins later can't be scored at this cut |
| **no default before the cut** | someone already in default isn't a prediction problem, and it would teach the model "past default → default" (standard scorecard exclusion). We can't track single products (no `product_id`), so we can't tell a cured default from an ongoing one. We drop anyone with any earlier default |
| at least one event **in** the label window | with no activity after the cut we can't observe the outcome. Calling such a customer 0 would add false negatives |

`label = 1` if the customer has a default row in `[cut, cut + 12 months)`.
""")

code(r"""
def label_at(cut):
    end = cut + HORIZON
    prior_bad = bad.filter(pl.col("ts") < cut).select("user_id").unique().with_columns(pl.lit(True).alias("prior"))
    pos = (bad.filter((pl.col("ts") >= cut) & (pl.col("ts") < end))
           .group_by("user_id").agg(pl.col("ts").min().alias("first_default_ts")))
    in_window = (events.filter((pl.col("ts") >= cut) & (pl.col("ts") < end))
                 .select("user_id").unique().collect().with_columns(pl.lit(True).alias("observed")))
    df = (span.join(prior_bad, on="user_id", how="left")
              .join(in_window, on="user_id", how="left")
              .join(pos, on="user_id", how="left"))
    funnel = {"cut": cut.date(), "customers": df.height}
    df = df.filter(pl.col("first_ts") < cut);        funnel["history before cut"] = df.height
    df = df.filter(pl.col("prior").is_null());       funnel["no prior default"] = df.height
    df = df.filter(pl.col("observed").is_not_null()); funnel["observed in window"] = df.height
    df = df.select("user_id", pl.lit(cut).cast(pl.Datetime("us")).alias("eval_ts"),
                   pl.col("first_default_ts").is_not_null().cast(pl.Int8).alias("label"),
                   "first_default_ts")
    funnel["defaulters"] = int(df["label"].sum()); funnel["rate"] = f"{df['label'].mean():.2%}"
    return df, funnel

labelled, funnels = {}, []
for c in TRAIN_CUTS + [TEST_CUT]:
    labelled[c], f = label_at(c)
    funnels.append(f)
display(pd.DataFrame(funnels).set_index("cut"))
""")

md(r"""
**Things to notice:** about 0.5% of customers default at each cut. With 3 train cuts we get about 3× as many
labelled default rows to train on. The test set has a few dozen defaulters, so every test number has a wide
range of uncertainty (step 10 reports it).

---
## 5. Train / val split by customer

**What:** the train-cut customers are split 80 / 20 into **train** and **val**. All of a customer's rows go
to the same side.

**Why:**
- The head needs a held-out set for **early stopping and tuning**. We must not tune on test.
- **By customer, not by row:** a customer appears at up to 3 train cuts with overlapping label windows (a
  default in 2027-02 is a positive at all three cuts). A row-level split would put the same default event in
  both train and val, so val would look too good.
- **Stratified** on "defaulted at any train cut", so val gets its share of the rare positives.
- The test rows are tagged with `customer_group` (train / val / new). Test results can then also be shown
  for customers the head **never saw** (val + new) as well as for all customers.
""")

code(r"""
train_rows = pl.concat([labelled[c] for c in TRAIN_CUTS])
cust = train_rows.group_by("user_id").agg(pl.col("label").max().alias("ever_pos")).sort("user_id").to_pandas()
tr_ids, va_ids = train_test_split(cust.user_id, test_size=0.2, stratify=cust.ever_pos, random_state=SEED)
group_of = {**{u: "train" for u in tr_ids}, **{u: "val" for u in va_ids}}

train_rows = train_rows.with_columns(pl.col("user_id").replace_strict(group_of).alias("split"))
test_rows = labelled[TEST_CUT].with_columns(
    pl.col("user_id").replace_strict(group_of, default="new").alias("customer_group"),
    pl.lit("test").alias("split"))

summary = (pl.concat([train_rows.select("split", "eval_ts", "label", "user_id"),
                      test_rows.select("split", "eval_ts", "label", "user_id")])
           .group_by("split", "eval_ts").agg(pl.len().alias("rows"), pl.col("label").sum().alias("defaulters"))
           .sort("split", "eval_ts"))
display(summary.to_pandas())
print("test rows by customer_group:")
display(test_rows.group_by("customer_group").agg(pl.len().alias("rows"), pl.col("label").sum().alias("defaulters"))
        .sort("customer_group").to_pandas())

train_rows.drop("first_default_ts").write_parquet(OUT / "labels/default_12m_train.parquet")   # train + val
test_rows.drop("first_default_ts").write_parquet(OUT / "labels/default_12m_test.parquet")
""")

md(r"""
---
## 6. Removing leaky profile attributes

**What:** we write a copy of `profiles.parquet` without the attributes that describe the customer's state
**at the extraction date (2028-10-13)**.

**Why:** `customer_profile` is an entity master with no history. The intake keeps its **latest** value.
pragmatiq's eval-time truncation (`truncate_record`) removes events and lifelong milestones after `eval_ts`,
but it **keeps static attributes as they are**. So `customer_is_active = false` as of 2028 would be in a
2026 embedding. That is information from the future. The cell below shows these attributes separate the
customers who ever default:
`kyc_status = EXPIRED` and `customer_is_active = false` customers almost never default (they left the bank),
and `is_cust_stat_clr_y_n = N` defaults at about 3× the base rate.

**Kept:** slow-moving demographics (employment, income band, occupation, nationality, residence, currency).
They can change too, but slowly, and they are what a bank would know at the cut.
**Lifelong dates:** `relationship_open_date`, `acc_cre_ts` and `relationship_close_date` are one-time events,
so truncation handles them (it drops dates after `eval_ts`). **`kyc_last_review_date` is dropped.** It holds
only the *latest* review as of 2028. Whether it is there at a cut, and how old it is, shows whether the
customer was reviewed **after** the cut. That rebuilds the removed `kyc_status = EXPIRED` signal.

**Schema:** the file is written with pyarrow so `attributes` stays `map<string,string>`. pragmatiq reads it
as a dict, and a polars `list<struct>` would silently turn every profile into `{"key": "value"}`.
""")

code(r"""
LEAKY_ATTRS = ["customer_is_active", "is_cust_stat_clr_y_n", "kyc_status", "kyc_risk_rating",
               "cust_segment", "marketing_consent", "preferred_contact_channel"]

prof = pl.read_parquet(INTAKE / "profiles.parquet")
ever_bad = bad.select("user_id").unique().with_columns(pl.lit(1).alias("ever_bad"))
attrs = (prof.select("user_id", "attributes").explode("attributes").unnest("attributes")
         .join(ever_bad, on="user_id", how="left").with_columns(pl.col("ever_bad").fill_null(0)))
base = ever_bad.height / prof.height
check = (attrs.filter(pl.col("key").is_in(LEAKY_ATTRS))
         .group_by("key", "value").agg(pl.len().alias("customers"), pl.col("ever_bad").mean().alias("default_rate"))
         .filter(pl.col("customers") >= 50)
         .with_columns((pl.col("default_rate") / base).round(2).alias("x_base_rate"))
         .sort("key", "customers", descending=[False, True]))
print(f"base ever-default rate {base:.2%}")
display(check.to_pandas())

LEAKY_LIFELONG = ["kyc_last_review_date"]

# Write with pyarrow so `attributes` stays map<string,string>. pragmatiq reads it with dict(row["attributes"]);
# a polars list<struct> would collapse every profile to {"key": "value"}.
src = pq.read_table(INTAKE / "profiles.parquet")
rows = src.to_pylist()
for r in rows:
    r["attributes"] = [(k, v) for k, v in r["attributes"] if k not in LEAKY_ATTRS]
    r["lifelong"] = [m for m in r["lifelong"] if m["key"] not in LEAKY_LIFELONG]
pit = pa.Table.from_pylist(rows, schema=src.schema)
assert pit.schema.equals(src.schema) and isinstance(pit.schema.field("attributes").type, pa.MapType)
pq.write_table(pit, OUT / "intake_pit/profiles.parquet")
prof_pit = pl.read_parquet(OUT / "intake_pit/profiles.parquet")
kept_keys = {k for r in rows for k, _ in r["attributes"]}
assert not kept_keys & set(LEAKY_ATTRS)
assert not any(m["key"] in LEAKY_LIFELONG for r in rows for m in r["lifelong"])

# events are reused as they are: cutting at eval_ts happens later, per cut (step 8)
ev_link = OUT / "intake_pit/events.parquet"
if not ev_link.is_symlink():
    # relative link, so the repo works after a clone on another machine
    ev_link.symlink_to(Path("../../intake_out_10k/events.parquet"))
print("kept attribute keys:", sorted(kept_keys))
print("kept lifelong keys :", sorted({m["key"] for r in rows for m in r["lifelong"]}))
""")

md(r"""
---
## 7. Tokenize with the fm_10k tokenizer

**What:** tokenize `intake_pit/` with the tokenizer saved in `runs/fm_10k/tokenizer`.

**Why:**
- The model only understands the ids it was trained with. A newly fitted tokenizer would give different ids
  and the embeddings would be garbage. pragmatiq checks the tokenizer hash and refuses to embed if they
  don't match.
- The old `data/tok_10k` shards can't be reused. They are lfs pointers here, and they also contain the leaky
  profile attributes.
- We tokenize the **full** event history once. Cutting at each `eval_ts` happens when we embed. The 6,500
  most-recent-events cap is also applied then, **after** the cut, so early cuts don't lose their history.
""")

code(r"""
TOK = OUT / "tok_pit"
t0 = time.time()
if not (TOK / "shard_manifest.json").exists():
    # Run in a separate process: it can use 3 workers (a notebook kernel can't fork safely), and the
    # memory it takes is returned to the system when it exits.
    subprocess.run([sys.executable, "-c",
                    "from pragmatiq import api; api.tokenize(data_dir=%r, out=%r, tokenizer_dir=%r, n_workers=3)"
                    % (str(OUT / "intake_pit"), str(TOK), str(FM_RUN / "tokenizer"))],
                   check=True, env={**os.environ, "TQDM_DISABLE": "1"})
manifest = json.loads((TOK / "shard_manifest.json").read_text())
print({k: manifest.get(k) for k in ("n_users", "total_events", "total_tokens", "tokenizer_hash")},
      f"{time.time() - t0:.0f}s")
run_hash = (FM_RUN / "tokenizer/tokenizer.hash").read_text().strip()
assert (TOK / "tokenizer/tokenizer.hash").read_text().strip() == run_hash, "tokenizer mismatch"
print("tokenizer hash matches fm_10k:", run_hash[:16])
""")

md(r"""
---
## 8. Embed every (customer, cut) with history cut at `eval_ts`

**What:** for each cut date we embed that cut's eligible customers with
`embed_users(..., cutoffs={user: eval_ts})`. This is the same truncation pragmatiq's own `probe` and
`finetune` use, so we don't write our own.

**Why per cut:** pragmatiq keys cutoffs by `user_id` (one cutoff per user per call). A customer at three cuts
needs three calls, one per cut.

**Output:** `embeddings/{train,val,test}.parquet` with `user_id, eval_ts, label, split, embedding[192]`. We
join on `(user_id, eval_ts)`, never on row order.
""")

code(r"""
del events; gc.collect()               # free what we can before the shard cache fills
model = PragmaModel.from_pretrained(FM_RUN, device=DEVICE)
ds = ShardDataset(TOK, cache_bytes=2 << 30)   # cap the decoded-shard cache at 2 GiB (this machine has 15 GB RAM)
indexed = set(ds.user_ids)

all_rows = pl.concat([train_rows.drop("first_default_ts"),
                      test_rows.drop("first_default_ts", "customer_group")])
emb_parts = []
for cut in TRAIN_CUTS + [TEST_CUT]:
    uids = [u for u in all_rows.filter(pl.col("eval_ts") == cut)["user_id"].to_list() if u in indexed]
    cut_us = int(pd.Timestamp(cut).value // 1_000)          # naive = UTC, microseconds (pragmatiq's clock)
    t0 = time.time()
    emb = embed_users(model, ds, device=DEVICE, user_ids=uids, cutoffs={u: cut_us for u in uids})
    print(f"{cut.date()}: {len(emb):,} of {len(uids):,} embedded in {time.time() - t0:.0f}s")
    emb_parts.append(pl.DataFrame({"user_id": list(emb), "eval_ts": [cut] * len(emb),
                                   "embedding": [v.astype(np.float32) for v in emb.values()]},
                                  schema_overrides={"eval_ts": pl.Datetime("us"),
                                                    "embedding": pl.Array(pl.Float32, 192)}))
emb_all = pl.concat(emb_parts)
data = all_rows.join(emb_all, on=["user_id", "eval_ts"], how="inner")
data = data.join(test_rows.select("user_id", "eval_ts", "customer_group"), on=["user_id", "eval_ts"], how="left")
print(f"{all_rows.height:,} labelled rows -> {data.height:,} with an embedding")
for s in ("train", "val", "test"):
    part = data.filter(pl.col("split") == s)
    part.write_parquet(OUT / f"embeddings/{s}.parquet")
    print(f"{s:5}: {part.height:6,} rows, {int(part['label'].sum()):3} defaulters, "
          f"{part['user_id'].n_unique():,} customers")
""")

md(r"""
---
## 9. Leakage and sanity checks

These checks should **fail loudly** if something is wrong:

| check | what it protects against |
|---|---|
| A. no train label window ends after the test cut | train labels taken from the test period |
| B. no customer in both train and val | the same default counted in train and val, making val look too good |
| C. on a sample of records, the truncated history has **no event ≥ `eval_ts`** and a lifelong date after the cut is removed | events from after the cut reaching the embedding |
| D. the same customer's embedding **differs** between cuts | truncation silently not applied (all cuts would look the same) |
| E. no leaky attribute is left in the tokenized profiles | end-of-period state reaching the embedding |
| F. every labelled row has an embedding; no NaN | silent row loss |
""")

code(r"""
# A
assert max(c + HORIZON for c in TRAIN_CUTS) <= TEST_CUT
# B
tr_u = set(data.filter(pl.col("split") == "train")["user_id"]); va_u = set(data.filter(pl.col("split") == "val")["user_id"])
assert not (tr_u & va_u)
# C: re-run pragmatiq's truncation by hand on a sample and look at what is left
rng = np.random.default_rng(SEED)
sample = data.sample(n=300, seed=SEED)
n_cut_events, n_cut_life = 0, 0
for u, t in zip(sample["user_id"], sample["eval_ts"]):
    rec = ds.get(u)
    cut_us = int(pd.Timestamp(t).value // 1_000)
    tr = truncate_record(rec, cut_us)
    assert tr.event_ts.size == 0 or tr.event_ts.max() < cut_us, u
    assert not np.any(tr.prof_ts >= cut_us), u
    n_cut_events += rec.event_ts.size - tr.event_ts.size
    n_cut_life += int(np.sum(rec.prof_ts >= cut_us))
print(f"C ok: on 300 sampled rows truncation removed {n_cut_events:,} future events and {n_cut_life} future lifelong dates")
# D
multi = data.filter(pl.col("split") != "test").group_by("user_id").len().filter(pl.col("len") == 3)["user_id"][:200]
sub = data.filter(pl.col("user_id").is_in(multi) & pl.col("eval_ts").is_in(TRAIN_CUTS[:1] + TRAIN_CUTS[-1:])).sort("user_id", "eval_ts")
a = np.stack(sub.filter(pl.col("eval_ts") == TRAIN_CUTS[0])["embedding"].to_numpy())
b = np.stack(sub.filter(pl.col("eval_ts") == TRAIN_CUTS[-1])["embedding"].to_numpy())
cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
assert cos.mean() < 0.999, "embeddings identical across cuts: truncation not applied?"
print(f"D ok: same customer, cut 2026-04 vs 2026-10: cosine mean {cos.mean():.3f} (min {cos.min():.3f})")
# E
kv = json.loads((TOK / "tokenizer/tokenizer.json").read_text())["key_vocab"]
leaky_ids = {kv[k] for k in LEAKY_ATTRS + LEAKY_LIFELONG if k in kv}
kept_ids = {kv[k] for k in kept_keys if k in kv}
assert len(leaky_ids) >= len(LEAKY_ATTRS) and kept_ids, "key vocab lookup failed: check would be vacuous"
n_leak, n_kept = 0, 0
for u in sample["user_id"]:
    pk = ds.get(u).prof_key_ids
    n_leak += int(np.isin(pk, list(leaky_ids)).sum()); n_kept += int(np.isin(pk, list(kept_ids)).sum())
assert n_leak == 0, f"{n_leak} leaky profile tokens"
assert n_kept > 0.5 * len(sample) * len(kept_keys), "kept demographics missing from tokenized profiles"
print(f"E ok: 0 leaky profile tokens, {n_kept:,} kept-demographic tokens in 300 sampled profiles")
# F
assert data.height == all_rows.height, f"{all_rows.height - data.height} labelled rows have no embedding"
assert np.isfinite(np.stack(data["embedding"].to_numpy())).all()
print("F ok: every labelled row has a finite 192-d embedding")
""")

md(r"""
---
## 10. Smoke check: is there signal? (this is **not** the head)

**What:** a plain logistic regression on the frozen embeddings, fit on **train**, scored on **val** and
**test**.

**Why:** a cheap end-to-end test of the pipeline. If ROC-AUC were about 0.5 everywhere, a label, cut or join
would probably be broken, and that's better found before building the real head. With so few test
defaulters we report a 95% bootstrap range, as notebook 04 does.
""")

code(r"""
def xy(split, extra=None):
    d = data.filter(pl.col("split") == split)
    if extra is not None:
        d = d.filter(extra)
    return np.stack(d["embedding"].to_numpy()).astype("float32"), d["label"].to_numpy()

def recall_at(y, p, frac=0.05):
    k = max(1, int(round(frac * len(y))))
    return y[np.argsort(-p, kind="stable")[:k]].sum() / y.sum()

def evaluate(name, y, p, n_boot=1000):
    rng = np.random.default_rng(SEED)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            stats.append((roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i]), recall_at(y[i], p[i])))
    lo, hi = np.percentile(stats, [2.5, 97.5], axis=0)
    pt = (roc_auc_score(y, p), average_precision_score(y, p), recall_at(y, p))
    f = lambda j: f"{pt[j]:.3f} ({lo[j]:.3f}-{hi[j]:.3f})"
    return {"set": name, "rows": len(y), "defaulters": int(y.sum()), "base rate": f"{y.mean():.4f}",
            "ROC-AUC": f(0), "PR-AUC": f(1), "recall@5%": f(2)}

x_tr, y_tr = xy("train")
lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
lr.fit(x_tr, y_tr)
res = []
for name, extra in [("val", None), ("test (all)", None),
                    ("test (customers not in head-train)", pl.col("customer_group") != "train")]:
    x, y = xy("val" if name == "val" else "test", extra)
    res.append(evaluate(name, y, lr.predict_proba(x)[:, 1]))
display(pd.DataFrame(res).set_index("set"))
""")

md(r"""
---
## 11. Files written, what's next, and known limits

### Files (under `data/credit_risk/`)

| file | rows | use |
|---|---|---|
| `labels/default_12m_train.parquet` | train + val rows: `user_id, eval_ts, label, split` | label table for the head |
| `labels/default_12m_test.parquet` | test rows (+ `customer_group`) | final evaluation only |
| `labels/pragmatiq/default_12m_<cut>.parquet` | **one row per user**, one file per cut | input for `pragmatiq finetune` / `probe` (they key by `user_id`) |
| `embeddings/{train,val,test}.parquet` | `+ embedding[192]` | frozen-embedding heads (LR / GBDT / MLP) |
| `tok_pit/` | tokenized shards, fm_10k tokenizer, leaky attributes removed | LoRA / full fine-tune (history is cut at `eval_ts` by pragmatiq) |
| `split_manifest.json` | cut dates, rules, counts | reproducibility |

### Next: training the head

- **Frozen backbone, small head:** load `embeddings/train.parquet`, fit on `train`, early-stop / tune on
  `val`, report once on `test`. Use `pos_weight` ≈ negatives / positives, or a balanced class weight, as in
  notebook 04 §3.5.
- **LoRA + head through pragmatiq:** `api.finetune(OUT/"tok_pit", FM_RUN, label_path=...)`. pragmatiq cuts the
  history at `eval_ts` itself. One limit: it takes **one row per user**, so pass one per-cut file
  (`labels/pragmatiq/...2026-10-01.parquet`), or merge cuts yourself in a custom loop. Its internal val
  split is its own, so score the final model on `default_12m_test.parquet`.

### Known limits (read before reporting numbers)

1. **The backbone saw every customer's whole future during pretraining.** fm_10k was pretrained on all events
   of all 9,585 customers up to 2028-10. That covers the train, val **and** test label windows. It never saw
   labels, but it saw the delinquency events behind them, so **val and test numbers are optimistic**, including
   the "not in head-train" slice. The tokenizer's numeric bins and vocabulary were also fitted on the full
   period (a minor effect). For a clean result:
   (a) filter events to `ts < 2027-10-01` (and lifelong dates the same way);
   (b) hold out the val customers plus a share of test-only customers from pretraining;
   (c) fit a **new** tokenizer on that pre-cut data, then pretrain with the same `run.yaml` (about 15 min on
   this A10G: 1,013 steps at about 310k tok/s);
   (d) re-run this notebook with `FM_RUN` pointing to the new run.
2. **Few positives.** About 40 test defaulters means wide ranges. Always report the bootstrap range and
   compare models on the same rows.
3. **No `product_id` in events.** (Collections `dpd_at_action` rows are used too.) Default is per customer, and "prior default" exclusion is
   "any default before the cut" (strict: cured customers are dropped too).
4. **Kept demographics are end-of-period values** (income band, employment, …). They are low risk but not
   strictly point-in-time. Drop them too if an audit needs strict as-of data.
5. **History length differs**: 6-12 months for train cuts, 24 months for the test cut. That's realistic
   (in production you use all history), but it is a mild shift between train and test.
""")

code(r"""
for cut in TRAIN_CUTS + [TEST_CUT]:
    (all_rows.filter(pl.col("eval_ts") == cut).select("user_id", "eval_ts", "label")
     .write_parquet(OUT / f"labels/pragmatiq/default_12m_{cut.date()}.parquet"))

manifest_out = {
    "task": "default within 12 months of eval_ts (any product dpd>=90 or CHARGED_OFF)",
    "train_cuts": [str(c.date()) for c in TRAIN_CUTS], "test_cut": str(TEST_CUT.date()),
    "horizon_months": 12, "dpd_default": DPD_DEFAULT, "data_end": str(DATA_END),
    "eligibility": ["event before cut", "no default before cut", "event inside label window"],
    "val": "20% of train customers, grouped by user_id, stratified on ever-positive, seed 0",
    "leaky_attributes_removed": LEAKY_ATTRS,
    "leaky_lifelong_removed": LEAKY_LIFELONG,
    "backbone": str(FM_RUN.relative_to(ROOT)), "tokenizer_hash": run_hash,
    "counts": {s: {"rows": data.filter(pl.col("split") == s).height,
                   "defaulters": int(data.filter(pl.col("split") == s)["label"].sum())}
               for s in ("train", "val", "test")},
}
(OUT / "split_manifest.json").write_text(json.dumps(manifest_out, indent=2))
print(json.dumps(manifest_out, indent=2))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
