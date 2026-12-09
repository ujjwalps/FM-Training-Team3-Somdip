"""Builds notebook/06_credit_risk_head_training.ipynb."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 06 · Credit risk: training a head on fm_10k

**Task:** will the customer default (any product 90+ days past due, or charged off) in the 12 months after
`eval_ts`?
**Input:** everything notebook 05 wrote to `data/credit_risk/` (labels, customer split, embeddings cut at
`eval_ts`, leak-free tokenized shards).

A **head** is a small model that maps the foundation model's 192-number user embedding to a default score. We
train it two ways:

| approach | what trains | cost | when it wins |
|---|---|---|---|
| **A. frozen backbone** | only the head (LR / GBDT / MLP) on the precomputed embeddings | seconds | few labels (our case: 95 train + 26 val default rows) |
| **B. LoRA + head** | the head **and** small low-rank adapters inside the backbone, end to end on the tokens | about 30-60 min on the A10G | more labels, or when the embedding misses task-specific detail |

We also train a **no-FM baseline** on simple delinquency features. A head only earns its place if it beats
what a credit analyst would build in an hour.

### Protocol (fixed before looking at test)
1. Fit on `train`, and choose hyperparameters / early-stop on `val`. Both use the 2026 cut dates, and val
   customers never appear in train.
2. Pick **one** final model by val ROC-AUC.
3. Score `test` (cut 2027-10-01, out of time) once. All models are shown for transparency, but the choice
   was made on val.
4. Calibrate the chosen model's probabilities on val (Platt), and check them on test.
""")

code(r"""
import os
os.environ["TQDM_DISABLE"] = "1"
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
import torch
from dateutil.relativedelta import relativedelta
from IPython.display import display
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 220)
ROOT = Path.cwd().parent if Path.cwd().name == "notebook" else Path.cwd()
CR = ROOT / "data/credit_risk"
FM_RUN = ROOT / "runs/fm_10k"
OUT = ROOT / "runs/credit_risk_heads"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
RUN_LORA = True          # approach B takes about 40-80 min on the A10G; set False to skip

split_manifest = json.loads((CR / "split_manifest.json").read_text())
print(json.dumps({k: split_manifest[k] for k in ("train_cuts", "test_cut", "counts")}, indent=1))

data = {s: pl.read_parquet(CR / f"embeddings/{s}.parquet") for s in ("train", "val", "test")}
for s, d in data.items():
    print(f"{s:5}: {d.height:6,} rows | {d['user_id'].n_unique():5,} customers | "
          f"{int(d['label'].sum()):3} defaulters ({d['label'].mean():.2%})")
assert not set(data["train"]["user_id"]) & set(data["val"]["user_id"]), "train/val customer overlap"
""")

md(r"""
---
## 1. How we score a model

| measure | question | random |
|---|---|---|
| **ROC-AUC** | how often does a random defaulter score above a random non-defaulter? | 0.5 |
| **PR-AUC** | how clean is the top of the list? | the default rate (about 0.005) |
| **recall@5%** | reviewing the top 5% of scores, what share of defaulters do we catch? | 0.05 |

**95% range by customer bootstrap:** we resample **customers**, not rows. A val customer can have up to 3
rows (one per cut), and those rows are not independent. Resampling rows would make the range look narrower
than it really is.
""")

code(r"""
def recall_at(y, p, frac=0.05):
    k = max(1, int(round(frac * len(y))))
    return y[np.argsort(-p, kind="stable")[:k]].sum() / max(y.sum(), 1)

def evaluate(name, d, p, n_boot=1000):
    y = d["label"].to_numpy(); users = d["user_id"].to_numpy()
    uniq, inv = np.unique(users, return_inverse=True)
    rows_of = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(SEED); stats = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniq), len(uniq))])
        if 0 < y[idx].sum() < len(idx):
            stats.append((roc_auc_score(y[idx], p[idx]), average_precision_score(y[idx], p[idx]), recall_at(y[idx], p[idx])))
    lo, hi = np.percentile(stats, [2.5, 97.5], axis=0)
    pt = (roc_auc_score(y, p), average_precision_score(y, p), recall_at(y, p))
    k = int(round(0.05 * len(y)))
    return {"model": name, "ROC-AUC": round(pt[0], 3), "ROC 95%": f"{lo[0]:.3f}-{hi[0]:.3f}",
            "PR-AUC": round(pt[1], 3), "PR 95%": f"{lo[1]:.3f}-{hi[1]:.3f}",
            "recall@5%": round(pt[2], 3), "caught top5%": f"{int(y[np.argsort(-p, kind='stable')[:k]].sum())}/{int(y.sum())}"}

X = {s: np.stack(d["embedding"].to_numpy()).astype("float32") for s, d in data.items()}
Y = {s: d["label"].to_numpy().astype("int64") for s, d in data.items()}
scores = {}          # model -> {"val": p, "test": p}
val_rows = []        # val results, used for model choice
""")

md(r"""
---
## 2. No-FM baseline: hand-made delinquency features

**Why:** past delinquency is the strongest single predictor of default. If the FM heads can't beat a GBDT on
"max days past due in the last 6 months", the embedding adds nothing for this task. That would be useful to
know.

All features use **only events before `eval_ts`**, the same rule the embeddings follow:
max days past due over the last 3 / 6 / 12 months and ever, the latest days past due, the number of
collections actions in the last 6 months, event counts (all / last 3 months, by source), days since the last
event, and tenure in the data.
""")

code(r"""
events = pl.scan_parquet(ROOT / "data/intake_out_10k/events.parquet")
def field(name):
    return pl.col("fields").list.eval(pl.element().filter(pl.element().struct.field("key") == name)
                                      .struct.field("value")).list.first()
has = lambda k: pl.col("fields").list.eval(pl.element().struct.field("key") == k).list.any()
dq = (events.filter(((pl.col("source") == "transaction") & has("days_delinquent"))
                    | ((pl.col("source") == "communication") & has("dpd_at_action")))
      .select("user_id", "ts", "source",
              pl.coalesce(field("days_delinquent"), field("dpd_at_action")).cast(pl.Int64).alias("dpd"))
      .collect())

def hand_features(cut):
    m = lambda n: cut - relativedelta(months=n)
    d = dq.filter(pl.col("ts") < cut)
    f1 = d.group_by("user_id").agg(
        *[pl.col("dpd").filter(pl.col("ts") >= m(n)).max().alias(f"max_dpd_{n}m") for n in (3, 6, 12)],
        pl.col("dpd").max().alias("max_dpd_ever"),
        pl.col("dpd").sort_by("ts").last().alias("last_dpd"),
        ((pl.col("source") == "communication") & (pl.col("ts") >= m(6))).sum().alias("n_collections_6m"),
        pl.len().alias("n_dpd_changes"))
    f2 = (events.filter(pl.col("ts") < cut).group_by("user_id").agg(
        pl.len().alias("n_events"),
        (pl.col("ts") >= m(3)).sum().alias("n_events_3m"),
        *[((pl.col("source") == s) & (pl.col("ts") >= m(3))).sum().alias(f"n_{s}_3m")
          for s in ("transaction", "app", "communication")],
        pl.col("ts").min().alias("first_ts"), pl.col("ts").max().alias("last_ts")).collect())
    f = f2.join(f1, on="user_id", how="left").with_columns(
        ((pl.lit(cut) - pl.col("last_ts")).dt.total_days()).alias("days_since_last_event"),
        ((pl.lit(cut) - pl.col("first_ts")).dt.total_days()).alias("days_in_data"),
        pl.lit(cut).cast(pl.Datetime("us")).alias("eval_ts")).drop("first_ts", "last_ts")
    return f

cuts = sorted(set().union(*[set(d["eval_ts"].to_list()) for d in data.values()]))
t0 = time.time()
hf = pl.concat([hand_features(c) for c in cuts])
HAND_COLS = [c for c in hf.columns if c not in ("user_id", "eval_ts")]
H = {s: d.select("user_id", "eval_ts").join(hf, on=["user_id", "eval_ts"], how="left")
         .select(HAND_COLS).to_numpy().astype("float32") for s, d in data.items()}
print(f"{len(HAND_COLS)} features for {len(cuts)} cuts in {time.time() - t0:.0f}s:", HAND_COLS)
display(pd.DataFrame(H["train"], columns=HAND_COLS).assign(label=Y["train"]).groupby("label").mean().T.round(1))
""")

md(r"""
**GBDT settings, chosen on val from a small grid.** We keep it small because there are only 95 train
default rows. `min_samples_leaf >= 50` stops a leaf from memorising single defaulters. GBDT handles missing
values (customers with no delinquency rows) natively.
""")

code(r"""
def fit_gbdt(xtr, ytr, xva, yva, name):
    best = None
    for lr_ in (0.03, 0.1):
        for leaves in (7, 15):
            for msl in (50, 100):
                m = HistGradientBoostingClassifier(learning_rate=lr_, max_iter=300, max_leaf_nodes=leaves,
                                                   min_samples_leaf=msl, l2_regularization=1.0,
                                                   early_stopping=False, random_state=SEED).fit(xtr, ytr)
                auc = roc_auc_score(yva, m.predict_proba(xva)[:, 1])
                if best is None or auc > best[0]:
                    best = (auc, m, dict(learning_rate=lr_, max_leaf_nodes=leaves, min_samples_leaf=msl))
    print(f"{name}: best val ROC-AUC {best[0]:.3f} with {best[2]}")
    return best[1]

def record(name, model_or_scores, xs=None):
    if xs is None:
        scores[name] = model_or_scores
    else:
        scores[name] = {s: model_or_scores.predict_proba(xs[s])[:, 1] for s in ("val", "test")}
    val_rows.append(evaluate(name, data["val"], scores[name]["val"]))

gbdt_hand = fit_gbdt(H["train"], Y["train"], H["val"], Y["val"], "GBDT hand features")
record("baseline: GBDT on hand features", gbdt_hand, H)
display(pd.DataFrame(val_rows).set_index("model"))
""")

md(r"""
---
## 3. Approach A: heads on the frozen embedding

The backbone is not touched. Each head reads the 192-number embedding computed in notebook 05, with history
cut at `eval_ts`.

### 3.1 Logistic regression
The simplest head: one weight per embedding dimension. `StandardScaler` is fitted on train only.
`class_weight="balanced"` gives the rare defaulters as much total weight as the non-defaulters. `C` (the
inverse penalty strength) is chosen on val. With 95 positives and 192 inputs, a strong penalty is
usually best.
""")

code(r"""
best = None
for C in (0.001, 0.003, 0.01, 0.03, 0.1, 1.0):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
    m.fit(X["train"], Y["train"])
    auc = roc_auc_score(Y["val"], m.predict_proba(X["val"])[:, 1])
    print(f"C={C:<6} val ROC-AUC {auc:.3f}")
    if best is None or auc > best[0]:
        best = (auc, m, C)
lr_head = best[1]
record(f"A: LR head (C={best[2]})", lr_head, X)
""")

md(r"""
### 3.2 GBDT on the embedding
Trees can find interactions between embedding dimensions that LR can't. They use the same small grid as the
baseline.
""")

code(r"""
gbdt_emb = fit_gbdt(X["train"], Y["train"], X["val"], Y["val"], "GBDT embedding")
record("A: GBDT head", gbdt_emb, X)
""")

md(r"""
### 3.3 MLP head (PyTorch), seed ensemble
192 → 128 → 64 → 1 with ReLU and dropout 0.3, as in notebook 04 §3.5. Two changes:
- **Early stopping on our val set** (customer-disjoint, 2026 cuts), not on a random 20% of train rows. A
  row-level split would put the same customer on both sides.
- We stop on **val ROC-AUC** (patience 15), not val loss, because ROC-AUC is the metric we choose models by.
- `pos_weight` = negatives / positives, so a missed defaulter costs as much as all the false alarms on
  non-defaulters combined.
- **5 seeds, averaged.** With so few positives a single MLP run is noisy, and averaging reduces that.
""")

code(r"""
scaler = StandardScaler().fit(X["train"])
Xs = {s: scaler.transform(X[s]).astype("float32") for s in X}

def train_mlp(seed, max_epochs=200, patience=15):
    torch.manual_seed(seed)
    t = lambda a: torch.tensor(a, device=DEVICE)
    xa, ya, xv = t(Xs["train"]), t(Y["train"].astype("float32")), t(Xs["val"])
    net = torch.nn.Sequential(torch.nn.Linear(192, 128), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                              torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                              torch.nn.Linear(64, 1)).to(DEVICE)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=t([(len(ya) - ya.sum().item()) / ya.sum().item()]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(seed)
    best_auc, best_state, waited, hist = -1, None, 0, []
    for ep in range(max_epochs):
        net.train()
        for idx in torch.randperm(len(xa), generator=gen).split(256):
            idx = idx.to(DEVICE); opt.zero_grad()
            loss_fn(net(xa[idx]).squeeze(1), ya[idx]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(Y["val"], net(xv).squeeze(1).cpu().numpy())
        hist.append(auc)
        if auc > best_auc + 1e-4:
            best_auc, waited = auc, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(best_state); net.eval()
    return net, best_auc, ep + 1

mlps = []
for s in range(5):
    net, auc, ep = train_mlp(SEED + s)
    mlps.append(net)
    print(f"seed {s}: best val ROC-AUC {auc:.3f} after {ep} epochs")

def mlp_predict(xs):
    with torch.no_grad():
        x = torch.tensor(xs, device=DEVICE)
        return np.mean([torch.sigmoid(n(x).squeeze(1)).cpu().numpy() for n in mlps], axis=0)
record("A: MLP head (5-seed avg)", {s: mlp_predict(Xs[s]) for s in ("val", "test")})
""")

md(r"""
### 3.4 Embedding + hand features
**Why:** the embedding and explicit delinquency features may carry different information. If this beats both
the baseline and the pure-embedding GBDT, the FM adds something **on top of** standard credit features. That
is the business case for using it.
""")

code(r"""
XH = {s: np.hstack([X[s], H[s]]) for s in X}
gbdt_both = fit_gbdt(XH["train"], Y["train"], XH["val"], Y["val"], "GBDT embedding+hand")
record("A: GBDT on embedding + hand features", gbdt_both, XH)
display(pd.DataFrame(val_rows).set_index("model"))
""")

md(r"""
---
## 4. Approach B: LoRA adapters + head, trained end to end

Instead of a fixed embedding, the backbone **adapts** to the task. Small low-rank matrices (LoRA, rank 8) are
added to its linear layers. Only those and a linear `ClassificationHead` are trained, and the 192-d
backbone weights stay frozen. This is the same machinery as `pragmatiq finetune`. We write the loop
ourselves for four reasons:

| `pragmatiq finetune` does | we need | why |
|---|---|---|
| one row per user (one cutoff per user) | 3 train cuts per user | about 3× more default rows |
| its own random val split | **our** customer-disjoint val | comparable with approach A, and no customer leak |
| plain cross-entropy | class-weighted loss + negative down-sampling | about 0.5% positives: unweighted training predicts "never defaults" |
| returns only metrics | the trained adapters + head | to score test and save the model |

Each epoch: for each train cut, all defaulters plus a fresh random **25% of non-defaulters**. That makes
epochs about 4× faster, and a new sample each epoch means every non-defaulter is still seen. History is cut at
the cut date by pragmatiq's `TruncatingCollator`, as in notebook 05.

**Training recipe, and why (fixes from the first run).** The first version of this cell trained LoRA at lr 1e-3
with one optimiser step per batch, and scored test at ROC-AUC 0.42 (val about 0.5 every epoch). The debug runs
in `logs/credit_risk/lora_debug/` (LOG.md) traced it to three causes and checked the fix:

| problem in run 1 | cause | fix here |
|---|---|---|
| about 5k optimiser steps per epoch, each on **1 user** | `DynamicBatchSampler` budgets tokens on the *full* history, not the truncated one, so 96% of batches hold one user | **accumulate gradients over about 64 users** per optimiser step |
| LoRA weights grew large (max ‖B‖ about 2.1) and flattened the embedding | lr 1e-3 on single-user, high-weight steps | **LoRA lr 1e-4**, head lr 1e-3 (two AdamW groups, no weight decay on LoRA) |
| only 4 distinct val scores | the head ran inside bf16 autocast, so scores were rounded to a few values | **head in fp32** outside autocast; scores are fp32 softmax |
| class weight had no effect on 1-user batches | mean-reduced weighted CE divides the weight back out | **sum-reduced** weighted CE ÷ users per step |
| dropout noise on a tiny signal | backbone in train mode | **backbone in eval mode** (LoRA still trains, there is just no dropout) |

Batches from the 3 train cuts are **interleaved in random order**, so one optimiser step mixes cuts. To fit
the shared 15 GB machine, an epoch walks the token shards **one at a time** (random order), so only one large
shard is decoded in memory at once. The shard is read in small batches: pragmatiq's whole-file read peaks at
about 7 GB for the largest shard, and two earlier tries of this cell were killed for lack of memory. The log
prints the number of distinct val scores and max ‖LoRA B‖ each epoch, so a collapse like run 1 is visible at once.
On a 1-cut debug subset this recipe climbed 0.52 → 0.70 → 0.73 → 0.78 val AUC over 4 epochs.
""")

code(r"""
from pragmatiq.data.collate import TruncatingCollator
from pragmatiq.data.dataset import DynamicBatchSampler, ShardDataLoader, ShardDataset
from pragmatiq.models.heads import ClassificationHead
from pragmatiq.models.lora import inject_lora, lora_parameters, mark_only_lora_trainable
from pragmatiq.models.pragmatiq import PragmaModel
import gc
import pyarrow as pa
import pyarrow.parquet as pq
import torch.nn.functional as F

TOKEN_BUDGET = 24_576       # the pretraining budget: fits the A10G with backward through the backbone
NEG_FRAC, MAX_EPOCHS, PATIENCE = 0.25, 8, 3
HEAD_LR, LORA_LR, ACC_USERS = 1e-3, 1e-4, 64   # see the table above for why
cut_us = lambda t: int(pd.Timestamp(t).value // 1_000)
AC = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda")

def batches(ds, users, cut, shuffle, epoch, prefetch=2):
    pos_of = {u: i for i, u in enumerate(ds.index.order)}
    sampler = DynamicBatchSampler(ds.index, token_budget=TOKEN_BUDGET, shuffle=shuffle, seed=SEED,
                                  subset=sorted(pos_of[u] for u in users if u in pos_of))
    sampler.set_epoch(epoch)
    coll = TruncatingCollator({u: cut_us(cut) for u in users}, max_events=ds.max_events)
    return ShardDataLoader(ds, sampler, collator=coll, prefetch=prefetch, pin_memory=False)

def interleave(iters, rng):
    # draw the next batch from a randomly chosen cut until every cut is used up
    iters = list(iters)
    while iters:
        i = int(rng.integers(len(iters)))
        try:
            yield next(iters[i][1]), iters[i][0]
        except StopIteration:
            iters.pop(i)

def by_shard(users):
    # split users by the shard that stores them, so only one big shard has to sit in memory at a time
    out = {}
    for u in users:
        if u in SHARD_OF:
            out.setdefault(SHARD_OF[u], set()).add(u)
    return out

# Host memory. pragmatiq reads a whole shard with pq.read_table: for the 1.75 GB band-5 shard that peaks at about
# 7 GB (pyarrow's mimalloc pool keeps the decode scratch) and it loads the next shard before evicting the last.
# On this shared 15 GB machine that got the kernel OOM-killed twice. This reader is byte-identical (checked) but
# reads in 512-row batches with the system allocator (peak about 2.5 GB) and holds ONE shard at a time.
pa.set_memory_pool(pa.system_memory_pool())

def drop_cache(ds):
    ds._cache.clear(); ds._cached_bytes = 0
    gc.collect(); pa.default_memory_pool().release_unused()

class LowMemShardDataset(ShardDataset):
    def _shard_table(self, band, shard):
        key = (band, shard)
        if key in self._cache:
            return self._cache[key]
        drop_cache(self)
        pf = pq.ParquetFile(self.dir / "shards" / f"band{band}_shard{shard:05d}.parquet")
        table = pa.Table.from_batches(list(pf.iter_batches(batch_size=512, use_threads=False)), schema=pf.schema_arrow)
        self._cache[key] = table; self._cached_bytes = int(table.nbytes)
        return table

def lora_scores(model, head, ds, d):
    # score every (user, eval_ts) row in d; returns fp32 P(default) aligned to d's rows.
    # Shard-major order: each large shard is decoded once per call, not once per cut.
    model.eval(); head.eval(); out = {}
    per_cut = {cut: by_shard(set(d.filter(pl.col("eval_ts") == cut)["user_id"]))
               for cut in d["eval_ts"].unique().sort().to_list()}
    for g in sorted({g for groups in per_cut.values() for g in groups}):
        drop_cache(ds)
        for cut, groups in per_cut.items():
            if g not in groups:
                continue
            for b in batches(ds, groups[g], cut, shuffle=False, epoch=0, prefetch=0):
                b = b.to(DEVICE)
                with torch.no_grad():
                    with AC():
                        z = model.embed_users(b)
                    p = torch.softmax(head(z.float()), -1)[:, 1].double().cpu().numpy()   # fp32 head
                out.update({(u, cut): float(pi) for u, pi in zip(b.user_ids, p)})
    return np.array([out[(u, t)] for u, t in zip(d["user_id"], d["eval_ts"])])

def lora_b_norm(model):
    return max([q.norm().item() for n_, q in model.named_parameters() if "lora_b" in n_.lower()] or [0.0])

if RUN_LORA:
    torch.manual_seed(SEED)
    # The sampler would shuffle users across the two big band-5 shards, so we walk the data ONE SHARD AT A TIME
    # (random shard order each epoch, cuts mixed inside a shard) and keep one decoded shard in memory.
    ds = LowMemShardDataset(CR / "tok_pit")
    SHARD_OF = {u: ((m := ds.index.meta(u)).band, m.shard) for u in ds.index.order}
    model = PragmaModel.from_pretrained(FM_RUN, device=DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    n_adapted = inject_lora(model, rank=8, alpha=8.0)
    mark_only_lora_trainable(model)
    model.to(DEVICE)
    head = ClassificationHead(model.config.dim, n_classes=2).to(DEVICE).float()
    lora_ps = [p for p in model.parameters() if p.requires_grad]
    params = lora_ps + list(head.parameters())
    print(f"LoRA adapters: {n_adapted} layers, trainable params: {sum(p.numel() for p in params):,}")
    opt = torch.optim.AdamW([{"params": list(head.parameters()), "lr": HEAD_LR, "weight_decay": 0.01},
                             {"params": lora_ps, "lr": LORA_LR, "weight_decay": 0.0}])
    tr = data["train"]
    pos_rate = tr["label"].mean()
    # weight positives so they balance the down-sampled negatives
    w_pos = (1 - pos_rate) * NEG_FRAC / pos_rate
    class_w = torch.tensor([1.0, w_pos], device=DEVICE, dtype=torch.float32)
    print(f"positive class weight {w_pos:.1f}, {ACC_USERS} users per optimiser step")
    rng = np.random.default_rng(SEED)
    cuts = tr["eval_ts"].unique().sort().to_list()
    p_val = lora_scores(model, head, ds, data["val"])
    print(f"epoch 0 (untrained head): val ROC-AUC {roc_auc_score(Y['val'], p_val):.3f}, "
          f"{len(np.unique(p_val)):,} distinct scores")
    best_auc, best_state, waited, hist = -1.0, None, 0, []
    for epoch in range(MAX_EPOCHS):
        t0 = time.time(); model.eval(); head.train()   # LoRA still learns; eval only turns dropout off
        lab, picked = {}, {}
        for cut in cuts:
            dc = tr.filter(pl.col("eval_ts") == cut)
            neg = dc.filter(pl.col("label") == 0)["user_id"].to_numpy()
            picked[cut] = by_shard(set(dc.filter(pl.col("label") == 1)["user_id"])
                                   | set(rng.choice(neg, int(NEG_FRAC * len(neg)), replace=False)))
            lab.update({(u, cut): int(l) for u, l in zip(dc["user_id"], dc["label"])})
        shards = sorted({g for c in cuts for g in picked[c]})
        def epoch_batches():
            for gi in rng.permutation(len(shards)):          # random shard order, cuts mixed inside a shard
                g = shards[gi]
                drop_cache(ds)
                loaders = [(c, iter(batches(ds, picked[c][g], c, shuffle=True, epoch=epoch, prefetch=0)))
                           for c in cuts if g in picked[c]]
                yield from interleave(loaders, rng)
        n_seen, n_steps, acc, loss_sum = 0, 0, 0, 0.0
        opt.zero_grad(set_to_none=True)
        for b, cut in epoch_batches():
            b = b.to(DEVICE)
            y = torch.tensor([lab[(u, cut)] for u in b.user_ids], device=DEVICE, dtype=torch.long)
            with AC():
                z = model.embed_users(b)
            loss = F.cross_entropy(head(z.float()), y, weight=class_w, reduction="sum")
            (loss / ACC_USERS).backward()
            loss_sum += loss.item(); acc += len(b.user_ids); n_seen += len(b.user_ids)
            if acc >= ACC_USERS:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
                acc = 0; n_steps += 1
        if acc:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); n_steps += 1
        t_train = time.time() - t0
        p_val = lora_scores(model, head, ds, data["val"])
        auc = roc_auc_score(Y["val"], p_val); hist.append(auc)
        print(f"epoch {epoch + 1}: {n_seen:,} train rows, {n_steps} optimiser steps, loss/row {loss_sum / n_seen:.3f}, "
              f"max |LoRA B| {lora_b_norm(model):.3f} | val ROC-AUC {auc:.3f}, {len(np.unique(p_val)):,} distinct "
              f"scores | train {t_train:.0f}s, total {time.time() - t0:.0f}s", flush=True)
        if auc > best_auc + 1e-4:
            best_auc, waited = auc, 0
            best_state = {"head": {k: v.detach().clone() for k, v in head.state_dict().items()},
                          "lora": {k: v.detach().clone() for k, v in model.state_dict().items() if "lora" in k}}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    head.load_state_dict(best_state["head"]); model.load_state_dict(best_state["lora"], strict=False)
    torch.save(best_state | {"rank": 8, "alpha": 8.0, "backbone": str(FM_RUN), "val_auc_history": hist,
                             "recipe": {"head_lr": HEAD_LR, "lora_lr": LORA_LR, "acc_users": ACC_USERS,
                                        "neg_frac": NEG_FRAC, "head_dtype": "fp32", "backbone_mode": "eval"}},
               OUT / "lora_head.pt")
    record("B: LoRA + linear head", {"val": lora_scores(model, head, ds, data["val"]),
                                     "test": lora_scores(model, head, ds, data["test"])})
    ds.close()
display(pd.DataFrame(val_rows).set_index("model"))
""")

md(r"""
---
## 5. Choosing the model on val, then scoring test once

The model with the best **val ROC-AUC** is the final model. Test scores for every model are shown below for
transparency. Changing the choice after looking at them would turn test into a second val set.

The test set is the **2027-10-01 cut**: one year after the train cuts, and out of time. The second test table
keeps only customers the head never trained on (`customer_group` val/new). Remember that the backbone saw all
customers during pretraining (notebook 05, known limit 1).
""")

code(r"""
val_tbl = pd.DataFrame(val_rows).set_index("model")
chosen = val_tbl["ROC-AUC"].idxmax()
print("chosen on val:", chosen)
display(val_tbl)

test_tbl = pd.DataFrame([evaluate(m, data["test"], s["test"]) for m, s in scores.items()]).set_index("model")
print("TEST (cut 2027-10-01), all customers")
display(test_tbl)

unseen = (data["test"]["customer_group"] != "train").to_numpy()
d_unseen = data["test"].filter(pl.Series(unseen))
print(f"TEST, customers not in head-train only ({unseen.sum():,} rows, {int(d_unseen['label'].sum())} defaulters)")
display(pd.DataFrame([evaluate(m, d_unseen, s["test"][unseen]) for m, s in scores.items()]).set_index("model"))
""")

md(r"""
---
## 6. Calibration: turning scores into probabilities of default

**Why:** class weights and negative down-sampling push scores **up** on purpose, so 0.6 does not mean a 60%
chance of default. Pricing, provisioning (IFRS 9 expected loss) and limit setting need a real
**probability of default**. ROC-AUC doesn't care, because ranking is unchanged.

**How:** Platt scaling, a 1-variable logistic regression of the label on logit(score), fitted on **val**. It
has 2 parameters, which suits 26 val defaulters (isotonic regression would overfit). We check it on
test: in each score band, mean predicted PD against the observed default rate.
""")

code(r"""
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
platt = LogisticRegression(C=1e6).fit(logit(scores[chosen]["val"]).reshape(-1, 1), Y["val"])
pd_test = platt.predict_proba(logit(scores[chosen]["test"]).reshape(-1, 1))[:, 1]

band = pd.qcut(pd.Series(pd_test).rank(method="first"), 5, labels=["1 low", "2", "3", "4", "5 high"])
calib = (pd.DataFrame({"band": band, "predicted PD": pd_test, "default": Y["test"]})
         .groupby("band", observed=True).agg(rows=("default", "size"), predicted_PD=("predicted PD", "mean"),
                                             observed_rate=("default", "mean"), defaulters=("default", "sum")))
print(f"test: mean predicted PD {pd_test.mean():.4f} vs observed default rate {Y['test'].mean():.4f}")
display(calib.style.format({"predicted_PD": "{:.4f}", "observed_rate": "{:.4f}"}))
""")

md(r"""
**How to read it:** in a well-calibrated model the two columns track each other, and the top band holds most
defaulters. Some drift between val (2026 cuts) and test (2027 cut) is expected, because the default rate
moves over time. In production you re-fit Platt on the latest labelled cut.

---
## 7. Saving the models and scores
""")

code(r"""
joblib.dump({"lr_head": lr_head, "gbdt_emb": gbdt_emb, "gbdt_both": gbdt_both, "gbdt_hand": gbdt_hand,
             "mlp_scaler": scaler, "platt": platt, "hand_cols": HAND_COLS}, OUT / "sklearn_heads.joblib")
torch.save([n.state_dict() for n in mlps], OUT / "mlp_heads.pt")
(data["test"].select("user_id", "eval_ts", "label", "customer_group")
 .with_columns(*[pl.Series(m, s["test"]) for m, s in scores.items()],
               pl.Series("chosen_pd", pd_test))
 .write_parquet(OUT / "test_scores.parquet"))
summary = {"chosen_model": chosen, "selection": "max val ROC-AUC (customer-disjoint val, 2026 cuts)",
           "val": val_tbl.reset_index().to_dict("records"),
           "test": test_tbl.reset_index().to_dict("records"),
           "backbone": str(FM_RUN.relative_to(ROOT)), "split_manifest": split_manifest}
(OUT / "results.json").write_text(json.dumps(summary, indent=1, default=str))
print("saved to", OUT.relative_to(ROOT), sorted(p.name for p in OUT.iterdir()))
""")

md(r"""
---
## 8. Reading the results, and what to try next

- **FM against the baseline:** compare the "A:" / "B:" rows with "baseline". Look at the 95% ranges, not only
  the point values. With about 40 test defaulters, ranges overlap unless the gap is large.
- **Embedding + hand features** is the practical candidate if it beats both the embedding-only and
  hand-only models.
- **The numbers are optimistic** until the backbone is re-pretrained on events before 2027-10-01 (notebook
  05, known limit 1). Do that before quoting a result.

**Next ideas** (in order of expected value with this little data):
1. **More labelled rows:** monthly instead of quarterly train cuts (7 cuts, 2026-04-01 to 2026-10-01; earlier
   cuts break the 6-month-history rule, and every train window must end by 2027-10-01). That's more default rows, but they are correlated, so the val split must stay grouped by
   customer.
2. **A clean backbone** (see above), then re-run notebooks 05 and 06 with `FM_RUN` pointing to it.
3. **LoRA tuning**: rank 4/16, lr 3e-4, a hidden layer in the head (`ClassificationHead(hidden=64)`).
   Only worth it when B is close to A on val.
4. **Stability:** a second test cut, for example 2027-04-01, is **not** out-of-time against these train cuts (its
   window overlaps the 2026-07/10 train windows and the test window). Train only on cuts whose windows end
   before it, or report it as not out-of-time.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
