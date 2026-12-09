"""LoRA debug experiments for notebook 06 approach B.  Run from the repo root:

    .FM_pretraining/bin/python logs/credit_risk/lora_debug/lora_debug.py exp0   # path/alignment check
    .FM_pretraining/bin/python logs/credit_risk/lora_debug/lora_debug.py exp1   # head-only dynamics on frozen z
    .FM_pretraining/bin/python logs/credit_risk/lora_debug/lora_debug.py exp2 [--lora-lr 1e-4] ...  # fixed LoRA loop

Each experiment prints a self-contained report; results are copied into LOG.md.
"""
import argparse
import os
import time

os.environ["TQDM_DISABLE"] = "1"
import numpy as np
import pandas as pd
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pragmatiq.data.collate import TruncatingCollator
from pragmatiq.data.dataset import DynamicBatchSampler, ShardDataLoader, ShardDataset
from pragmatiq.models.heads import ClassificationHead
from pragmatiq.models.lora import inject_lora, mark_only_lora_trainable
from pragmatiq.models.pragmatiq import PragmaModel

CR = "data/credit_risk"
FM_RUN = "runs/fm_10k"
DEVICE = "cuda"
SEED = 0
TOKEN_BUDGET = 24_576
cut_us = lambda t: int(pd.Timestamp(t).value // 1_000)
AC = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def load(split):
    return pl.read_parquet(f"{CR}/embeddings/{split}.parquet")


PREFETCH = int(os.environ.get("DBG_PREFETCH", "0"))   # 0: no background prefetch threads (memory)


def batches(ds, users, cut, shuffle, epoch, budget=TOKEN_BUDGET):
    pos_of = {u: i for i, u in enumerate(ds.index.order)}
    sampler = DynamicBatchSampler(ds.index, token_budget=budget, shuffle=shuffle, seed=SEED,
                                  subset=sorted(pos_of[u] for u in users if u in pos_of))
    sampler.set_epoch(epoch)
    coll = TruncatingCollator({u: cut_us(cut) for u in users}, max_events=ds.max_events)
    return ShardDataLoader(ds, sampler, collator=coll, prefetch=PREFETCH, pin_memory=False)


def loop_embed(model, ds, d, train_mode=False):
    """z for every (user, eval_ts) row of d via the 06 loop path; returns array aligned to d, batch sizes."""
    model.train(train_mode)
    out, sizes = {}, []
    for cut in d["eval_ts"].unique().sort().to_list():
        users = set(d.filter(pl.col("eval_ts") == cut)["user_id"])
        for b in batches(ds, users, cut, shuffle=False, epoch=0):
            sizes.append(len(b.user_ids))
            b = b.to(DEVICE)
            with torch.no_grad(), AC():
                z = model.embed_users(b).float().cpu().numpy()
            out.update({(u, cut): z[i] for i, u in enumerate(b.user_ids)})
    return np.stack([out[(u, t)] for u, t in zip(d["user_id"], d["eval_ts"])]), np.array(sizes)


def cos(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def exp0(args):
    """Does the 06 loop path produce the same z as notebook 05's embed_users? Train vs eval mode? Batch sizes?"""
    ds = ShardDataset(f"{CR}/tok_pit", cache_bytes=int(2e9))
    model = PragmaModel.from_pretrained(FM_RUN, device=DEVICE)
    val = load("val").filter(pl.col("eval_ts") == pd.Timestamp("2026-10-01"))
    # memory: keep users whose records live outside the largest shard (band5_shard00000, 1.84 GB decoded)
    keep = [u for u in val["user_id"] if (lambda m: not (m.band == 5 and m.shard == 0))(ds.index.meta(u))]
    val = val.filter(pl.col("user_id").is_in(keep)).sample(n=min(600, len(keep)), seed=SEED)
    ref = np.stack(val["embedding"].to_numpy())
    t0 = time.time(); z_eval, sizes = loop_embed(model, ds, val, train_mode=False)
    print(f"[exp0] eval-mode loop z vs 05 embeddings (600 val users, cut 2026-10-01): "
          f"cos mean {cos(z_eval, ref).mean():.4f} min {cos(z_eval, ref).min():.4f}  ({time.time()-t0:.0f}s)")
    z_tr, _ = loop_embed(model, ds, val, train_mode=True)
    print(f"[exp0] train-mode z vs eval-mode z: cos mean {cos(z_tr, z_eval).mean():.4f} min {cos(z_tr, z_eval).min():.4f}")
    print(f"[exp0] users per batch at budget {TOKEN_BUDGET}: mean {sizes.mean():.1f} median {np.median(sizes):.0f} "
          f"min {sizes.min()} max {sizes.max()} (n batches {len(sizes)})")
    n = np.linalg.norm(ref, axis=1)
    print(f"[exp0] |z| (05 embeddings): mean {n.mean():.2f} std {n.std():.2f}; per-dim std mean {ref.std(0).mean():.3f}, "
          f"per-dim |mean| mean {np.abs(ref.mean(0)).mean():.3f}")
    # same users: does the eval-mode loop z still separate labels like 05 z does? (tiny check, 600 rows)
    y = val["label"].to_numpy()
    print(f"[exp0] positives in this 600 sample: {int(y.sum())}")


def exp1(args):
    """Head-only on FROZEN 05 embeddings: does the 06 optimisation recipe (tiny batches, weight 53, raw z, lr 1e-3)
    learn at all? Compare against larger batches / standardised z. No backbone: seconds per run."""
    tr, va = load("train"), load("val")
    xtr, ytr = np.stack(tr["embedding"].to_numpy()).astype("float32"), tr["label"].to_numpy().astype("int64")
    xva, yva = np.stack(va["embedding"].to_numpy()).astype("float32"), va["label"].to_numpy()
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000, class_weight="balanced")).fit(xtr, ytr)
    print(f"[exp1] reference sklearn LR (C=0.001, balanced, scaled): val AUC {roc_auc_score(yva, lr.predict_proba(xva)[:,1]):.3f}")
    scaler = StandardScaler().fit(xtr)
    rng = np.random.default_rng(SEED)

    def run(bs, scaled, lr_, epochs=5, neg_frac=0.25, w_pos=None, label=""):
        torch.manual_seed(SEED)
        X = scaler.transform(xtr).astype("float32") if scaled else xtr
        V = scaler.transform(xva).astype("float32") if scaled else xva
        head = ClassificationHead(192, n_classes=2).to(DEVICE)
        opt = torch.optim.AdamW(head.parameters(), lr=lr_, weight_decay=0.01)
        p = ytr.mean(); wp = w_pos if w_pos is not None else (1 - p) * neg_frac / p
        cw = torch.tensor([1.0, float(wp)], dtype=torch.float32, device=DEVICE)
        aucs = []
        for ep in range(epochs):
            pos = np.flatnonzero(ytr == 1); neg = np.flatnonzero(ytr == 0)
            idx = np.concatenate([pos, rng.choice(neg, int(neg_frac * len(neg)), replace=False)]); rng.shuffle(idx)
            for s in range(0, len(idx), bs):
                j = idx[s:s + bs]
                x = torch.tensor(X[j], device=DEVICE); y = torch.tensor(ytr[j], device=DEVICE)
                loss = torch.nn.functional.cross_entropy(head(x), y, weight=cw)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
            with torch.no_grad():
                pv = torch.softmax(head(torch.tensor(V, device=DEVICE)), -1)[:, 1].cpu().numpy()
            aucs.append(roc_auc_score(yva, pv))
        print(f"[exp1] {label:44s} bs={bs:<4} scaled={scaled!s:5} lr={lr_:<6} val AUC by epoch: "
              + " ".join(f"{a:.3f}" for a in aucs))

    run(3, False, 1e-3, label="06 recipe (tiny batch, raw z)")
    run(3, True, 1e-3, label="tiny batch, standardised z")
    run(64, False, 1e-3, label="batch 64, raw z")
    run(64, True, 1e-3, label="batch 64, standardised z")
    run(3, False, 1e-4, label="tiny batch, raw z, lr 1e-4")


def exp2(args):
    """Fixed LoRA loop on ONE train cut, evaluated on ALL val rows: gradient accumulation, scaled head input,
    separate lrs. --no-lora runs the identical loop with the backbone frozen (head only)."""
    ds = ShardDataset(f"{CR}/tok_pit", cache_bytes=int(2e9))
    model = PragmaModel.from_pretrained(FM_RUN, device=DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    if not args.no_lora:
        inject_lora(model, rank=args.rank, alpha=float(args.rank))
        mark_only_lora_trainable(model)
    model.to(DEVICE)
    tr = load("train").filter(pl.col("eval_ts").is_in([pd.Timestamp(c) for c in args.cuts]))
    va = load("val")
    # memory (shared 15 GB machine): keep only users whose records are outside band5_shard00000 (1.84 GB decoded)
    small = {u for u in ds.index.order if not ((m := ds.index.meta(u)).band == 5 and m.shard == 0)}
    tr = tr.filter(pl.col("user_id").is_in(list(small))); va = va.filter(pl.col("user_id").is_in(list(small)))
    z05 = np.stack(load("train")["embedding"].to_numpy())
    mu, sd = torch.tensor(z05.mean(0), device=DEVICE), torch.tensor(z05.std(0) + 1e-6, device=DEVICE)
    head = ClassificationHead(192, n_classes=2).to(DEVICE)
    norm = (lambda z: (z - mu) / sd) if args.scale else (lambda z: z)
    groups = [{"params": head.parameters(), "lr": args.head_lr}]
    lora_params = [p for p in model.parameters() if p.requires_grad]
    if lora_params:
        groups.append({"params": lora_params, "lr": args.lora_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    params = lora_params + list(head.parameters())
    p = tr["label"].mean(); cw = torch.tensor([1.0, (1 - p) * args.neg_frac / p], device=DEVICE)
    print(f"[exp2] args {vars(args)}  train rows {tr.height} pos {int(tr['label'].sum())}  "
          f"trainable {sum(q.numel() for q in params):,}  pos weight {cw[1].item():.1f}")
    rng = np.random.default_rng(SEED)

    def score(d):
        model.eval(); head.eval(); out = {}
        for cut in d["eval_ts"].unique().sort().to_list():
            users = set(d.filter(pl.col("eval_ts") == cut)["user_id"])
            for b in batches(ds, users, cut, shuffle=False, epoch=0):
                b = b.to(DEVICE)
                with torch.no_grad():
                    with AC():
                        z = model.embed_users(b)
                    lg = head(norm(z.float()))                      # fp32 head (bf16 head quantised scores)
                    pr = (lg[:, 1] - lg[:, 0]).cpu().numpy()        # logit margin: same ranking, no saturation
                out.update({(u, cut): float(x) for u, x in zip(b.user_ids, pr)})
        return np.array([out[(u, t)] for u, t in zip(d["user_id"], d["eval_ts"])])

    def report(tag, t0):
        sv = score(va)
        print(f"[exp2] {tag} val AUC {roc_auc_score(va['label'], sv):.3f}  unique scores {len(np.unique(sv))}  "
              f"score std {sv.std():.4f}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"[exp2] after shard filter: train rows {tr.height} pos {int(tr['label'].sum())}; val rows {va.height} pos {int(va['label'].sum())}")
    report("epoch 0 (untrained head)", time.time())
    for ep in range(args.epochs):
        t0 = time.time(); model.train(not (args.no_lora or args.eval_backbone)); head.train(); seen = steps = 0; acc_users = 0; acc_loss = []
        opt.zero_grad(set_to_none=True)
        for cut in tr["eval_ts"].unique().sort().to_list():
            dc = tr.filter(pl.col("eval_ts") == cut)
            neg = dc.filter(pl.col("label") == 0)["user_id"].to_numpy()
            users = set(dc.filter(pl.col("label") == 1)["user_id"]) | set(rng.choice(neg, int(args.neg_frac * len(neg)), replace=False))
            lab = dict(zip(dc["user_id"], dc["label"]))
            # shuffle=False: shard-ordered batches, so a 2 GB cache does not thrash (shared machine, about 5 GB free)
            for b in batches(ds, users, cut, shuffle=False, epoch=ep):
                b = b.to(DEVICE, non_blocking=True)
                y = torch.tensor([lab[u] for u in b.user_ids], device=DEVICE)
                with AC():
                    z = model.embed_users(b)
                logits = head(norm(z.float()))                       # fp32 head
                # sum-reduced weighted CE, normalised per accumulated group below
                loss = torch.nn.functional.cross_entropy(logits.float(), y, weight=cw, reduction="sum")
                (loss / args.accum_users).backward()
                acc_users += len(b.user_ids); seen += len(b.user_ids); acc_loss.append(loss.item())
                if acc_users >= args.accum_users:
                    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
                    acc_users = 0; steps += 1
        if acc_users:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); steps += 1
        lora_norm = max([q.norm().item() for n_, q in model.named_parameters() if "lora_b" in n_] or [0.0])
        print(f"[exp2] epoch {ep+1}: {seen:,} rows, {steps} optimiser steps, mean loss/row {np.sum(acc_loss)/seen:.3f}, "
              f"max |lora_B| {lora_norm:.3f}, train {time.time()-t0:.0f}s", flush=True)
        report(f"epoch {ep+1}", time.time())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["exp0", "exp1", "exp2"])
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--scale", action="store_true")
    ap.add_argument("--eval-backbone", action="store_true", help="backbone in eval mode (no dropout) while LoRA trains")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--accum-users", type=int, default=64)
    ap.add_argument("--neg-frac", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--cuts", nargs="+", default=["2026-10-01"])
    a = ap.parse_args()
    torch.manual_seed(SEED)
    {"exp0": exp0, "exp1": exp1, "exp2": exp2}[a.exp](a)
