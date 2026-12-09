# Exploration log: queries run by the main session, in order, with key outputs

Ran with `.FM_pretraining/bin/python` from the repo root on 2026-12-09. The review subagents' own query
scripts are in `scratchpad/q*.py`, `scratchpad/chk*.py` and `scratchpad/lbl/` (their extracts are the
`*.parquet` files next to them).

## E1. Repo survey
- `git ls-files`: 134 tracked files. `du`: about 6.7 GB on disk.
- README status table said "Tokenize, pretrain, embed on the GPU server: next". In fact all are done
  (`logs/gpu_07_pretrain.log`, `gpu_08_embed.log`, `runs/fm_10k`).
- README says data is git-ignored, but `*.parquet` is tracked through **git-lfs** (`.gitattributes`).
- The root `04_downstream_tasks.ipynb` and `foundation_model_data_pipeline_validation.ipynb` are byte-identical
  to the copies in `notebook/`.
- `.FM_pretraining/` (a venv) sits at the repo root, untracked, and is not in `.gitignore`.
- fm_10k pretrain: 1,013 steps, about 1 epoch over 273.9M tokens, 310k tok/s, 5.3 GB GPU; embed: 9,585 users × 192.

## E2. Environment
- `.FM_pretraining`: pragmatiq (installed copy), torch 2.15.0+cu132, CUDA True, sklearn 1.9.1, polars 1.44.2.
- GPU: NVIDIA A10G 23 GB. 4 CPU cores. 15 GB RAM.
- Not installed at first: `nbconvert`, `nbclient`, `nbformat`. Installed with uv: `nbclient`, `nbformat`, and
  later `py-spy`. py-spy needs sudo (ptrace) to attach, so it was unusable.

## E3. Data availability
- `data/batch3_10k/10k_data/*/*.parquet` are **git-lfs pointer files (129–133 bytes)**, never pulled. The raw
  tables are not available.
- Real files: `data/intake_out_10k/events.parquet` (502 MB), `profiles.parquet`,
  `runs/fm_10k/checkpoints/last.pt`, `runs/fm_10k/tokenizer/`.
- Also pointers: `data/embeddings_10k.parquet`, `data/tok_10k/shards/*`.

## E4. events.parquet
- Schema: `user_id str, ts datetime[us] (naive), source str, fields list<struct<key,value>>`.
- Sources: `app` 18,261,022 (2025-10-01 → 2028-09-29); `communication` 11,781 (2025-06-19 → 2028-09-30);
  `transaction` 11,555,643 (2025-10-01 → 2028-10-12).
- Product snapshots appear as `transaction` rows with `days_delinquent`, `product_status`, `product_type`,
  … The mapping uses `emit: changes_only`, so later rows carry only the fields that changed.
- Collections actions appear as `communication` rows with `dpd_at_action`, `collection_stage`, …
- Mapping detail: `product_id` is dropped by the intake, so products can't be tracked one by one.

## E5. Delinquency profile (first pass, transaction rows only)
- 36,670 product-state rows. Status: ACTIVE 29,381 / null 5,570 / DORMANT 1,643 / CHARGED_OFF 68 / …
- dpd ≥ 1: 4,699; ≥ 30: 3,001; ≥ 60: 1,564; ≥ 90: 927; ≥ 120: 506; ≥ 180: 106.
- Month 2025-10-01: 25,024 rows (the full first snapshot); later about 250–350 rows a month.
- Final pass (05 notebook, with collections): 50,282 delinquency rows (45,888 transaction + 4,394
  communication). Default rows: 2,426 from 179 customers. 111 customers are caught only by dpd≥90, 0 only by
  CHARGED_OFF, and 2 only by collections `dpd_at_action`.

## E6. Candidate cut dates (first pass: eligible = history before the cut, no prior default)
| cut | eligible | excluded (prior default) | positives | rate |
|---|---|---|---|---|
| 2026-04-01 | 8,366 | 75 | 35 | 0.42% |
| 2026-07-01 | 8,530 | 79 | 41 | 0.48% |
| 2026-10-01 | 8,695 | 91 | 42 | 0.48% |
| 2027-01-01 | 8,838 | 102 | 45 | 0.51% |
| 2027-04-01 | 8,980 | 110 | 46 | 0.51% |
| 2027-10-01 | 9,246 | 135 | 42 | 0.45% |

## E7. Profiles
- Schema: `user_id, as_of (all 2028-10-13), attributes map<string,string>,
  lifelong list<struct<key, ts>>`. **`attributes` is a MAP type.** That matters when rewriting the file.
- `customer_profile` is an `entity_master` with no time column. The intake keeps the latest row, so
  re-running intake with `--now <cut>` can **not** produce point-in-time profiles.
- Ever-default rate by attribute value (base 1.79%): `customer_is_active=false` 0.26%;
  `kyc_status=EXPIRED` 0.19%; `is_cust_stat_clr_y_n=N` 4.67%; `kyc_status=UNDER_REVIEW` 5.0%. These are
  end-state signals, so they leak.
- Lifelong keys: `relationship_open_date`, `acc_cre_ts`, `relationship_close_date`, `kyc_last_review_date`
  (at most one per user, latest value).

## E8. pragmatiq internals that drove the design
- `api.embed` has **no cutoff argument**. `training.probe.embed_users(model, ds, user_ids=, cutoffs={user: µs})`
  does. Cutoffs are keyed by user, so it's one cutoff per user per call.
- `data.tokenizer.truncate_record`: drops events with `ts >= cutoff` and lifelong items with `prof_ts >= cutoff`.
  It **keeps static attributes unchanged**.
- `TruncatingCollator` truncates **first**, then applies the `max_events_per_user` cap (6,500, the most
  recent). So early cuts keep their history.
- `api.finetune` / `LoRAFineTuner`: the label table is keyed by user_id (**one row per user**). It does its
  own stratified random val split, uses unweighted CE, and `api.finetune` **returns only metrics** (the
  trained LoRA and head are thrown away).
- `ShardDataset(cache_bytes=…)`: the default is ¼ of RAM (about 3.9 GB here). The cache always keeps ≥ 1 shard.
- Tokenizer config: `max_event_tokens 24`, `max_events_per_user 6500`, `n_buckets 64`, vocab 3,556,
  hash `9d46e48f…`.
- `api.tokenize(n_workers>1)` falls back to single-process inside a notebook kernel (it can't fork).

## E9. Measurements during the runs
- Decoded (in-memory) shard sizes for `tok_pit`: band5_shard0 1.84 GB, band5_shard1 1.40 GB, band4
  0.28 GB; total 3.54 GB.
- On-disk uncompressed sizes are much smaller (0.57 / 0.43 GB). Don't size the cache from parquet metadata.
- Embedding time per cut (A10G): 178–225 s for 8.3k–9.0k users.
- Tokenize: about 950 s single-process in the kernel; 379 s (about 6.3 min) with 3 workers in a subprocess (final 05 run).
- Stalled LoRA (2 GB cache): 111 GB `rchar`, about 107 MB/s re-reading, GPU 0%.
