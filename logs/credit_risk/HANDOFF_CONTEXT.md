# HANDOFF CONTEXT: credit-risk downstream task on fm_10k

> **For a new Claude session:** read this file first, then `logs/credit_risk/RUN_RECORD.md`. Details:
> `logs/credit_risk/intermediate/exploration_log.md` (every query and its output),
> `logs/credit_risk/review_findings_raw.json` (the independent review),
> `logs/credit_risk/05_outputs.txt` / `06_outputs.txt` (the notebooks as plain text).
> Everything below is in the order it happened. "Status at handoff" is at the end.

## 0. Project, environment, conventions
- Repo: `/home/somdip.sen/FM-Training-Team3-Somdip` (GitHub `ujjwalps/FM-Training-Team3-Somdip`, branch
  `main`). Pipeline: bank tables → `Data_intake` → `events.parquet` + `profiles.parquet` → pragmatiq
  (tokenize → pretrain → embed).
- Backbone: `runs/fm_10k` (PragmaModel "small", dim 192, 1,013 steps, about 1 epoch, 273.9M tokens). Tokenizer
  hash `9d46e48fc085…`.
- Python: **always** `.FM_pretraining/bin/python` (a venv at the repo root). GPU A10G 23 GB, 4 CPU,
  **15 GB RAM** (the binding constraint).
- The user asked for every step to be **written down with its reasoning** (the notebooks hold the
  explanations), and for short "toot-style" chat replies.
- `*.parquet` is tracked through git-lfs. The user commits data themselves (e.g. commit `04b5cef`).

## 1. Codebase survey (first request: "what can you see")
Findings reported:
1. The README status table is stale: tokenize/pretrain/embed are done.
2. Data is tracked via git-lfs, although the README says it's git-ignored. The README path `data/10k_data` is
   really `data/batch3_10k/10k_data`.
3. Duplicate notebooks at the repo root and in `notebook/`, plus the results tarball duplicates `runs/`.
4. The `.FM_pretraining/` venv is not in `.gitignore`.
None of these were changed (they were only offered).

## 2. Task (second request)
"Label the data, do the train/test split on cut date, and do whatever is needed so I can train a head on the
existing architecture. Write down the steps and the why." The reference is `notebook/04_downstream_tasks.ipynb`
(Aditya's walkthrough: a default_12m label, 90+ DPD, LR/GBDT/MLP on embeddings, VM paths that don't
exist here).

## 3. Exploration findings (full outputs: `intermediate/exploration_log.md`)
- Raw tables are **LFS pointers** and can't be used. `events.parquet` and `profiles.parquet` are real.
- Delinquency lives in `events.parquet`: `source=transaction` rows with `days_delinquent`/`product_status`
  (product_snapshot, `changes_only`), and `source=communication` rows with `dpd_at_action` (collections).
  There is no `product_id`.
- Data spans 2025-10-01 → about 2028-09-30 (36 months). About 40 defaulters per cut (about 0.5%).
- Profiles are a latest-value entity master (`as_of` 2028-10-13 for everyone). The end-state attributes
  separate defaulters, so they leak.
- pragmatiq facts that shaped the design: `embed_users(cutoffs=)` has one cutoff per user; `truncate_record`
  keeps static attributes; the event cap is applied after truncation; `finetune` takes one row per user and
  throws the model away.

## 4. Design decisions, with the alternatives considered
| Decision taken | Alternatives considered → why not |
|---|---|
| Labels from `events.parquet` | `git lfs pull` the raw tables → not needed, and a 570 MB download; events are what the model saw |
| Default = any product dpd≥90 **or** CHARGED_OFF, from product snapshots **plus collections `dpd_at_action`** | dpd only → misses write-offs; snapshots only → misses 2 customers (found by the review) |
| **Out-of-time split:** train cuts 2026-04-01 / 07-01 / 10-01, test 2027-10-01 | Random split → optimistic, not how the model is used. A single train cut → about 33 train positives, too few. Including 2027-01 / 2027-04 cuts → their label windows overlap the test window (the same default event would be in train and test). A cut before 2026-04 → under 6 months of history |
| Eligibility: event before the cut, **no default before the cut** (any, ever), event inside the window | Excluding only "in default at the cut" → impossible without `product_id`, so the stricter rule was used. Labelling unobserved customers 0 → false negatives |
| Val = 20% of train customers, **grouped by customer**, stratified on ever-positive, seed 0 | A row-level split → the same default appears in train and val (up to 3 rows per customer) |
| Test rows tagged `customer_group` (train/val/new) | Lets results be reported on customers the head never trained on |
| Remove 7 end-state attributes + lifelong `kyc_last_review_date`; keep slow demographics | Rebuild profiles as-of the cut → impossible (no history in the master); `intake --now <cut>` doesn't help either. Dropping all attributes → loses legitimate demographics |
| Keep full history for the test cut (24 months) and 6–12 months for train | Truncating the test to 12 months for parity → would lose the full first snapshot (`changes_only` means the state is only fully listed in 2025-10) |
| Tokenize with the **fm_10k tokenizer** | Refit → the ids wouldn't match the model; pragmatiq blocks it (hash check) |
| Embed per cut with `embed_users(cutoffs=)` | `api.embed` → no cutoff (would leak); own truncation code → reuse pragmatiq's instead |
| Keep the existing fm_10k backbone; **document** that pretraining saw the label windows | Re-pretrain on events before 2027-10-01 (about 15 min) → deferred, because the user asked to build on the existing model. Recommended before quoting numbers |
| Head notebook: frozen-embedding heads (LR / GBDT / MLP) + no-FM baseline + embedding+hand GBDT + **custom LoRA loop** | `api.finetune` → one row per user, its own random val, unweighted CE, model thrown away. All four reasons are in the 06 markdown |
| LoRA: per epoch all positives + 25% fresh negatives; class-weighted CE; early stop on our val ROC-AUC; patience 2; max 6 epochs; rank 8; lr 1e-3; token budget 24,576 | Full negatives each epoch → 4× slower for little gain |
| Model choice: max **val** ROC-AUC, test scored once; Platt calibration on val | Isotonic → overfits about 26 val positives |

## 5. Files created
- `notebook/05_credit_risk_labels_split.ipynb`: steps 1–11 (labels, split, leak removal, tokenize, embed, checks
  A–F, smoke LR, manifest).
- `notebook/06_credit_risk_head_training.ipynb`: protocol, baseline, A heads, B LoRA, choice, calibration, save.
- `scripts/make_nb05_credit_risk_labels_split.py`, `scripts/make_nb06_credit_risk_head_training.py`: the
  **source of truth** for the notebooks. Running one rewrites its notebook, so hand edits are lost.
- `scripts/run_notebook.py`: runs a notebook headless (nbclient), saves the outputs, and always shuts the
  kernel down.
- `scripts/export_notebook_outputs.py`: notebook → plain-text log.
- Outputs: `data/credit_risk/{labels,labels/pragmatiq,embeddings,intake_pit,tok_pit,split_manifest.json}`,
  `runs/credit_risk_heads/` (written at the end of 06).
- Logs: `logs/credit_risk/` (this file, RUN_RECORD.md, run logs, review, intermediate/).
- Installed into `.FM_pretraining`: `nbclient`, `nbformat`, `py-spy`.

## 6. Independent review (workflow: 3 lens reviewers + an adversarial verifier per finding)
Lenses: temporal leakage, label semantics, API correctness. All 6 findings were confirmed real.
1. **HIGH:** profiles were rewritten with polars as `list<struct>` instead of `map`, so pragmatiq's
   `dict(row["attributes"])` would turn every profile into `{"key":"value"}`. **Fixed** (pyarrow write with
   the original schema, plus an assert).
2. **HIGH:** `kyc_last_review_date` (latest value as of 2028): whether it's present at a cut, and how old it
   is, encodes post-cut KYC activity and rebuilds `kyc_status=EXPIRED`. **Fixed** (dropped from lifelong).
3. **MEDIUM:** check E passed without testing anything. **Fixed** (it asserts the vocabulary lookup isn't
   empty and that the kept demographics are present).
4. **MEDIUM:** the backbone was pretrained on all customers' full history, including the train/val/test
   label windows. **Documented** (05 known limit 1, with a recipe).
5. **LOW:** the tokenizer's bins and vocabulary were fitted on the full period. **Documented.**
6. **LOW:** some 90+ crossings exist only in collections `dpd_at_action`. **Fixed** (added to the label).

## 7. Run attempts, failures and fixes (in order)
| # | Run | Outcome | Root cause | Fix |
|---|---|---|---|---|
| 1 | 05 v1 | Stopped by me | The review found bugs 1–3 and 6 | Generator patched |
| 2 | 05 v2 | Kernel died during embed (cut 1, 63%) | Tokenize ran single-process in the kernel and held memory; about 5k tqdm lines piled up; and (found later) the orphan kernel from run 1 | Tokenize in a subprocess (3 workers), `TQDM_DISABLE=1`, `del events; gc` |
| 3 | 05 v3 | Kernel died during embed (cut 2) + `lmdb MDB_MAP_RESIZED` | **An orphan kernel (pid 7218) from a stopped earlier run** was still tokenizing into `tok_pit` in parallel, using 3.6 GB. `TaskStop` on the runner doesn't kill its kernel | Killed it, deleted `tok_pit`, and `run_notebook.py` now always calls `km.shutdown_kernel` |
| 4 | 05 v4 + 06 v1 | **05 succeeded** (17:25). 06 LoRA stalled (GPU 0%, 111 GB re-read) | 06 `ShardDataset(cache_bytes=2 GiB)`, but the band5 shards decode to 1.84 + 1.40 GB. Shuffled LoRA batches evict and re-read shards every batch | 06 cache set to 4.5 GB (all shards = 3.54 GB) |
| 5 | 06 v2 | **Running at handoff** (started 17:46) | — | — |

**Lessons for the next session:**
- Never stop a notebook run with `TaskStop` alone. Also kill its `ipykernel_launcher` (check its cwd).
- Size the shard cache from the decoded `table.nbytes`, not from parquet metadata.
- RAM, not GPU, is the constraint here.

## 8. Results so far (05, final run)
- Funnel per cut (customers → history → no prior default → observed → defaulters):
  2026-04-01: 9,585 → 8,441 → 8,365 → 8,313 → 37 (0.45%); 2026-07-01 → 8,457 → 42 (0.50%);
  2026-10-01 → 8,597 → 42 (0.49%); test 2027-10-01 → 9,015 → 42.
- Split: train 20,309 rows / 95 defaulters / 6,928 customers; val 5,058 / 26 / 1,732; test 9,015 / 42 / 9,015
  (test customer_group: train 6,737 / 32 def, val 1,686 / 5, new 592 / 5).
- Checks A–F passed. C: truncation removed 619,591 future events and 4 future lifelong dates on 300 rows. D:
  cosine between the 2026-04 and 2026-10 embeddings of the same customer has mean 0.989 and min 0.773.
- Smoke LR (C=0.1, balanced) on frozen embeddings: val ROC-AUC **0.808** (0.723–0.881); test **0.785**
  (0.706–0.855), recall@5% 0.31; test on customers not in head-train 0.727 (0.52–0.91, only 10 defaulters).
  These are **optimistic**, because of review finding 4.

## 9. Status at handoff, and open items
- **06 run:** in progress (log: `logs/credit_risk/run_06_attempt4.log` and the scratchpad `run06.log`).
  When it's done: export `06_outputs.txt`, copy the run log, and fill the "Notebook 06 results" section of
  RUN_RECORD.md.
- **Commit plan (not done; waiting on the user):** new branch `credit-risk-head`, commit only `notebook/05`, `notebook/06`,
  `scripts/`, `logs/credit_risk/`. Leave out `data/`, `runs/`, `.FM_pretraining/`, and the user's
  `docs/2026-12-09-*.txt`. No push. The user's commit `04b5cef` on main holds **stale** 05 labels
  and an old notebook. **User decision (18:05): include the two corrected label parquets**
  (`data/credit_risk/labels/default_12m_{train,test}.parquet`, via git-lfs) in the same commit. The commit is
  made after 06 finishes, so the committed 06 notebook has its outputs.
- **Blocked messages:** several user messages were blocked by a safety check and never seen. If they
  set limits, re-ask the user.
- **Known limits to fix before quoting numbers:** (1) re-pretrain the backbone on events before 2027-10-01
  with a holdout of val/new customers and a freshly fitted tokenizer, then re-run 05 and 06 with `FM_RUN`
  pointing to it; (2) few positives, so always report the bootstrap ranges; (3) the kept demographics are
  end-state values.
- **Next ideas:** monthly train cuts (9 cuts, more positives); LoRA tuning (rank 4/16, lr 3e-4, hidden
  head); a second out-of-time check at a 2027-04 cut.
- **Untouched from the survey:** stale README, duplicate root notebooks, venv not ignored.
