# HANDOFF CONTEXT: credit-risk downstream task on fm_10k

> **For a new Claude session:** read this file first, then `logs/credit_risk/RUN_RECORD.md`. Details:
> `logs/credit_risk/intermediate/exploration_log.md` (every query and its output),
> `logs/credit_risk/review_findings_raw.json` (the independent review),
> `logs/credit_risk/05_outputs.txt` (05 as plain text; `06_outputs.txt` is written once the 06 run finishes),
> `logs/credit_risk/intermediate/review_workflow/` (review script, journal and result). **Section 10 holds
> operational notes and corrections from an independent check of this document. Read it before acting.**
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
- Product-state (delinquency) rows span 2025-10-01 → 2028-09-30 (36 months). All events span 2025-06-19 → 2028-10-12. About 40 defaulters per cut (about 0.5%).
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
| 4 | 05 v4 + 06 v1 (log `run_05_then_06_attempt3.log`) | **05 succeeded** (17:25). 06 LoRA stalled (GPU 0%, 111 GB re-read). I stopped it (TaskStop + kill of the kernel), so the log ends in `DeadKernelError`. **Not an OOM** | 06 `ShardDataset(cache_bytes=2 GiB)`, but the band5 shards decode to 1.84 + 1.40 GB. Shuffled LoRA batches evict and re-read shards every batch | 06 cache set to 4.5 GB (all shards = 3.54 GB) |
| 5 | 06 v2 (log `run_06_attempt4.log`) | **Succeeded** (17:46 → 18:32). LoRA cell about 36 min (5 epochs × about 430 s + scoring) | — | — |

Runs #1–#3 have no saved runner logs.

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
- **06 run:** DONE at 18:32 (see section 11). `06_outputs.txt` exported; RUN_RECORD filled in.
- **Commit plan:** superseded. The user asked for everything on `main` except the tok_pit shards. Final state is in section 11 ("Git (final)") and section 10 ("Git state").
- **Blocked messages:** several user messages were blocked by a safety check and never seen. If they
  set limits, re-ask the user.
- **Known limits to fix before quoting numbers:** (1) re-pretrain the backbone on events before 2027-10-01
  with a holdout of val/new customers and a freshly fitted tokenizer, then re-run 05 and 06 with `FM_RUN`
  pointing to it; (2) few positives, so always report the bootstrap ranges; (3) the kept demographics are
  end-state values.
- **Next ideas:** monthly train cuts **2026-04-01 … 2026-10-01 = 7 cuts** (earlier cuts break the 6-month-history
  rule, and every train window must end ≤ 2027-10-01). LoRA tuning (rank 4/16, lr 3e-4, hidden head). A
  2027-04-01 stability check is **not** out-of-time against the current train cuts (its window overlaps the
  2026-07/10 train windows and the test window). Either train only on cuts whose window ends ≤ 2027-04-01 for
  that check, or label it clearly as not out-of-time. (The 06 notebook's final markdown still says "9 cuts"
  and suggests 2027-04 without this caveat. Fix the generator text.)
- **Untouched from the survey:** stale README, duplicate root notebooks, venv not ignored.

## 10. Operational notes and corrections (from an independent check of this document)

**Live 06 run (started 17:46):** runner pid 9806, kernel pid 9812 (the child of 9806; cmdline has
`-f /tmp/tmp*.json`). **Do NOT touch pid 2506: it is the user's VS Code Jupyter kernel.**
- The live log is `/tmp/claude-1011/s/405217226457/scratchpad/run06.log`. The copies in `logs/` are stale.
  The log shows no progress: cell output goes into the notebook only when the runner exits.
- Watch it with `ps -p 9806,9812`, `nvidia-smi`, and files appearing in `runs/credit_risk_heads/`
  (`lora_head.pt` after LoRA; then `sklearn_heads.joblib`, `mlp_heads.pt`, `test_scores.parquet`, `results.json`).
- Success = the log ends `DONE 06_credit_risk_head_training.ipynb` and `results.json` exists.
- nbclient times out any **single cell after 7,200 s**. The LoRA cell started about 17:56.
- The runner rewrites `notebook/06` when it exits, so don't edit or regenerate it while it runs. To stop it,
  kill **both** 9806 and 9812.

**Time convention:** all timestamps are naive and treated as UTC. pragmatiq cutoffs are int µs:
`int(pd.Timestamp(eval_ts).value // 1_000)`. Truncation keeps `ts < cutoff`. Label window =
`[eval_ts, eval_ts + relativedelta(months=12))`. Cutoffs are `{user_id: µs}`, so one `embed_users` /
`TruncatingCollator` call per cut.

**File contents (the traps):**
- `labels/default_12m_train.parquet` holds **train AND val** rows (filter on `split`).
- `default_12m_test.parquet` = test rows + `customer_group`.
- `labels/pragmatiq/default_12m_<cut>.parquet` = `{user_id, eval_ts, label}` for **all** eligible customers at
  that cut, **including val** (and test for 2027-10-01). Remove val users before any `api.finetune` use.
- `embeddings/{train,val,test}.parquet` = `user_id, eval_ts, label, split, embedding[192] float32,
  customer_group`. Join on `(user_id, eval_ts)`, never on row order.
- `split_manifest.json` leaves out the lifelong key that was dropped: **`kyc_last_review_date` WAS dropped** (asserted in
  05 step 6). The kept lifelong keys are relationship_open_date, acc_cre_ts and relationship_close_date. The generator now writes
  `leaky_lifelong_removed` (added 18:10). The executed 05 notebook and the current manifest predate this. 06 generator
  markdown counts and next-ideas text were also corrected (18:10); the 06 notebook is patched after its run.

**Exact 06 settings:**
- LR: `C ∈ {0.001,0.003,0.01,0.03,0.1,1}`, balanced, StandardScaler.
- GBDT grid: lr {0.03,0.1} × leaves {7,15} × min_samples_leaf {50,100}, 300 iters, l2 1.0, no early stopping.
- MLP: 192-128-64-1, ReLU, dropout 0.3, AdamW lr 1e-3, wd 1e-3, batch 256, pos_weight = neg/pos, early stop on
  val ROC-AUC with patience 15, 5 seeds averaged.
- LoRA: rank 8, alpha 8, linear `ClassificationHead(192, 2)`, AdamW lr 1e-3, wd 0.01, grad clip 1.0, bf16
  autocast, token budget 24,576, NEG_FRAC 0.25, CE weight for positives = (1−p)·0.25/p, max 6 epochs,
  patience 2.
- `RUN_LORA=False` in the generator skips approach B.
- Shard cache: 06 = 4.5 GB. 05 keeps 2 GiB on purpose: `embed_users` reads in index order and doesn't thrash.
  Don't raise 05 without checking RAM.

**Reloading the saved models** (`runs/credit_risk_heads/`):
- LoRA: `PragmaModel.from_pretrained("runs/fm_10k")`, freeze, `inject_lora(model, rank=8, alpha=8.0)`,
  `model.load_state_dict(ck["lora"], strict=False)`, `ClassificationHead(192, 2).load_state_dict(ck["head"])`.
  Score with `softmax(head(model.embed_users(batch)))[:,1]` through a `TruncatingCollator` at `eval_ts`.
- MLP: rebuild the Sequential, load each state_dict from `mlp_heads.pt`, input =
  `joblib["mlp_scaler"].transform(emb)`, and average the sigmoids.
- PD = `joblib["platt"].predict_proba(logit(score))[:,1]` for the chosen model.
- GBDT-both input = `hstack(embedding, hand features in hand_cols order)`.

**Reading the numbers:**
- 05 smoke CIs are **row** bootstrap; 06 CIs are **customer** bootstrap (wider and correct). Don't compare
  them across notebooks.
- Val drives tuning, model choice **and** Platt, so quote only test.
- In the "not in head-train" test slice, 1,686 of 2,278 rows are val customers (used for selection and
  calibration). Only `customer_group=="new"` (592 rows, 5 defaulters) is fully unseen by the head, and the backbone saw
  everyone.
- The 06 markdown says "about 150 default rows" and "about 50 val defaulters". The real counts are **95 train / 26 val**.

**Re-running safely:**
- If profiles, the leaky lists or the tokenizer changed, or a tokenize run crashed, first
  `rm -rf data/credit_risk/tok_pit/{shards,user_index.lmdb,shard_manifest.json}`, because 05 step 7 skips
  tokenizing when the manifest exists (`tok_pit/tokenizer/` is git-tracked and is recreated).
- Check that no other kernel is running (`ps -ef | grep -E "ipykernel|run_notebook|tokenize"`), excluding pid 2506.
- Run 05 and 06 one after the other, never at the same time.
- Real times: tokenize about 380 s; embedding about 180–225 s per cut. 05 takes about 20+ min (its header says 10).

**Re-pretrain how-to (clean out-of-time):**
1. Build a pre-cut intake dir: events `ts < 2027-10-01`, lifelong `ts <` the cut, leaky attributes removed, and
   a holdout of the val customers plus a share of the new customers.
2. `pragmatiq tokenize <dir> --out data/tok_pre2710 --n-workers 3` (no `--tokenizer-dir`, so it FITS a new
   tokenizer).
3. `pragmatiq pretrain data/tok_pre2710 --name fm_pre2710 --model-size small` (same settings as
   `runs/fm_10k/run.yaml`; see README).
4. Edit `FM_RUN` in **both** `scripts/make_nb05_*.py` and `make_nb06_*.py`, regenerate the notebooks, delete the
   tok_pit shards/lmdb/manifest, and re-run 05 then 06. Keep `INTAKE` at the full events, because the labels
   need the post-cut windows.

**Git state:**
- Commit `04b5cef` (the user's) already tracks `data/credit_risk/intake_pit/`. Its `events.parquet` is a symlink
  to an **absolute** `/home/somdip.sen/...` path and won't resolve on other machines. It also tracks
  `tok_pit/tokenizer/`.
- `data/` is NOT git-ignored, so stage explicit paths and never `git add -A` (the shards are about 450 MB).
- Commit `6b0bbce` (mine, 18:06) holds notebook 05/06, scripts/, logs/credit_risk/ (including the small
  customer-level parquet extracts in `intermediate/scratchpad/`, all through LFS) and the 2 corrected label
  files. **The push failed: the machine has no GitHub credentials.** The user must `git push origin main` with
  a PAT.

**Review cross-reference:** `make_nb.py:<line>` in `review_findings_raw.json` = the 05 generator
**before** the fixes, so its line numbers are stale. Not applied from the review: renaming the
"customers not in head-train" slice label beyond the wording now used. Only the known-limit text was extended.

## 11. Notebook 06 outcome (18:32) and the next decisions
Full table: RUN_RECORD.md "Notebook 06 results". Chosen on val: MLP head. **Test ROC-AUC:** MLP 0.783, LR 0.794,
**hand-feature baseline 0.795**, which is much better at the top of the list (PR-AUC 0.206 vs 0.021; 20 vs 13 of 42 in the top 5%).
**The FM embedding does not yet beat simple delinquency features.** Calibration: good ranking, PDs about 35% low.

**LoRA diagnosis (approach B failed: val about 0.5 at every epoch, test 0.416).** Since a linear probe on the frozen z
reaches 0.84, the loop should at least learn the head. Suspects, most likely first:
1. **Tiny, noisy batches:** token budget 24,576 with histories of about 8k tokens gives about 3 users per step. With 0.5%
   positives, most steps have no positive. Combined with a positive weight of 53, the gradients are very noisy
   (about 1,700 optimiser steps per epoch). Fix: gradient accumulation to about 64–128 users per step, or a
   balanced batch sampler.
2. **Head on raw z** (not standardised; approach A's LR/MLP standardise), with lr 1e-3 on both LoRA and the head.
   Fix: LayerNorm or a fixed scaler before the head; lr 1e-4 for LoRA and 1e-3 for the head.
3. **LoRA drifting the representation** from the first epoch (lr 1e-3, weighted loss). Check: run the same loop
   with **LoRA disabled** (head only). It must reproduce about 0.8 val. If it doesn't, the loop has a bug (look at
   the user_id↔row alignment in `lora_scores` and at train-mode effects in `PragmaModel.forward`).
4. Reference point: `pragmatiq api.finetune` on the 2026-10-01 per-cut label file **with val users removed**.
   If it learns and our loop doesn't, the loop is at fault.
Each LoRA epoch costs about 7 min on the A10G. Debug the head-only loop on one cut first.

**Next decisions for the user:** (a) debug or skip LoRA; (b) re-pretrain a clean backbone (before 2027-10-01) and
re-run 05/06 to see whether the embedding gap to the baseline holds without leakage; (c) improve the embedding route
(monthly cuts = 7, or embedding + hand features with tuning).

**Git (final):** commits 04b5cef (user's), 6b0bbce, d9d6816, plus the final commit with runs/credit_risk_heads/, the 06 outputs
and the results. All are local; **nothing is pushed** (no credentials on this machine). The user runs `git push origin main` with a PAT.
`runs/` is git-ignored, so `runs/credit_risk_heads/` was added with `git add -f`.

## 12. After the 06 run (18:35 onwards)
- 18:35: results reported to the user (section 11). Push still pending on the user's side (needs a PAT).
- 18:40: **the user asked to debug LoRA (approach B).** Everything is logged in `logs/credit_risk/lora_debug/`:
  `LOG.md` (each experiment: hypothesis → command → result → conclusion, in order), `lora_debug.py` (the
  experiment script, run from the repo root with `.FM_pretraining/bin/python`), `exp_*.log` (raw outputs), and
  `code_review/` (the read-only code-reading workflow).
- Debug ground rules: one GPU job at a time (15 GB RAM, one A10G); experiments on one cut (2026-10-01) and
  subsets first; never touch pid 2506 (the user's VS Code kernel).
- About 18:45–18:50: **pipeline-validation notebook run** (user request) by a background agent on a copy:
  `notebook/foundation_model_data_pipeline_validation_tok_pit.ipynb` (the original is untouched). Result **44 PASS / 0 WARN /
  0 FAIL / 3 SKIPPED**. The skips are all expected: there is no per-event "encoded" output, so the cross-check needs both.
  The notebook sample is capped at 2,371 users (shorter-history bands 0–4). A full pyarrow pass over all 9,585 users found
  token ids in range, no PAD/MASK/UNK, and totals equal to the manifest. Details: `logs/credit_risk/pipeline_validation/README.md`.
