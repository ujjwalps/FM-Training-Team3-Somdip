# Credit-risk downstream task on fm_10k: run record

Date: 2026-12-09. Machine: AWS, 4 CPU, 15 GB RAM, NVIDIA A10G 23 GB. Env: `.FM_pretraining` (pragmatiq, torch 2.15 cu132).

## Task
Predict whether a customer defaults in the 12 months after a cut date (`eval_ts`). **Default** means any
product reaches 90+ days past due, or is charged off. The backbone is `runs/fm_10k` (192-d, pretrained on
`data/intake_out_10k`).

## Files

| What | Where |
|---|---|
| Labels + split + embeddings (notebook) | `notebook/05_credit_risk_labels_split.ipynb` |
| Head training (notebook) | `notebook/06_credit_risk_head_training.ipynb` |
| Notebook generators / runner / exporter | `scripts/make_nb05_*.py`, `scripts/make_nb06_*.py`, `scripts/run_notebook.py`, `scripts/export_notebook_outputs.py` |
| Notebook outputs as plain text | `logs/credit_risk/05_outputs.txt`, `logs/credit_risk/06_outputs.txt` (the calibration table is a pandas Styler there, so it is shown in this file instead) |
| Runner logs | `logs/credit_risk/run_*.log` |
| Independent review findings (raw) | `logs/credit_risk/review_findings_raw.json` |
| Data products | `data/credit_risk/` (`labels/`, `embeddings/`, `tok_pit/`, `intake_pit/`, `split_manifest.json`) |
| Models + scores | `runs/credit_risk_heads/` (`results.json`, `test_scores.parquet`, `sklearn_heads.joblib`, `mlp_heads.pt`, `lora_head.pt`) |

## Design decisions

| Decision | Why |
|---|---|
| Labels come from `events.parquet` (the product snapshot rows, plus collections `dpd_at_action`) | The raw tables in `data/batch3_10k` are git-lfs pointers only. `events.parquet` is what the model was trained on |
| Out-of-time split: train cuts 2026-04-01 / 07-01 / 10-01, test cut 2027-10-01 | This matches how the model will be used. The last train label window ends exactly at the test cut, and the test window fits the data, which ends 2028-09-30 |
| 3 train cuts | About 40 defaulters per cut is too few to train on |
| Eligible at a cut: history before it, no earlier default, and activity in the window | Can be scored, not already defaulted, and the outcome can be observed |
| Val = 20% of train customers, split by customer and stratified | A customer appears at up to 3 cuts, so a row-level split would leak |
| 7 profile attributes and `kyc_last_review_date` removed | They hold the 2028 end state, which is the future at every cut |
| Embeddings computed with history cut at `eval_ts` (pragmatiq `TruncatingCollator`) | Nothing from the label window reaches the model input |

## Independent review (3 parallel reviewers + an adversarial verifier for each finding)

| Finding | Verdict | Action |
|---|---|---|
| Step 6 wrote profiles as `list<struct>`, so pragmatiq would read every profile as `{"key":"value"}` and all demographics would be lost | real, high | Fixed: written with pyarrow as `map<string,string>`, with a schema assert |
| `kyc_last_review_date` is a "latest value" date. Whether it's present, and how old it is, leaks post-cut KYC activity | real, high | Fixed: dropped from `lifelong` |
| Check E passed without testing anything (the vocabulary lookup could come back empty) | real, medium | Fixed: it now fails if the lookup is empty and also checks that the kept demographics are present |
| The backbone was pretrained on all customers' full history, including the train/val/test label windows | real, medium | Documented (05 known limit 1). The fix is to re-pretrain on events before 2027-10-01 |
| The tokenizer's numeric bins and vocabulary were fitted on the full period | real, low | Documented. Fit a new tokenizer when re-pretraining |
| A few 90+ crossings only appear in collections `dpd_at_action` | real, low | Fixed: collections rows are part of the label |

## Run issues and fixes

| # | What happened | Cause | Fix |
|---|---|---|---|
| 1 | First run stopped by hand | The review found the bugs above | Generator fixed and re-run |
| 2 | Kernel died while embedding | Tokenizing in-kernel (single process) held memory, and about 5,000 tqdm lines piled up in the notebook | Tokenize runs in a subprocess; `TQDM_DISABLE=1` |
| 3 | Kernel died again; `MDB_MAP_RESIZED` error | A kernel orphaned by run 1 was still writing `tok_pit` in parallel and using 3.6 GB | Killed it, deleted `tok_pit`, and `run_notebook.py` now always shuts its kernel down |
| 4 | 06 LoRA stalled: GPU 0%, 111 GB read from disk | The shard cache was capped at 2 GB, but the band5 shards decode to 1.84 + 1.4 GB. Shuffled LoRA batches evicted and re-read a shard on almost every batch | 06 cache set to 4.5 GB (all shards decode to 3.54 GB) |

## Notebook 05 results (final run)

| Split | Cuts | Rows | Defaulters | Customers |
|---|---|---|---|---|
| train | 3 × 2026 | 20,309 | 95 | 6,928 |
| val | 3 × 2026 | 5,058 | 26 | 1,732 |
| test | 2027-10-01 | 9,015 | 42 | 9,015 |

Leakage checks A–F all passed. For example, on 300 sampled rows, truncation removed 619,591 post-cut events
and 4 post-cut lifelong dates. The same customer's embedding differs between cuts (cosine mean 0.989).

Smoke LR on frozen embeddings (not the head): val ROC-AUC 0.808 (0.72–0.88); test ROC-AUC 0.785
(0.71–0.86); test recall@5% 0.31.

## Notebook 06 results (run finished 2026-12-09 18:32)

**Chosen on val:** `A: MLP head (5-seed avg)` (val ROC-AUC 0.847).

| model | val ROC-AUC | **test ROC-AUC (95%)** | test PR-AUC | test caught in top 5% |
|---|---|---|---|---|
| baseline: GBDT on hand delinquency features | 0.796 | **0.795** (0.715–0.862) | **0.206** | **20/42** |
| A: LR head (C=0.001) | 0.841 | 0.794 (0.720–0.858) | 0.025 | 12/42 |
| A: GBDT head | 0.809 | 0.740 (0.650–0.821) | 0.015 | 9/42 |
| **A: MLP head (5-seed avg), chosen** | 0.847 | 0.783 (0.703–0.852) | 0.021 | 13/42 |
| A: GBDT on embedding + hand features | 0.827 | 0.769 (0.684–0.843) | 0.090 | 15/42 |
| B: LoRA + linear head | 0.552 | 0.416 (0.334–0.494) | 0.004 | 2/42 |

Test = cut 2027-10-01, 9,015 customers, 42 defaulters. On customers not in head-train (2,278 rows, 10
defaulters), all models fall between 0.69 and 0.74 ROC-AUC (LoRA 0.55), with ranges of about ±0.2.

**Calibration (chosen MLP, Platt fitted on val), test, by score quintile:**

| band | rows | mean predicted PD | observed default rate | defaulters |
|---|---|---|---|---|
| 1 low | 1,803 | 0.0001 | 0.0000 | 0 |
| 2 | 1,803 | 0.0004 | 0.0033 | 6 |
| 3 | 1,803 | 0.0008 | 0.0017 | 3 |
| 4 | 1,803 | 0.0021 | 0.0022 | 4 |
| 5 high | 1,803 | 0.0119 | 0.0161 | 29 |

The mean predicted PD is 0.0031 against an observed rate of 0.0047. Ranking is good (29 of 42 defaulters are in the top
band), but the predicted PDs are about 35% too low overall. Re-fit Platt on the latest labelled cut.

**How to read this:**
1. **The FM embedding does not beat simple delinquency features yet.** Test ROC-AUC is equal (0.794 LR vs
   0.795 baseline), but the baseline is far better at the top of the list (PR-AUC 0.21 vs 0.02; 20 vs 12–13
   of 42 caught in the top 5%). The embedding ranks the broad population reasonably well but misses the
   "already sliding" customers that `max_dpd_3m` / `last_dpd` flag directly. Adding the hand features to the
   embedding (GBDT both) helps the top of the list (15/42), but does not beat the baseline alone.
2. **Val overstates the FM heads** (val 0.84 vs test 0.78–0.79). Val drove tuning, choice and calibration, and
   the backbone saw all periods. The baseline is stable (0.796 vs 0.795).
3. **LoRA failed to learn.** Val ROC-AUC per epoch was 0.474 / 0.486 / 0.552 / 0.466 / 0.506 (5 epochs, about 430 s each,
   early stop), and test 0.416 is below chance. A linear probe on the **frozen** embedding reaches 0.84 val, so
   even the head alone should have learned something. This points to an optimisation problem or a bug in the
   custom loop, not to a lack of signal. See "LoRA diagnosis" in HANDOFF_CONTEXT.md.

Full outputs: `logs/credit_risk/06_outputs.txt`, `runs/credit_risk_heads/results.json`, `test_scores.parquet`.

## Reproduce
Before re-running: if profiles, leaky lists or the tokenizer changed (or a tokenize run crashed), delete
`data/credit_risk/tok_pit/{shards,user_index.lmdb,shard_manifest.json}` (05 skips tokenizing when the manifest exists).
Make sure no other notebook kernel is running, and run 05 and 06 one after the other (15 GB RAM). 05 takes about 20+ min.
See HANDOFF_CONTEXT.md section 10 for file contents, settings and how to reload the models.
```bash
source .FM_pretraining/bin/activate
python scripts/make_nb05_credit_risk_labels_split.py notebook/05_credit_risk_labels_split.ipynb
python scripts/make_nb06_credit_risk_head_training.py notebook/06_credit_risk_head_training.ipynb
cd notebook
python ../scripts/run_notebook.py 05_credit_risk_labels_split.ipynb 2>&1 | tee ../logs/credit_risk/run_05.log
python ../scripts/run_notebook.py 06_credit_risk_head_training.ipynb 2>&1 | tee ../logs/credit_risk/run_06.log
cd .. && for n in 05_credit_risk_labels_split 06_credit_risk_head_training; do
  python scripts/export_notebook_outputs.py notebook/$n.ipynb logs/credit_risk/${n:0:2}_outputs.txt; done
```
