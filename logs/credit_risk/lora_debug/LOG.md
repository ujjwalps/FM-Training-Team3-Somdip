# LoRA debug log (approach B in notebook 06)

**Symptom (06 run, 18:32):** val ROC-AUC per epoch 0.474 / 0.486 / 0.552 / 0.466 / 0.506; test 0.416. A linear
probe on the frozen embedding of the same backbone reaches 0.84 val, so the head alone should learn.

**Loop under test:** the `RUN_LORA` cell of `scripts/make_nb06_credit_risk_head_training.py`.

**Hypotheses (ranked):**
- H1: tiny noisy batches (about 3 users per step at a 24,576 token budget), with positive weight 53.
- H2: head on unscaled z with lr 1e-3.
- H3: LoRA updates wreck the representation.
- H4: a bug in the loop (row alignment, train-mode forward, collator/cutoff mismatch).

## Experiments (in order)

### exp1: head-only optimisation on the FROZEN 05 embeddings
**Question:** does the 06 optimisation recipe (about 3 rows per step, positive weight 53, raw z, lr 1e-3, clip 1.0,
25% negatives) learn at all, without the backbone in the loop?
**Command:** `lora_debug.py exp1` → `exp1.log`. Two harmless dtype fixes were needed in the script (int8 labels,
float64 weight). The notebook loop does not have these, because it builds tensors from Python ints and floats.
**Result:** reference sklearn LR 0.841.

| recipe | val ROC-AUC, epochs 1–5 |
|---|---|
| 06 recipe (bs 3, raw z, lr 1e-3) | 0.791 0.812 **0.840** 0.828 0.838 |
| bs 3, standardised z | 0.782 0.712 0.769 0.808 0.761 |
| bs 64, raw z | **0.843** 0.836 0.832 0.836 0.837 |
| bs 64, standardised z | 0.792 0.822 0.838 0.820 0.833 |
| bs 3, raw z, lr 1e-4 | 0.793 0.837 0.839 0.837 0.837 |

**Conclusion:** **H1 and H2 are rejected.** The recipe learns to the LR level from epoch 1, even with
3-row batches. So the failure comes from **what the loop feeds the head** (the z computed inside the loop),
or from LoRA changing it. Next is exp0: compare the loop-path z with the 05 z, and train-mode z with eval-mode z.

### exp0: loop-path z vs 05 z: BLOCKED by OOM
**Plan:** embed 600 val users (cut 2026-10-01) through the 06 loop path in eval and train mode; compare with 05
embeddings (cosine); report users per batch and |z|.
**What happened:** killed by the kernel OOM killer twice (exit 137), first with a 4.5 GB shard cache, then with 2 GB.
**Cause:** the machine is **shared**. User `gourav.sen` started a notebook kernel (about 4 GB) plus VS Code (about 1.2 GB)
around 18:45, so only about 5 GB is available. One band5 shard alone decodes to 1.84 GB, plus the model and CUDA host memory.
**Script changes:** shard cache set to 2 GB in all experiments; exp2 training batches use `shuffle=False` (shard-ordered,
so no cache thrash with a small cache). Never touch another user's processes.
**Paused:** the user asked for the pipeline-validation notebook to run in a background agent (capped sample,
see `logs/credit_risk/pipeline_validation/`). GPU experiments resume after it finishes. Options if memory stays tight:
restrict the debug experiments to users in the small shards, or re-tokenize into smaller shards
(`api.tokenize(rows_per_shard=512)`).

### exp0: loop-path z vs 05 z: DONE
**Run changes for memory:** no prefetch threads, pin_memory off, users outside the largest shard (band5_shard0).
Peak RSS 5.4 GB. Result (`exp0.log`), 600 val users at cut 2026-10-01:
- eval-mode loop z vs 05 z: **cosine 1.0000 (min 1.0000)** → the loop's embedding path, batching, cutoffs and user↔row
  alignment are **correct**. H4 (alignment) is rejected.
- train-mode z vs eval-mode z: cosine 0.9735 (min 0.945) → dropout noise, nothing broken.
- **users per batch at token budget 24,576: mean 1.2, median 1** (max 14). Almost every optimiser step sees a single user.
- |z| = 15.33 ± 0.01 for every user (normalised). Per-dim std 0.45 against a per-dim |mean| of 0.81, so the signal sits in small
  deviations around a large shared vector.
**Conclusion:** the head learns on these z (exp1) and the loop reproduces them exactly, so the remaining suspect is
**H3: LoRA updates (lr 1e-3, about 5k single-user steps per epoch) wreck the small discriminative deviations**, possibly made
worse by train-mode dropout. Next is exp2: A head-only, B the original recipe, C a low LoRA lr with gradient accumulation.

### Code review (read-only workflow, 12 agents): `code_review/`
Confirmed from the saved artefacts:
- LoRA test scores take only **4 distinct values** (0.00078–0.00082), because the head ran under bf16 autocast and so
  the logits were quantised.
- The head weights show (W1−W0)·z ≈ −7 for everyone, so the **LoRA-adapted backbone collapsed z**. The LoRA B norms grew
  to 0.9–2.1 at lr 1e-3.
- **96% of steps hold 1 user**: the sampler budgets on full-history token counts, not counts after the cut.
- With 1-user batches, `weight=` in mean-reduced CE cancels, so the 53× positive weight did nothing. Verdict: real, but
  not the cause of the collapse.
- Batches are ordered by cut and band, not shuffled across them. One global clip covers LoRA and head. Dropout is on in train mode.
**Fix set used from here (exp2):** accumulate 64 users per step, sum-reduced CE ÷ constant, separate lrs (head 1e-3,
LoRA 1e-4), **fp32 head outside autocast**, score with the logit margin, report unique-score count and max |LoRA B|.

### exp2A: head only through the real loop (LoRA off, backbone eval), cut 2026-10-01
**Memory filter:** users outside band5_shard0. Train 3,699 rows / 14 pos (935 rows per epoch with 25% negatives);
val 2,754 rows / **7 pos**, which is noisy. Peak RSS 4.5 GB. Log `exp2A_headonly.log`.
**Result:** val AUC epoch 0 = 0.239 (random head), epoch 1 = 0.498, epoch 2 = **0.691**. Every score is unique, and the std
grows. Only 15 optimiser steps per epoch.
**Conclusion:** the loop path learns once the fixes are in (it is still climbing; with 15 steps per epoch it is under-trained).
The data path is sound. Next is exp2C: the same loop with LoRA (lr 1e-4) to see whether z survives.

> Note: section headings no longer carry clock times. The ones first written were estimates and did not match the
> machine clock. The session clock read 19:04 when exp2C finished.

### exp2C: same loop WITH LoRA, lr 1e-4, accumulation 64, fp32 head, backbone in eval mode, cut 2026-10-01
Command: `lora_debug.py exp2 --epochs 4 --accum-users 64 --lora-lr 1e-4 --eval-backbone` → `exp2C_lora1e-4.log`.
| epoch | val AUC | unique scores | max \|LoRA B\| |
|---|---|---|---|
| 0 (random head) | 0.239 | 2,754 | 0 |
| 1 | 0.516 | 2,754 | 0.043 |
| 2 | 0.697 | 2,753 | 0.075 |
| 3 | 0.731 | 2,754 | 0.111 |
| 4 | **0.778** | 2,753 | 0.148 |
(Compare exp2A head only: 0.498, 0.691 after 2 epochs. The failed 06 run: about 0.5 every epoch, 4 unique scores, LoRA B up to 2.1.)
**Conclusion: ROOT CAUSE CONFIRMED and fixed.** With LoRA lr 1e-4, 64-user accumulation, a fp32 head and the backbone in
eval mode, LoRA no longer collapses z (B norms 10–15× smaller) and the model **keeps learning**. It is still climbing at
epoch 4, on a single cut, a small-shard subset, and only 7 val positives, so the val AUC is noisy.
**Remaining:** port the fixes into the 06 generator (all 3 cuts, a shuffled batch order across cuts, more epochs) and
re-run approach B to compare with the frozen heads on the full val/test.
