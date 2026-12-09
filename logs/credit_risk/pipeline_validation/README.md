# Pipeline validation: tok_pit sequenced shards

Run date: 2026-12-09. Notebook: `notebook/foundation_model_data_pipeline_validation_tok_pit.ipynb`, a copy of
`notebook/foundation_model_data_pipeline_validation.ipynb` with only the config cells changed. The original
notebook and `data/` were not modified.

**Overall result: PASS (44 PASS, 0 WARNING, 0 FAIL, 0 ERROR, 3 SKIPPED)** on a capped sample of 2,371 of 9,585
users. A separate pyarrow pass over all 7 shards found no problems either (see the full-coverage section below).

## Inputs

| Notebook input | Value | Exists |
|---|---|---|
| `SEQUENCED_PATH` | `data/credit_risk/tok_pit/shards/` (7 parquet files, one schema) | yes |
| `VOCAB_FILE` | `data/credit_risk/tok_pit/tokenizer/tokenizer.json` (fm_10k tokenizer, `vocab_size` 3556) | yes |
| `ENCODED_PATH` | `None` | no such output in this pipeline |
| Manifest (used only by the sanity script) | `data/credit_risk/tok_pit/shard_manifest.json` (n_users 9585, n_shards 7) | yes |

Special token IDs were checked against `pragmatiq/data/tokenizer.py` (`PAD, MASK, UNK, USR, EVT = 0, 1, 2, 3, 4`).
They match the notebook defaults, so `PAD_ID`, `MASK_ID` and `UNK_ID` were left as they are.

**Why there is no encoded output:** the notebook's encoded output means one row per event with token ID list
columns (`key_ids` / `value_ids`). This pipeline writes token IDs only in the per-user sequenced shards.
`data/intake_out_10k/events.parquet` has string key/value fields, not token IDs, and 30M rows. Pointing the notebook
at it would make the Section 8 token checks fail on text values, and loading it into pandas would not fit in memory.
The notebook has no mode for string-field event files, so `ENCODED_PATH = None`. The encoded checks and the
Section 11 cross-check are therefore SKIPPED.

## Config changes compared with the original

Only cells 4 (Section 2) and 12 (Section 6) changed. The script that makes the copy is `make_tok_pit_copy.py`.

| Setting | Original | Copy | Why |
|---|---|---|---|
| `ENCODED_PATH` | Windows placeholder | `None` | No per-event token-ID output exists (see above) |
| `SEQUENCED_PATH` | Windows placeholder | absolute path to `data/credit_risk/tok_pit/shards` | Our sequenced output |
| `VOCAB_FILE` | `None` | absolute path to `tok_pit/tokenizer/tokenizer.json` | Sets the upper limit for token IDs (3555) and names keys and values in Section 12 |
| `MAX_ROWS_PER_OUTPUT` | `None` | `2371` | Memory limit (see the next section) |
| `EARLIEST_TIMESTAMP` | `"2000-01-01"` | `"2015-01-01"` | Window suited to this data. The check only covers `event_ts`, and the data starts in 2025 |
| `LATEST_TIMESTAMP` | `None` (today + 1 year = 2027-12-09) | `"2028-12-31"` | The synthetic data runs to 2028-10-12. The default would flag valid events as being in the future |

The `SEQUENCED` column dict was **not changed**. `pyarrow.parquet.read_schema` shows the shards have exactly the
reference column names: `user_id`, `key_ids`, `value_ids`, `positions`, `event_offsets`, `event_ts`, `time_log`,
`hour`, `dow`, `dom`, `source_ids`, `prof_key_ids`, `prof_value_ids`, `prof_positions`, `prof_offsets`,
`prof_time_log`, `prof_ts`. All are `large_list` columns. `user_id` is a string. `event_ts` and `prof_ts` are int64
microseconds.

## Sample cap and its bias

- Free memory before the run was about 5.5 to 6.0 GB out of 15.8 GB, on a shared machine. The full shards decode to
  more than 3.5 GB in Arrow, and pandas plus the notebook's working copies would need more than 10 GB. Free memory was
  well under 9 GB, so the cap was set to 2,371.
- The notebook reads files in sorted order and reads each file whole before slicing. With a cap of 2,371
  (= 4 + 19 + 110 + 563 + 1,675 rows in band0..band4), it reads exactly the five small files and never opens
  `band5_shard00000` or `band5_shard00001`. The kernel's peak RSS was about 1.7 GB.
- **Bias:** bands are buckets of history length (manifest band edges 8/32/128/512/2048/8192 tokens). The sample is
  every user with a **shorter history**: 2,371 users, 2.53M events and 23.3M event tokens. The 7,214 longest-history
  users in band5 (about 92% of tokens) were not loaded into pandas. They are covered only by the pyarrow sanity check
  below, which tests token ranges, special tokens, counts and uniqueness. It does not test offsets, alignment or time
  order.
- Section 11 (encoded vs sequenced) is SKIPPED. It would be skipped anyway because the rows are capped. In this run
  it was skipped first because there is no encoded output ("Needs both outputs").

## Final summary table (Section 13)

| Status | Count |
|---|---|
| PASS | 44 |
| WARNING | 0 |
| FAIL | 0 |
| ERROR | 0 |
| SKIPPED | 3 |

Main PASS details on the sample:
- one schema across all 7 files
- 2,371 rows, no nulls, no duplicate rows, 2,371 unique users
- `key_ids` 6..138 and `value_ids` 141..3555 (allowed 0..3555)
- `prof_key_ids` 5..120 and `prof_value_ids` 139..3142
- no [PAD], [MASK] or [UNK] tokens
- token lists, per-event lists and offsets all consistent, with no event that has zero tokens
- `event_ts` read as microseconds, from 2025-06-26 to 2028-10-12, all inside the window and in time order
- hour 0..23, dow 0..6, dom 1..31, time_log 0..130.96, prof_time_log 0..147.22

## Non-PASS checks

All three are SKIPPED. None is a WARNING, FAIL or ERROR.

| Section | Dataset | Check | Details | Judgement |
|---|---|---|---|---|
| 3. Files | Encoded | Output provided | No path set in Section 2. | Expected: this pipeline has no per-event token-ID output |
| 7. Basic | Encoded | Dataset is not empty | Output not provided. | Expected, for the same reason |
| 11. Cross-check | Both | Encoded vs sequenced | Needs both outputs. | Expected: there is no encoded output, and it would also be skipped because rows are capped. The pyarrow check below makes up for part of it: events and tokens summed over all shards match the manifest exactly |

### Things the notebook does not check (for information)

- `prof_ts` holds `-1` for 63,148 of 82,687 profile tokens (about 76%) across all shards. These are profile fields
  with no timestamp. Sentinel values are expected from a tokenizer like this, and `prof_time_log` is 0 for them.
  Real `prof_ts` values start at 2003-11-20, which is before the 2015 `EARLIEST_TIMESTAMP`. These are lifelong
  profile dates such as account-open dates. The notebook checks only `event_ts` against the window, so neither of
  these affects the result. Anyone who adds a `prof_ts` window check must allow both `-1` and dates from the 2000s.
- Section 12 lays out the first user's events. Each event starts with the `source` key (124) and the value
  `transaction`, and the key/value pairs belong together. Event 1 (2025-10-01) carries a large block of
  account-snapshot attributes. This looks right for the data design.

## Full-coverage sanity check with pyarrow, no pandas (all 7 files)

Script: `full_coverage_sanity.py`. Output: `full_coverage_sanity_output.txt`. The script reads metadata and schemas,
then reads one column at a time and frees Arrow's pool between columns. It reads band5 files only when
MemAvailable is above 4 GB. MemAvailable was 5.5 GB and 5.4 GB, so both band5 files were read. Peak RSS was about
3.3 GB.

| Check | Result |
|---|---|
| Files compared with manifest `n_shards` | 7 = 7; one schema |
| Rows per file | band0 4, band1 19, band2 110, band3 563, band4 1675, band5_00000 4096, band5_00001 3118 |
| Sum of rows compared with manifest `n_users` | 9,585 = 9,585 |
| `user_id` unique across all shards | 9,585 read, 9,585 unique |
| `tokenizer.hash` compared with manifest `tokenizer_hash` | match |
| `key_ids` (273,776,565 tokens) | min 6, max 138 < vocab_size 3556; PAD/MASK/UNK = 0/0/0 |
| `value_ids` (273,776,565) | min 141, max 3555 < 3556; PAD/MASK/UNK = 0/0/0 |
| `prof_key_ids` (82,687) | min 5, max 120 < 3556; PAD/MASK/UNK = 0/0/0 |
| `prof_value_ids` (82,687) | min 139, max 3142 < 3556; PAD/MASK/UNK = 0/0/0 |
| Total event tokens compared with manifest `total_tokens` | 273,776,565 = 273,776,565 |
| Total events (sum of `len(event_offsets) - 1`) compared with manifest `total_events` | 29,828,446 = 29,828,446 |
| `event_ts` over all data | 2025-06-19 08:48 to 2028-10-12 16:36 UTC, no negative values |

Note: the manifest has no `vocab_size`. It comes from `tokenizer.json`, and the hash ties the two files together.
`value_ids` max = 3555 = vocab_size - 1, the last ID in the vocabulary, which is valid.

## Files

- `notebook/foundation_model_data_pipeline_validation_tok_pit.ipynb`: the executed copy, with outputs saved
- `logs/credit_risk/pipeline_validation/validation_outputs.txt`: text export of all cell outputs
- `logs/credit_risk/pipeline_validation/make_tok_pit_copy.py`: builds the copy and makes the config edits
- `logs/credit_risk/pipeline_validation/full_coverage_sanity.py` and `full_coverage_sanity_output.txt`: the pyarrow check

Commands, run from the repo root:
```
.FM_pretraining/bin/python logs/credit_risk/pipeline_validation/make_tok_pit_copy.py
cd notebook && PATH=$PWD/../.FM_pretraining/bin:$PATH ../.FM_pretraining/bin/python ../scripts/run_notebook.py foundation_model_data_pipeline_validation_tok_pit.ipynb
.FM_pretraining/bin/python scripts/export_notebook_outputs.py notebook/foundation_model_data_pipeline_validation_tok_pit.ipynb logs/credit_risk/pipeline_validation/validation_outputs.txt
.FM_pretraining/bin/python logs/credit_risk/pipeline_validation/full_coverage_sanity.py > logs/credit_risk/pipeline_validation/full_coverage_sanity_output.txt
```
