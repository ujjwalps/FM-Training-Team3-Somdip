# Change records: intake as pragmatiq's data head

Every change made in this round, in the order made. Why each choice was made is in
DECISIONS.md (D-numbers); what else could have been done is in ALTERNATIVES.md (A-numbers).

- Date: 2026-11-23
- Intake baseline: `Data_intake 1.zip` as received (source files dated 2026-10-14)
- pragmatiq baseline: commit `eb6928c` (1.1.0), no changes made to it
- Order of work: tests added first (failed 4 of 4 on the baseline), then the binding (passed 4 of 4), then mappings and docs
- The whole code change, tests included, is in `intake_to_pragmatiq.patch` (apply to a clean copy with `git apply`)

## 1. Code changes (intake package)

| # | File and lines | Before | After | Why | Checked by |
|---|---|---|---|---|---|
| R1 | `tests/test_pragmatiq_binding.py` (new) | none | 4 tests on the binding | D4 | failed 4/4 on baseline, pass 4/4 after R2 to R5 |
| R2 | `intake/build.py` 33-37 | `from fluxtra.core.schema import EVENTS_SCHEMA, PROFILES_SCHEMA` | `from pragmatiq.core.schema import ...` | D2 | `test_contract_schemas_come_from_pragmatiq` |
| R3 | `intake/mapping.py` 231-246 | `SOURCES` imported from fluxtra; error message names fluxtra | imported from pragmatiq; message names `pragmatiq/core/schema.py` | D2 | `test_source_names_are_checked_against_pragmatiq` |
| R4 | `intake/connect.py` 107-112, 139-144 | `fluxtra.storage.cache`; hint `pip install fluxtra[aws] / [gcp] / [azure]` | `pragmatiq.storage.cache`; hint `pip install 'pragmatiq[s3]' / [gcs] / [azure]` (pragmatiq's real extra names) | D2 | `test_remote_source_is_staged_through_pragmatiq_storage` |
| R5 | `intake/engine.py` 26-27, 88 | `DEVICE_ENV = "FLUXTRA_DEVICE"` | `"PRAGMATIQ_DEVICE"` | D2 | `test_device_env_var_is_pragmatiqs` |
| R6 | `intake/cli.py` 24, 27 | help text names fluxtra | names pragmatiq | D3 | read |
| R7 | comments and docstrings: `build.py` 55, `report.py` 24, `connect.py` 3-6, 23, 96, `discover.py` 45, `api.py` 4, `resources.py` 16, `__init__.py` 1 | "fluxtra" as the package that provides the contract, storage or tokenizer | "pragmatiq" | D3 | read |

Size: 10 files, 29 lines changed one for one, 1 new test file. No logic changed.

Left as it was on purpose (A2): the tool's own name `fluxtra-intake` (CLI prog name, module docstrings), its own env vars
`FLUXTRA_INTAKE_MEMORY_FRACTION` and `FLUXTRA_INTAKE_GPU_MEMORY_FRACTION`, the work-folder marker
`.fluxtra-intake-work`, and the temp-folder prefixes.

pragmatiq: untouched. Your copy matches `eb6928c` in content. `git status` lists 270 files as modified only because
OneDrive flipped their mode from 100644 to 100755; `git diff HEAD --shortstat` shows 0 lines changed.

Verify the code change yourself, from this folder:

```bash
python -m pytest tests -q   # 4 passed (needs pragmatiq installed; skipped without it)
```

## 2. Configuration changes (mapping for the 10k sample)

`mappings/fm_lnd_10k.draft.yaml` is what `intake discover` produced. `mappings/fm_lnd_10k.yaml` is the reviewed
version used for the run; each changed line carries `# CHANGED` and a D-number.

| # | Change from the draft | Why |
|---|---|---|
| C1 | 17 date or datetime columns moved from fields to `drop`: txn_event `event_timestamp`, `posted_timestamp`, `settlement_timestamp`; session `session_end`; product_snapshot `open_date`, `close_date`, `delinquency_start_date`, `last_statement_date`, `last_due_date`; customer_snapshot `credit_score_bureau_date`, `credit_score_internal_date`; fraud_case `case_open_timestamp`; fraud_case_snapshot `disposition_timestamp`; collections_case `promise_made_timestamp`, `promise_date`, `arrangement_start_date`; collections_case_snapshot `action_timestamp` | D8 |
| C2 | `source_name` changed from `app` to `transaction` for product_event and customer_snapshot | D9 |
| C3 | `numeric` marks added for the 21 keys pragmatiq's tokenizer bins (first pass marked 7 that pragmatiq keeps categorical, and missed `fx_rate` and `interest_rate_pct`; corrected after the tokenizer check) | D10 |

Kept from the draft (D11): every table's shape, entity and time column, the child-table links, the four lifelong
dates on customer_profile, and `merchant` as a dropped dimension.

## 3. Run

```bash
cd Data_intake
python -m intake.cli --device cpu pipeline ../10k_data --mapping mappings/fm_lnd_10k.yaml --out ../intake_out_10k --now 2028-10-13
```

| Table | Rows in | Events out | Dropped, with reason |
|---|---:|---:|---|
| txn_event | 10,890,458 | 10,890,458 | none |
| interaction_event | 17,413,914 | 17,413,914 | none |
| session | 847,108 | 847,108 | none |
| product_event | 360,976 | 360,976 | none |
| product_snapshot | 285,532 | 249,205 | 36,327 unchanged since the previous snapshot |
| customer_snapshot | 57,762 | 55,004 | 2,758 unchanged since the previous snapshot |
| fraud_case | 2,171 | 2,171 | none |
| fraud_case_snapshot | 4,606 | 4,606 | none |
| collections_case | 610 | 610 | none |
| collections_case_snapshot | 4,394 | 4,394 | none |
| customer_profile | 10,000 | 10,000 profile rows | none |
| Total | 29,867,531 | 29,828,446 events | 39,085, all named; 0 unexplained |

- events.parquet: 29,828,446 rows, 228 row groups of at most 131,072 rows, 501.7 MB
- profiles.parquet: 10,000 rows, 0.27 MB
- 9,585 customers have events; 415 have a profile and no events (pragmatiq's tokenizer skips them, since it walks events.parquet)
- events per customer: min 6, median 3,511, p90 4,656, max 6,395 (pragmatiq's collate cap is 6,500)
- Machine: 2 CPU cores, 7.8 GB RAM, no GPU. 210 s end to end, peak 3.2 GB

## 4. Verification

| # | Check | Result |
|---|---|---|
| V1 | Every source row accounted for | 29,867,531 = 29,828,446 events + 39,085 named drops; 0 unexplained |
| V2 | Output schemas equal pragmatiq's `EVENTS_SCHEMA` and `PROFILES_SCHEMA` | equal |
| V3 | `pragmatiq validate` over every row (`max_rows=None`) | OK, 0 errors, 0 warnings |
| V4 | One customer (CIN0009920017) traced by hand from raw rows to events | values match, nulls absent, ids and date values absent, keys in name order |
| V5 | pragmatiq's real tokenizer fitted on the full output | 134 keys: 113 categorical, 21 numeric, 0 text; vocab 3,556 |
| V6 | Tokens per event on 300 users (942,267 events) against `max_event_tokens: 24` | transaction median 17, max 21; app median 5, max 9; communication median 5, max 12; 0% over the cap |
| V7 | Same check, drafted mapping vs reviewed, on a 500-customer subset | drafted: 64% of transaction events over the cap (median 27 tokens), 6 date fields sent to BPE, and `txn_channel` / `transaction_type` cut from nearly every over-cap event. Reviewed: 0% over, no BPE |
| V8 | Second full run with the final mapping (C3 marks changed) | events.parquet and profiles.parquet byte-identical to the first run (sha256 below); the `numeric` marks change only the report |

sha256 of the outputs (same pyarrow version required for a byte match; on another version compare row counts instead):

```
422d64febebab1b211b4df6df9c7f4c5bf01e4273dcc626397385f0a1e119605  events.parquet
4d97b4319b12b18e1aefd2608659819af550f615ee90df9f5be1f596519aa9fa  profiles.parquet
```

Environment used: Python 3.12.3, polars 1.44.2, pyarrow 26.0.1, numpy 2.5.5, pragmatiq 1.1.0 installed with `--no-deps`
plus its non-torch dependencies (validate and tokenize do not import torch).

Scripts used for V2 to V7 are in `verification/`.
