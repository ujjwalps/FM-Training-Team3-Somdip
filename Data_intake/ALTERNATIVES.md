# Alternatives: options not taken, and when to take them

Each entry names the option, what it would buy, what it would cost, and the decision (DECISIONS.md) it is the
alternative to. Use this list when backtracking: each one is a separate, reversible change.

## Code and packaging

**A1. Fold the intake into pragmatiq as a `pragmatiq ingest` command** (vs D1, D2)
Add `api.ingest()` and a Typer sub-app beside `synth`, so one install runs everything. Costs: changes pragmatiq's
public CLI (its contract tests in `tests/contract/test_cli_commands.py` would need updating), adds polars as a
pragmatiq dependency, and makes your copy drift from upstream Dynamiq releases. Take it once the team commits to
maintaining its own fork.

**A2. Rename the tool fully** (`fluxtra-intake` to e.g. `pragmatiq-intake`) (vs D3)
Includes its env vars and the work-folder marker. Purely cosmetic, and work folders made before the rename stop being
resumable. Take it if the fluxtra name is being retired.

**A3. Import the tokenizer thresholds instead of copying them** (vs D3)
`report.py` hard-codes `CATEGORICAL_THRESHOLD = 1000` and `NUMERIC_BUCKETS = 64`. They equal pragmatiq's
`TokenizerConfig` defaults today. Reading them from pragmatiq, the way `build.py` reads the schemas, stops them
drifting. About 5 lines.

**A4. Make the intake's forecast match pragmatiq's rule in code** (vs D10)
Two ways: (a) have `report.py` apply pragmatiq's own test (at least 99.5% of values parse as numbers, more than
4 x n_buckets distinct values) instead of trusting the mapping's `numeric` marks; or (b) have the intake write a
tokenizer config with `force_numeric` / `force_categorical` beside its outputs, so the marks actually reach
pragmatiq. (b) gives you control; (a) keeps one source of truth. Today the marks only affect the report.

**A5. Warn about pragmatiq's per-event token cap in the intake report** (vs D8)
Count non-null fields per event per source and flag sources near `max_event_tokens` (24). This would have caught the
truncation in V7 without running the tokenizer.

## Mapping

**A6. Enrich txn_event with merchant data** (vs D11)
Set merchant to `action: enrich`, `enrich_into: txn_event`, `enrich_on: merchant_id`, which adds `primary_mcc`
(and `merchant_country`, already on the transaction). MCC is a strong spending signal; it costs one token per
transaction event (median would go from 17 to 18, still under 24).

**A7. Order transactions by `event_timestamp`** (vs D7)
Behavioural time instead of availability time. Better for describing behaviour, worse for point-in-time
correctness once histories are cut at label eval points.

**A8. Keep lifecycle dates as durations** (vs D8)
`open_date`, `close_date` and `delinquency_start_date` carry account age and delinquency length, but only as
numbers relative to the event. Compute days-since in a view before intake; pragmatiq would then bin them.

**A9. Raise pragmatiq's `max_event_tokens` instead of dropping fields** (vs D8)
Keeps every field at the cost of longer sequences and more compute per user. Worth it only for fields that carry
signal, which raw dates do not.

**A10. Treat customer_snapshot as profile context** (vs D9)
Map it as `entity_master` with `latest_by: snapshot_date`: the latest scores and holdings go into the profile, and
55,004 snapshot events disappear. You lose the history of score and AUM changes.

**A11. Keep fraud and collections cases out of the pretraining input** (vs D11)
They are bank-side outcomes. Leaving them in is fine for general embeddings, but they leak into any later fraud or
credit probe. Set `skip: true` on the four tables for those experiments.

**A12. `drop_future_events: false` instead of a fixed clock** (vs D5)
Same rows kept, but the profile `as_of` then depends on the wall clock, and the run is no longer reproducible.

## Running

**A13. Run on GPU** (vs D12)
With cudf-polars installed and a CUDA card, `--device cuda` runs the melt and sort steps on the GPU, and the output
bytes stay the same. Worth it at 100k+ customers; at 10k the CPU run takes about 3.5 minutes.

**A14. Ship events.parquet across with stronger compression** (vs D14)
zstd level 9 brought it to 404.5 MB, still over the 400 MB transfer limit, and it would not be the intake's own
bytes. Rebuilding it locally is simpler and doubles as the cross-machine check.
