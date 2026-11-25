# Decisions: why each choice was made

Each entry says what was decided, why, and what evidence it rests on. Records of the actual edits are in
CHANGE_RECORDS.md; the options not taken are in ALTERNATIVES.md.

## D1. The swap happens at the data contract, so pragmatiq needs no code change

pragmatiq's pipeline is `synth generate -> validate -> tokenize -> pretrain -> embed`. The generator's only job is to
write `events.parquet` and `profiles.parquet` (plus optional transfers and labels) in the schemas defined in
`pragmatiq/core/schema.py`. Everything after it reads those files and nothing else. pragmatiq's own
bring-your-own-data guide says the same: produce the files, and everything downstream is identical.

The intake writes exactly those two files. So replacing the generator head means running the intake where
`pragmatiq synth generate` used to run, then carrying on with `pragmatiq validate` and `pragmatiq tokenize` as before.
Evidence: V2 and V3 in CHANGE_RECORDS.md.

What the run produces is the contract data, not embeddings. Embeddings come out of `pragmatiq embed`, as one
`embeddings.parquet` (user_id plus a vector), and only after `tokenize` and `pretrain`.

## D2. Bind the intake to pragmatiq by import, and keep the fallback

The intake was written against a package called `fluxtra`, whose module layout matches pragmatiq one for one:
`core/schema.py` (EVENTS_SCHEMA, PROFILES_SCHEMA, SOURCES), `storage/cache.py` (`materialize_dir`, `put_dir`),
`data/tokenizer.py` (TokenizerConfig). Every one of those imports sat inside `try/except ImportError`. With only
pragmatiq installed, all of them failed quietly and the intake ran on its own copies:

- the schemas came from a private copy, so nothing kept them in step with pragmatiq;
- the source-name check was switched off, so a mapping with a source pragmatiq rejects would only fail later, at
  `pragmatiq validate`, after the full transform;
- a remote source or output (`s3://` and so on) failed with an instruction to install a package that does not exist;
- the device env var was one pragmatiq never sets.

Pointing those imports at pragmatiq fixes all four and keeps the fallback, so the intake still runs where pragmatiq
is not installed.

## D3. Rename only what became false

Changed: every place that names the package providing the contract, storage layer, tokenizer thresholds or device
variable, because after D2 those statements would be wrong and would send a reader to the wrong code.

Not changed: the tool's own identity (`fluxtra-intake`, its env vars, its work-folder marker, temp-folder
prefixes). Renaming the tool is a naming call for you, it changes nothing functionally, and renaming the marker would
stop `--resume` from recognising work folders made before the rename. See A2.

## D4. Tests first

Four tests describe the binding: schemas are pragmatiq's objects, sources are checked against pragmatiq's list, the
device variable is `PRAGMATIQ_DEVICE`, and a remote source is staged through pragmatiq's storage layer (an in-memory
fsspec filesystem, so no cloud credentials are needed). They were committed first and failed 4 of 4 on the code as
received, then passed 4 of 4 after the change.

## D5. Run with a fixed clock: `--now 2028-10-13`

The sample runs from 2025-10-01 to 2028-09-30, and `record_available_timestamp` goes up to 2028-10-12 16:36. The
intake drops events dated after its clock (`drop_future_events: true`). With the default clock (today, 2026-11-23)
about two thirds of the data would have been dropped as "future". 2028-10-13 is the first midnight after the
latest timestamp, so nothing real is dropped. A fixed clock also makes the run reproducible, and it becomes the
profiles' `as_of`, since customer_profile has no as_of column.

## D6. Timezone UTC

The timestamps carry no zone. Nothing in the data says they are local time, so they are read as UTC, the intake's
default. If they are local, set `options.timezone` in the mapping and pragmatiq's `calendar_tz`; this changes the
hour and day features, not the event order.

## D7. txn_event time is `record_available_timestamp` (kept from the draft)

The time column decides where an event sits in the history. `record_available_timestamp` is when the bank knew
about the record, which is what a model serving live can see. `event_timestamp` is when the customer acted. For
authorisations the two are seconds apart; for postings and settlements, hours to days. Point-in-time correctness
won, because the same histories will later be cut at label eval points. See A7.

## D8. Drop date and datetime columns used as field values (17 columns)

pragmatiq's tokenizer turns each field into one token, adds one token for the source, and keeps at most 24 tokens
per event (`max_event_tokens`), cutting in key-name order. A date used as a value becomes a calendar string such as
`2026-06-14`; with about 1,100 distinct days that is above the 1,000-value categorical threshold, so it goes to BPE
and costs several tokens. It also only restates time the event's timestamp already carries.

Measured on a 500-customer subset (V7):

- drafted mapping: 6 date fields went to BPE, transaction events had a median of 27 tokens, and 64% were over the cap.
  The cut falls on the alphabetically last keys. Among the events over the cap (100 users), `txn_channel` was lost in
  100% of them, `transaction_type` in 99.4%, `settlement_timestamp` in 98.9% and `record_type` in 59%;
- reviewed mapping: no BPE fields, median 17 tokens, 0% over the cap.

It also removed 1,098 product_snapshot "events" on the subset whose only change was one of the dropped date columns.

## D9. Sources: product_event and customer_snapshot become `transaction`

pragmatiq accepts four sources: transaction, app, trading, communication. Discover put both tables under `app`, its
fallback when no name hint matches. Neither is app behaviour: product_event is account lifecycle (status changes,
limit changes, applications) and customer_snapshot is financial state (scores, holdings, AUM). The grouping used:
money and accounts under `transaction`, digital behaviour under `app`, bank-initiated cases under `communication`
(discover's choice for fraud and collections, kept).

## D10. `numeric` marks follow what pragmatiq actually does

In the intake, `numeric` only changes the intake's own report: its forecast of what the tokenizer will do. It does
not reach pragmatiq, whose tokenizer decides for itself. A field is binned if at least 99.5% of its values parse as
numbers and it has more than 256 distinct values; otherwise it is categorical, or BPE text above 1,000 distinct
values. The first run's report warned that `fx_rate` "looks like an identifier, drop it" and suggested dropping
`interest_rate_pct`. Both were false alarms: pragmatiq bins both (V5). The marks now list exactly the 21 keys
pragmatiq bins, so the report and the tokenizer agree. See A4 for fixing this in code instead.

## D11. Kept as drafted

Shapes, entity and time columns for every table; child tables linked through `alert_id` and `collection_case_id`;
the four lifelong dates on customer_profile (`acc_cre_ts` repeats `relationship_open_date`, which costs one profile
token and does no harm); `merchant` dropped rather than joined in (A6); fraud and collections as `communication`.

## D12. Ran on CPU

There is no GPU in the sandbox. The intake writes the same bytes on either engine: it tests each GPU step against
the CPU answer before using it. The full run took 210 s on 2 cores.

## D13. Worked on copies; your folder is written only after you approve

Code changes were made and tested on a copy. Your pragmatiq repo was not touched, and the patched intake goes into
your FM_LnD folder only after you approve it.

## D14. events.parquet is regenerated on your machine

It is 501.7 MB, above the 400 MB limit for writing a file back to your computer from this workspace. A version
re-compressed only to fit (zstd level 9) still came to 404.5 MB, and it would not be the file the intake writes. One
command rebuilds it in a few minutes, and V1 to V8 give you the numbers to compare against.
