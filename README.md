# FM training, Team 3 (Somdip)

Bank tables in, a pretrained transactional foundation model out. The data head is `Data_intake`, which turns
raw tables into the two files pragmatiq reads (`events.parquet`, `profiles.parquet`). pragmatiq does the rest:
validate, tokenize, pretrain, embed.

## Status

| Part | State |
|---|---|
| Intake bound to pragmatiq (29 one-line renames, 4 tests) | done |
| 10k sample → events.parquet + profiles.parquet | done: 29,828,446 events, 10,000 profiles, 0 rows unaccounted for |
| pragmatiq validate on the output | done: 0 errors, 0 warnings over every row |
| Tokenize, pretrain, embed on the GPU server | next |

## Layout

```
Data_intake/
  intake/                the intake package
  tests/                 4 tests binding the intake to pragmatiq
  mappings/              fm_lnd_10k.yaml (reviewed) and fm_lnd_10k.draft.yaml (what discover produced)
  verification/          scripts behind every number in CHANGE_RECORDS.md
  CHANGE_RECORDS.md      every change, line by line
  DECISIONS.md           why each choice was made
  ALTERNATIVES.md        options not taken, and when to take them
  intake_to_pragmatiq.patch
docs/CODEDUMP.txt        codebase walkthrough and run outputs (plain text), appended as the work goes on
requirements.txt
```

pragmatiq is not copied here. It is installed from Dynamiq's repository at the exact commit the intake was
tested against (`eb6928c`, release 1.1.0), unmodified.

## Data (not in git)

Put the 12 source tables in `data/10k_data/` (one folder of parquet parts per table). Everything under
`data/` and every `.parquet` file is git-ignored: the tables are 570 MB and events.parquet alone is 502 MB,
above GitHub's 100 MB file limit.

## Run

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

cd Data_intake
python -m pytest tests -q          # 4 passed

# data head: about 4 minutes on 2 CPU cores
python -m intake.cli pipeline ../data/10k_data --mapping mappings/fm_lnd_10k.yaml \
    --out ../data/intake_out_10k --now 2028-10-13
pragmatiq validate ../data/intake_out_10k
```

Keep `--now 2028-10-13`: the data runs to 2028-10-12, so the default clock (today) would drop about two thirds
of it as future events. Expected result: 29,867,531 rows in, 29,828,446 events and 10,000 profiles out,
39,085 unchanged snapshot rows dropped, 0 unexplained. With polars 1.44.2 and pyarrow 26.0.1 the sha256 of
events.parquet starts with `422d64fe`.

Next, on the GPU server (not run yet):

```bash
pragmatiq tokenize ../data/intake_out_10k --out ../data/tok_10k --n-workers 8
pragmatiq pretrain ../data/tok_10k --name fm_10k --model-size small --show-config   # preview the plan
pragmatiq pretrain ../data/tok_10k --name fm_10k --model-size small
pragmatiq embed ../data/tok_10k --run runs/fm_10k --out ../data/embeddings_10k.parquet
```

## Attribution

pragmatiq is an independent implementation by Dynamiq inspired by the PRAGMA paper (arXiv 2604.08649) and is not
affiliated with or endorsed by Revolut. It is licensed under Apache-2.0.
