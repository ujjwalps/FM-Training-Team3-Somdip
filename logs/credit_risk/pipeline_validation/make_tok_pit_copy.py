"""Copy the validation notebook and set only its config cells for the tok_pit run.

Run from repo root:
  .FM_pretraining/bin/python logs/credit_risk/pipeline_validation/make_tok_pit_copy.py
"""
import nbformat

SRC = "notebook/foundation_model_data_pipeline_validation.ipynb"
DST = "notebook/foundation_model_data_pipeline_validation_tok_pit.ipynb"
REPO = "/home/somdip.sen/FM-Training-Team3-Somdip"

nb = nbformat.read(SRC, 4)


def replace(cell_idx, old, new):
    src = nb.cells[cell_idx].source
    assert src.count(old) == 1, (cell_idx, old)
    nb.cells[cell_idx].source = src.replace(old, new)


# Section 2 (cell 4): paths and row cap
replace(4, 'ENCODED_PATH   = r"C:\\path\\to\\your\\encoded_output"',
        "# tok_pit run: no per-event token-id (encoded) output exists in this pipeline\n"
        "ENCODED_PATH   = None")
replace(4, 'SEQUENCED_PATH = r"C:\\path\\to\\your\\sequenced_output"',
        f'SEQUENCED_PATH = r"{REPO}/data/credit_risk/tok_pit/shards"')
replace(4, "VOCAB_FILE = None",
        f'VOCAB_FILE = r"{REPO}/data/credit_risk/tok_pit/tokenizer/tokenizer.json"')
replace(4, "MAX_ROWS_PER_OUTPUT = None",
        "# tok_pit run: 2371 = rows of band0..band4 (4+19+110+563+1675); keeps the two\n"
        "# band5 shards (~3.2 GB decoded) out of memory on the shared 15 GB machine.\n"
        "MAX_ROWS_PER_OUTPUT = 2371")

# Section 6 (cell 12): only the time window; the SEQUENCED column defaults already
# match the shard schema exactly (checked with pyarrow.parquet.read_schema).
replace(12, 'EARLIEST_TIMESTAMP = "2000-01-01"',
        'EARLIEST_TIMESTAMP = "2015-01-01"  # tok_pit run: lifelong profile dates go back to ~2016')
replace(12, "LATEST_TIMESTAMP   = None  # None: one year from today",
        'LATEST_TIMESTAMP   = "2028-12-31"  # tok_pit run: synthetic data runs to 2028-10-12')

for c in nb.cells:
    if c.cell_type == "code":
        c.outputs = []
        c.execution_count = None
nbformat.write(nb, DST)
print("wrote", DST)
