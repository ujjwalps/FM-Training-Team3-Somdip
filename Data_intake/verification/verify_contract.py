"""V2 + V3: schemas equal pragmatiq's contract objects; full pragmatiq validate (every row)."""
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from pragmatiq.core.schema import EVENTS_SCHEMA, PROFILES_SCHEMA
from pragmatiq.validate import validate_dataset

out = Path(sys.argv[1])
ev, pr = pq.read_schema(out / "events.parquet"), pq.read_schema(out / "profiles.parquet")
print("events schema == pragmatiq EVENTS_SCHEMA:", ev.equals(EVENTS_SCHEMA))
print("profiles schema == pragmatiq PROFILES_SCHEMA:", pr.equals(PROFILES_SCHEMA))
md = pq.ParquetFile(out / "events.parquet").metadata
print(f"events rows {md.num_rows:,}  row groups {md.num_row_groups}  max rg rows "
      f"{max(md.row_group(i).num_rows for i in range(md.num_row_groups)):,}")
t0 = time.time()
rep = validate_dataset(out, max_rows=None)   # every row, not the default first 2M
print(f"pragmatiq validate (all rows, {time.time() - t0:.0f}s):")
print(rep.summary())
