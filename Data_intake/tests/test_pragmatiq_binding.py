"""The intake must take its contract from pragmatiq, not from a private copy.

As received, the intake looked for a package called ``fluxtra``. With only
pragmatiq installed that import fails, the ImportError is swallowed, and the
intake falls back to its own copy of the schemas with the source-name check
switched off. These tests fail in that state and pass once it is bound to
pragmatiq.
"""

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pragmatiq_schema = pytest.importorskip("pragmatiq.core.schema")

from intake import build, connect, engine, mapping  # noqa: E402


def test_contract_schemas_come_from_pragmatiq():
    assert build.EVENTS_SCHEMA is pragmatiq_schema.EVENTS_SCHEMA
    assert build.PROFILES_SCHEMA is pragmatiq_schema.PROFILES_SCHEMA


def test_source_names_are_checked_against_pragmatiq(tmp_path):
    assert mapping._contract_sources() == set(pragmatiq_schema.SOURCES)
    bad = tmp_path / "mapping.yaml"
    bad.write_text(
        "client: t\n"
        "tables:\n"
        "  customers: {shape: entity_master, entity: cid}\n"
        "  txns: {shape: event_stream, entity: cid, time: ts, source_name: payments}\n",
        encoding="utf-8")
    with pytest.raises(mapping.MappingError, match="pragmatiq"):
        mapping.load_mapping(bad)


def test_device_env_var_is_pragmatiqs(monkeypatch):
    assert engine.DEVICE_ENV == "PRAGMATIQ_DEVICE"
    monkeypatch.setenv("PRAGMATIQ_DEVICE", "cpu")
    assert engine.resolve_engine("auto").device == "cpu"


def test_remote_source_is_staged_through_pragmatiq_storage():
    fs = fsspec.filesystem("memory")
    with fs.open("/bucket/data/customers.parquet", "wb") as f:
        pq.write_table(pa.table({"cid": ["a"]}), f)
    src = connect.Source(name="mem", uri="memory://bucket/data")
    with connect.staged(src) as path:
        assert (path / "customers.parquet").exists()
