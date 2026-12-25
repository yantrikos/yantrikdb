"""Merging similar memories happens only when the caller asks for it."""

import inspect
import json

import pytest
from yantrikdb import YantrikDB

DIM = 8


def _vec(seed):
    raw = [((seed * 7 + i * 3) % 11) + 1.0 for i in range(DIM)]
    norm = sum(x * x for x in raw) ** 0.5
    return [x / norm for x in raw]


@pytest.fixture
def db():
    engine = YantrikDB(db_path=":memory:", embedding_dim=DIM)
    for i in range(12):
        engine.record(
            f"Alice met Bob at the harbour, visit {i}",
            memory_type="episodic",
            embedding=_vec(1.0 + (i % 3) * 0.001),
        )
    yield engine
    engine.close()


def _merged(db):
    return db.stats()["consolidated_memories"]


def test_think_does_not_merge_by_default(db):
    assert db.think()["consolidation_count"] == 0
    # A config that does not mention merging must not turn it on either.
    assert db.think({"run_conflict_scan": False})["consolidation_count"] == 0
    assert _merged(db) == 0


def test_think_merges_when_asked(db):
    assert db.think({"run_consolidation": True})["consolidation_count"] > 0
    assert _merged(db) > 0


def test_maintenance_cycle_does_not_merge_by_default(db):
    assert json.loads(db.run_maintenance_cycle())["think_consolidations"] == 0
    assert _merged(db) == 0


def test_maintenance_cycle_merges_when_asked(db):
    report = json.loads(db.run_maintenance_cycle(run_consolidation=True))
    assert report["think_consolidations"] > 0
    assert _merged(db) > 0


def test_rest_request_defaults_to_off():
    pytest.importorskip("fastapi")
    from yantrikdb.api import ThinkRequest

    assert ThinkRequest().run_consolidation is False


def test_mcp_tool_defaults_to_off():
    pytest.importorskip("mcp")
    from yantrikdb.mcp.tools import memory_think

    assert inspect.signature(memory_think).parameters["run_consolidation"].default is False
