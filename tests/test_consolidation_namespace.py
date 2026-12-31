"""Tests for namespace-scoped consolidation in think() and consolidate() (#462)."""

import math

import pytest

from yantrikdb import YantrikDB
from yantrikdb.consolidate import consolidate

DIM = 8


def _vec(seed: float) -> list[float]:
    raw = [math.sin(seed * (i + 1) * 1.7) + math.cos(seed * (i + 2) * 0.3) for i in range(DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def _seed_two_tenants(db: YantrikDB, count: int = 3) -> None:
    emb_a = _vec(1.0)
    emb_b = _vec(2.0)
    for i in range(count):
        db.record(
            f"tenant a note {i}",
            memory_type="episodic",
            embedding=emb_a,
            namespace="tenant:a",
        )
        db.record(
            f"tenant b note {i}",
            memory_type="episodic",
            embedding=emb_b,
            namespace="tenant:b",
        )


def _base_config(**overrides) -> dict:
    cfg = {
        "run_consolidation": True,
        "run_conflict_scan": False,
        "run_pattern_mining": False,
        "run_personality": False,
        "consolidation_sim_threshold": 0.9,
        "consolidation_time_window_days": 3650.0,
        "consolidation_min_cluster": 2,
        "consolidation_limit": 100,
        "consolidation_require_entity_overlap": False,
        "min_active_memories": 1,
        "max_triggers": 100,
    }
    cfg.update(overrides)
    return cfg


@pytest.fixture
def db():
    engine = YantrikDB(db_path=":memory:", embedding_dim=DIM)
    yield engine
    engine.close()


def test_think_accepts_consolidation_namespace_and_scopes_consolidation(db):
    _seed_two_tenants(db)

    out = db.think(_base_config(consolidation_namespace="tenant:a"))
    assert out["consolidation_count"] == 1
    assert db.stats(namespace="tenant:a")["consolidated_memories"] == 3
    assert db.stats(namespace="tenant:b")["consolidated_memories"] == 0


def test_think_none_consolidation_namespace_merges_store_wide(db):
    _seed_two_tenants(db)

    out = db.think(_base_config(consolidation_namespace=None))
    assert out["consolidation_count"] == 2
    assert db.stats(namespace="tenant:a")["consolidated_memories"] == 3
    assert db.stats(namespace="tenant:b")["consolidated_memories"] == 3


def test_think_empty_consolidation_namespace_targets_default(db):
    emb_def = _vec(1.0)
    emb_other = _vec(2.0)
    for i in range(3):
        db.record(f"default note {i}", memory_type="episodic", embedding=emb_def, namespace="default")
        db.record(f"foreign note {i}", memory_type="episodic", embedding=emb_other, namespace="tenant:b")

    out = db.think(_base_config(consolidation_namespace="", min_active_memories=3))
    assert out["consolidation_count"] == 1
    assert db.stats(namespace="default")["consolidated_memories"] == 3
    assert db.stats(namespace="tenant:b")["consolidated_memories"] == 0


def test_think_still_rejects_misspelled_config_key(db):
    with pytest.raises(ValueError, match="unknown config key"):
        db.think({"consolidation_ns": "tenant:a"})
    with pytest.raises(ValueError, match="unknown config key"):
        db.think({"consolidation_namespace": "tenant:a", "consolidation_ns": "tenant:a"})


def test_think_scoped_emits_no_consolidation_ready_trigger(db):
    emb = _vec(1.0)
    for i in range(12):
        db.record(f"tenant a msg {i}", memory_type="episodic", embedding=emb, namespace="tenant:a")

    out = db.think(_base_config(consolidation_namespace="tenant:a", min_active_memories=10))
    trigger_types = [t["trigger_type"] for t in out["triggers"]]
    assert "consolidation_ready" not in trigger_types


def test_consolidate_namespace_scopes_and_normalizes_empty(db):
    _seed_two_tenants(db)

    results = consolidate(db, sim_threshold=0.9, time_window_days=3650.0, namespace="tenant:a")
    assert len(results) == 1
    assert db.stats(namespace="tenant:a")["consolidated_memories"] == 3
    assert db.stats(namespace="tenant:b")["consolidated_memories"] == 0

    emb_def = _vec(3.0)
    for i in range(2):
        db.record(f"default pair {i}", memory_type="episodic", embedding=emb_def, namespace="default")

    def_results = consolidate(db, sim_threshold=0.9, time_window_days=3650.0, namespace="")
    assert len(def_results) == 1
    assert db.stats(namespace="default")["consolidated_memories"] == 2
    assert db.stats(namespace="tenant:b")["consolidated_memories"] == 0
