"""think(scan_namespace=...) and namespace= on the trigger calls (#483)."""

import pytest
from yantrikdb import YantrikDB


class Stub:
    def encode(self, text):
        return [1.0] + [0.0] * 7


@pytest.fixture
def db():
    store = YantrikDB(":memory:", embedding_dim=8)
    store.set_embedder(Stub())
    for ns in ("ns-a", "ns-b"):
        for i in range(2):
            store.record(f"{ns}: the plan is fixed, step {i}", namespace=ns)
    return store


def _think(store, **extra):
    store.think({"run_consolidation": False, "run_pattern_mining": False, **extra})


def test_scan_namespace_limits_the_triggers(db):
    _think(db, scan_namespace="ns-a")
    assert db.get_pending_triggers(limit=50, namespace="ns-a")
    assert not db.get_pending_triggers(limit=50, namespace="ns-b")
    _think(db)
    assert db.get_pending_triggers(limit=50, namespace="ns-b")


def test_none_is_store_wide(db):
    _think(db, scan_namespace=None)
    assert db.get_pending_triggers(limit=50, namespace="ns-a")
    assert db.get_pending_triggers(limit=50, namespace="ns-b")


@pytest.mark.parametrize("step", ["deliver_trigger", "dismiss_trigger"])
def test_a_trigger_of_another_namespace_is_refused(db, step):
    _think(db)
    trigger = db.get_pending_triggers(limit=1, namespace="ns-b")[0]["trigger_id"]
    with pytest.raises(RuntimeError, match="not in namespace 'ns-a'"):
        getattr(db, step)(trigger, namespace="ns-a")
    assert getattr(db, step)(trigger, namespace="ns-b") is True


def test_acknowledge_and_act_take_a_namespace(db):
    _think(db)
    trigger = db.get_pending_triggers(limit=1, namespace="ns-b")[0]["trigger_id"]
    assert db.deliver_trigger(trigger) is True
    for step in (db.acknowledge_trigger, db.act_on_trigger):
        with pytest.raises(RuntimeError, match="not in namespace"):
            step(trigger, namespace="ns-a")
        assert step(trigger, namespace="ns-b") is True
