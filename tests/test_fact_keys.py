"""fact_keys(prefix, namespace, limit): enumerate named facts by key prefix.

The binding returns plain dicts; these tests check the shape, the head
semantics against fact_key_heads, the limit and the argument errors.
"""

import math

import pytest

from yantrikdb import YantrikDB

DIM = 8


def _vec(seed: float) -> list[float]:
    raw = [(seed + i) * 0.1 for i in range(DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


@pytest.fixture
def db():
    d = YantrikDB(db_path=":memory:", embedding_dim=DIM)
    yield d
    d.close()


def _put(db, key, text, ts, namespace="default"):
    return db.record(
        text,
        memory_type="semantic",
        metadata={"fact_key": key, "value": text},
        embedding=_vec(ts % 7),
        namespace=namespace,
        created_at=ts,
    )


def test_groups_current_heads_by_key(db):
    assert db.fact_keys("work/") == {"keys": [], "truncated": False}
    old = _put(db, "work/engine/status", "status one", 1000.0)
    new = _put(db, "work/engine/status", "status two", 2000.0)
    db.link(new, old, "supersedes")
    nxt = _put(db, "work/engine/next", "ship it", 1500.0)
    a = _put(db, "work/plugin/blocker", "blocker a", 3000.0)
    b = _put(db, "work/plugin/blocker", "blocker b", 4000.0)
    _put(db, "ct128/ip", "10.0.0.1", 1000.0)
    _put(db, "work/engine/status", "other namespace", 5000.0, namespace="lab")

    out = db.fact_keys("work/")
    assert out["truncated"] is False
    assert [k["key"] for k in out["keys"]] == [
        "work/engine/next",
        "work/engine/status",
        "work/plugin/blocker",
    ]
    assert [h["rid"] for h in out["keys"][0]["heads"]] == [nxt]
    status = out["keys"][1]["heads"]
    assert [h["rid"] for h in status] == [new]
    assert status[0]["text"] == "status two"
    assert status[0]["created_at"] == 2000.0
    assert status[0]["metadata"]["value"] == "status two"
    assert [h["rid"] for h in out["keys"][2]["heads"]] == [b, a]

    everything = db.fact_keys()
    assert [k["key"] for k in everything["keys"]][0] == "ct128/ip"
    for entry in everything["keys"]:
        assert [h["rid"] for h in entry["heads"]] == db.fact_key_heads(entry["key"])
    assert len(db.fact_keys("work/", namespace="lab")["keys"]) == 1
    assert len(db.fact_keys(" WORK/Engine/ ")["keys"]) == 2


def test_limit_truncates_on_key_boundaries(db):
    for i, line in enumerate("abcde"):
        _put(db, f"work/{line}/status", f"{line} old", float(i))
        _put(db, f"work/{line}/status", f"{line} new", 100.0 + i)
    two = db.fact_keys("work/", limit=2)
    assert two["truncated"] is True
    assert [k["key"] for k in two["keys"]] == ["work/a/status", "work/b/status"]
    assert all(len(k["heads"]) == 2 for k in two["keys"])
    assert db.fact_keys("work/", limit=5)["truncated"] is False


@pytest.mark.parametrize("prefix", ["-work", "work/%", "work/ x", "/"])
def test_bad_prefix_is_value_error(db, prefix):
    with pytest.raises(ValueError):
        db.fact_keys(prefix)


@pytest.mark.parametrize("limit", [0, 1001])
def test_bad_limit_is_value_error(db, limit):
    with pytest.raises(ValueError):
        db.fact_keys("work/", limit=limit)
