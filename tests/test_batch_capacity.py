"""#415: a batch that can never fit the engine's delta tier must say so.

One ``record_batch`` reserves a vector slot per new item, all at once, and the
delta holds at most ``YANTRIKDB_DELTA_MAX`` (default 256). A larger batch used
to raise ``Backpressure`` (retryable) on every attempt, so a caller obeying it
looped forever. It now raises ``WriteExceedsDeltaCapacity``, a distinct type
that is NOT a ``Backpressure``. The engine-side semantics (boundary, fresh-slot
counting, ordinary backpressure staying retryable) are pinned by the Rust
suite (``engine/tests/batch_capacity.rs``); these tests pin the Python mapping.
"""

import math

import pytest

import yantrikdb
from yantrikdb import YantrikDB

DIM = 8
DELTA_MAX = 256  # the engine default; the test environment does not override it


def _vec(seed: float) -> list[float]:
    raw = [math.sin(seed * 1.7 + i * 2.3) + math.cos(seed * 0.3 + i * 3.1) for i in range(DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def _items(start: int, count: int) -> list[dict]:
    return [{"text": f"capacity probe {i}", "embedding": _vec(i + 0.5)} for i in range(start, start + count)]


@pytest.fixture
def db():
    engine = YantrikDB(db_path=":memory:", embedding_dim=DIM)
    yield engine
    engine.close()


def test_exception_is_exported_and_not_a_backpressure():
    cls = yantrikdb.WriteExceedsDeltaCapacity
    assert issubclass(cls, RuntimeError)
    assert not issubclass(cls, yantrikdb.Backpressure)
    assert not issubclass(yantrikdb.Backpressure, cls)


def test_over_large_batch_raises_the_non_retryable_type(db):
    with pytest.raises(yantrikdb.WriteExceedsDeltaCapacity) as caught:
        db.record_batch(_items(0, DELTA_MAX + 44))
    msg = str(caught.value)
    assert str(DELTA_MAX + 44) in msg and str(DELTA_MAX) in msg
    assert "retry after" not in msg
    assert db.stats()["active_memories"] == 0


def test_batch_at_the_limit_lands_and_one_over_is_refused(db):
    with pytest.raises(yantrikdb.WriteExceedsDeltaCapacity):
        db.record_batch(_items(0, DELTA_MAX + 1))
    rids = db.record_batch(_items(0, DELTA_MAX))
    assert len(rids) == DELTA_MAX
