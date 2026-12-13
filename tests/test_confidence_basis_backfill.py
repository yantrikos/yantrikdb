"""Issue #319: the `confidence_basis` backfill, through the Python binding.

The write paths stamp `memories.confidence_basis` since #352. Rows written
before that carry NULL; `maintain_confidence_basis_backfill` stamps them from
the basis their own metadata declares. Rust tests cover the semantics; these
check that a Python caller can run it, on plain and encrypted stores.

A legacy row is staged by clearing the column, and the column is read back,
from a child process (`tests/store_sql.py`): the engine links its own SQLite,
and a second in-process library does not serialise with it (#225).
"""
import os

import pytest

from yantrikdb import YantrikDB
from tests.store_sql import query_in_subprocess, raw_sql_in_subprocess

DIM = 8


def _vec(seed):
    return [((seed * 31 + i * 7) % 17) / 17.0 + 0.01 for i in range(DIM)]


def _column(path):
    rows = query_in_subprocess(
        path, "SELECT text, confidence_basis FROM memories ORDER BY rowid"
    )
    return [r[1] for r in rows]


def _stage_legacy_store(path, **open_kw):
    """Three records, then the column cleared as a pre-#352 engine left it."""
    db = YantrikDB(path, DIM, **open_kw)
    db.record("declares observation", embedding=_vec(1),
              metadata={"confidence_basis": "observation"})
    db.record("declares nothing", embedding=_vec(2))
    db.record("declares asserted", embedding=_vec(3),
              metadata={"confidence_basis": "asserted"})
    db.close()
    del db
    raw_sql_in_subprocess(path, "UPDATE memories SET confidence_basis = NULL")
    assert _column(path) == [None, None, None]


def _run_to_completion(db, batch):
    calls = 0
    while True:
        progress = db.maintain_confidence_basis_backfill(batch)
        calls += 1
        assert set(progress) == {"processed", "remaining", "complete"}
        if progress["complete"]:
            return calls
        assert calls < 10, progress


@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
def test_backfill_stamps_legacy_rows_from_their_metadata(tmp_path, encrypted):
    path = os.path.join(str(tmp_path), "legacy.db")
    open_kw = {"encryption_key": bytes(range(32))} if encrypted else {}
    _stage_legacy_store(path, **open_kw)

    db = YantrikDB(path, DIM, **open_kw)
    # batch=1 makes the resumable cursor take several calls.
    assert _run_to_completion(db, 1) > 1
    db.close()
    del db

    # The canonical form the write paths bind; a row that declares no basis
    # keeps NULL rather than being given one.
    assert _column(path) == ["observation", None, "asserted"]


def test_backfill_is_idempotent_and_defaults_its_batch(tmp_path):
    path = os.path.join(str(tmp_path), "again.db")
    _stage_legacy_store(path)
    db = YantrikDB(path, DIM)
    assert db.maintain_confidence_basis_backfill()["complete"] is True
    # A completed run clears its cursor, so a second run rescans. Only the
    # row that declares no basis is still NULL, so it is examined again and
    # left NULL; the stamped rows are not candidates.
    again = db.maintain_confidence_basis_backfill()
    assert again == {"processed": 1, "remaining": 0, "complete": True}
    db.close()
    del db
    assert _column(path) == ["observation", None, "asserted"]


def test_backfill_refuses_a_zero_batch(tmp_path):
    db = YantrikDB(os.path.join(str(tmp_path), "zero.db"), DIM)
    with pytest.raises(RuntimeError, match="batch must be >= 1"):
        db.maintain_confidence_basis_backfill(0)
    db.close()
