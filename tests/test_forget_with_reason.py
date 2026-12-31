"""Binding tests for YantrikDB.forget_with_reason.

The core `forget_reason` tests exercise the Rust API; these pin the
Python binding itself: the True/False contract, the blank-reason
error, and the reason actually landing in `memories.tombstone_reason`
on disk. The on-disk read goes through a subprocess helper (see
tests/store_sql.py): the engine links its own SQLite, so the test
process must never open the store file with sqlite3 itself.
"""

import pytest

from tests.store_sql import query_in_subprocess
from yantrikdb import YantrikDB


def test_forget_with_reason_binding_contract(tmp_path):
    path = str(tmp_path / "forget_reason.db")
    db = YantrikDB.with_default(path)
    rid = db.record_text("forget me, with a reason")
    keep = db.record_text("keep me active")

    # First forget tombstones and reports True; the second is a no-op
    # and keeps the first reason.
    assert db.forget_with_reason(rid, "user_request") is True
    assert db.forget_with_reason(rid, "consolidation") is False
    # A missing rid is False, not an error.
    assert db.forget_with_reason("no-such-rid", "user_request") is False
    # A blank reason raises and leaves the record active.
    with pytest.raises(RuntimeError):
        db.forget_with_reason(keep, "   ")
    assert db.get(keep)["consolidation_status"] == "active"

    db.close()

    rows = query_in_subprocess(
        path,
        "SELECT tombstone_reason FROM memories WHERE rid = ?",
        [rid],
    )
    assert rows == [["user_request"]]
