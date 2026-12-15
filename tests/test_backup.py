"""#439 native online backup binding contract."""
from __future__ import annotations

import os

import pytest

from yantrikdb import YantrikDB

DIM = 8


def test_backup_python_contract(tmp_path):
    db = YantrikDB(str(tmp_path / "live.db"), DIM)
    try:
        db.record("backup fact", embedding=[1.0] + [0.0] * (DIM - 1))
        dest = tmp_path / "snap.db"
        report = db.backup(str(dest))
        assert report["integrity"] == "ok"
        assert report["sqlite_version"]
        assert report["schema_version"] > 0
        assert report["embedder_dim"] == DIM
        assert report["path"] == str(dest)
        assert report["bytes"] > 0
        assert dest.exists()
        assert not os.path.exists(str(dest) + "-wal")
        assert not os.path.exists(str(dest) + "-shm")
        with pytest.raises(Exception, match="already exists|BackupDestinationExists"):
            db.backup(str(dest))
    finally:
        db.close()


def test_backup_snapshot_opens_independently(tmp_path):
    live = tmp_path / "live.db"
    dest = tmp_path / "snap.db"
    db = YantrikDB(str(live), DIM)
    try:
        db.record("wal-only fact for backup", embedding=[1.0] + [0.0] * (DIM - 1))
        db.backup(str(dest))
    finally:
        db.close()
    snap = YantrikDB(str(dest), DIM)
    try:
        assert snap.integrity_check() == "ok"
        hits = snap.recall(query_embedding=[1.0] + [0.0] * (DIM - 1), top_k=5)
        assert any("wal-only fact" in h["text"] for h in hits)
    finally:
        snap.close()
