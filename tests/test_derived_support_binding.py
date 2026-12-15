"""#88 public Python binding: typed row dicts and the consolidation path."""
from __future__ import annotations

import math

from yantrikdb import YantrikDB
from yantrikdb.consolidate import consolidate_cluster

DIM = 8


def _vec(seed: float) -> list[float]:
    raw = [math.sin(seed * (i + 1) * 1.7) + math.cos(seed * (i + 2) * 0.3) for i in range(DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def test_derived_support_binding_returns_row_dicts(tmp_path):
    db = YantrikDB(str(tmp_path / "derived.db"), DIM)
    try:
        a = db.record("alpha support fact", embedding=_vec(1.0))
        b = db.record("beta support fact", embedding=_vec(2.0))
        consolidate_cluster(db, [a, b], "combined summary", embedding=_vec(3.0))
        assert db.forget(a) is True
        rows = db.derived_support(a)
        assert isinstance(rows, list) and rows
        assert set(rows[0]) == {"class", "derived_id", "support_total", "support_surviving"}
        cons = [r for r in rows if r["class"] == "consolidation"]
        assert len(cons) == 1
        assert cons[0]["support_total"] == 2
        assert cons[0]["support_surviving"] == 1
    finally:
        db.close()
