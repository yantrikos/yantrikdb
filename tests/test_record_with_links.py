"""Regression for #423: rejected links must not leave a second fact head."""

import pytest

yantrikdb = pytest.importorskip("yantrikdb")


def test_supersede_conflict_survives_reopen_without_orphan(tmp_path):
    path = str(tmp_path / "store.db")
    db = yantrikdb.YantrikDB(path, embedding_dim=4)
    key = "demo.reply"
    meta = {"fact_key": key}
    original = db.record("original", metadata=meta, embedding=[1., 0., 0., 0.])
    links = [{"target_rid": original, "link_type": "supersedes"}]
    accepted = db.record_with_links(
        "accepted", links, metadata=meta, embedding=[0., 1., 0., 0.]
    )
    with pytest.raises(RuntimeError, match="supersede conflict"):
        db.record_with_links(
            "rejected", links, metadata=meta, embedding=[0., 0., 1., 0.]
        )
    assert db.fact_key_heads(key) == [accepted]
    db.close()

    reopened = yantrikdb.YantrikDB(path, embedding_dim=4)
    assert reopened.fact_key_heads(key) == [accepted]
    reopened.close()
