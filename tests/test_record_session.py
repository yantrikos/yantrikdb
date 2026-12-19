"""Retry and conflict behavior for positioned transcript imports."""

import pytest

from yantrikdb import IdempotencyConflict, YantrikDB
from yantrikdb.episode import record_session


TURNS = [("A", "Same"), ("B", "Reply"), ("A", "Same")]
ARGS = dict(namespace="team", created_at=1000.25)


def test_retry_after_reopen_and_overlapping_chunks(tmp_path):
    path = str(tmp_path / "retry.db")
    db = YantrikDB.with_default(path)
    try:
        ids = record_session(db, "s", TURNS, **ARGS)
        assert len(set(ids)) == 3
    finally:
        db.close()
    db = YantrikDB.with_default(path)
    try:
        assert record_session(db, "s", TURNS[1:], start_index=1, **ARGS) == ids[1:]
        assert record_session(db, "s", TURNS[:1], **ARGS) == ids[:1]
        assert db.stats()["active_memories"] == 3
        assert record_session(db, "s2", TURNS[:1], **ARGS)[0] not in ids
        assert record_session(db, "s", TURNS[:1], namespace="other", created_at=1000.25)[0] not in ids
        db.forget(ids[1])
        assert record_session(db, "s", TURNS, **ARGS) == ids
        assert db.stats()["active_memories"] == 4
    finally:
        db.close()


@pytest.mark.parametrize("vectors", [None, [[1.] + [0.] * 7]])
def test_changed_message_or_timestamp_conflicts(vectors):
    db = YantrikDB.with_default(":memory:") if vectors is None else YantrikDB(":memory:", embedding_dim=8)
    try:
        kwargs = dict(ARGS, embeddings=vectors)
        ids = record_session(db, "s", TURNS[:1], **kwargs)
        assert record_session(db, "s", TURNS[:1], **kwargs) == ids
        with pytest.raises(IdempotencyConflict):
            record_session(db, "s", [("A", "Different")], **kwargs)
        with pytest.raises(IdempotencyConflict):
            record_session(db, "s", TURNS[:1], **dict(kwargs, created_at=1000.5))
        assert db.stats()["active_memories"] == 1
    finally:
        db.close()


def test_partial_retry_resumes_without_replaying_the_first_turn():
    db = YantrikDB.with_default(":memory:")
    try:
        class InterruptedWriter:
            first_id = None

            def record(self, **kwargs):
                if self.first_id is not None:
                    raise InterruptedError
                self.first_id = db.record(**kwargs)
                return self.first_id

        writer = InterruptedWriter()
        with pytest.raises(InterruptedError):
            record_session(writer, "s", TURNS, **ARGS)
        assert db.stats()["active_memories"] == 1
        ids = record_session(db, "s", TURNS, **ARGS)
        assert ids[0] == writer.first_id
        assert db.stats()["active_memories"] == 3
    finally:
        db.close()


def test_reusing_the_same_key_with_different_explicit_vectors_conflicts():
    db = YantrikDB(":memory:", embedding_dim=8)
    try:
        record_session(db, "s", TURNS[:1], embeddings=[[1.] + [0.] * 7], **ARGS)
        with pytest.raises(IdempotencyConflict):
            record_session(db, "s", TURNS[:1], embeddings=[[0., 1.] + [0.] * 6], **ARGS)
        assert db.stats()["active_memories"] == 1
    finally:
        db.close()


def test_invalid_inputs_fail_before_writing():
    assert record_session(object(), "s", [], **ARGS) == []
    with pytest.raises(ValueError):
        record_session(object(), "s", TURNS, embeddings=[[1.]], **ARGS)
    with pytest.raises(ValueError):
        record_session(object(), "s", [*TURNS, ("B", "")], **ARGS)
