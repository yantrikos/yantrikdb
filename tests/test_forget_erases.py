"""#467: `forget` removes the content of a memory, not only the memory from recall.

The engine's own tests go through every place text can be. These cover what the
binding adds, on a store file as a caller has it.
"""

import pathlib

import pytest

from yantrikdb import YantrikDB

WORD = "ZEBRAQUARTZ"


@pytest.fixture
def path(tmp_path):
    return tmp_path / "store.db"


def _record(db, text, **kw):
    return db.record(text, embedding=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], **kw)


def _in_file(path: pathlib.Path) -> bool:
    """The search index stores words in lower case and without the letters they
    share with the word before, so look for the end of the word too."""
    found = False
    for file in (path, path.with_name(path.name + "-wal")):
        if file.exists():
            data = file.read_bytes().lower()
            found |= WORD.lower().encode() in data or WORD.lower()[2:].encode() in data
    return found


def test_forget_erases_the_text(path):
    db = YantrikDB(str(path), 8)
    rid = _record(db, f"{WORD} is my locker word", metadata={"note": WORD})
    kept = _record(db, "something else")
    assert db.forget(rid) is True
    row = db.get(rid)
    assert (row["text"], row["consolidation_status"]) == ("", "tombstoned")
    assert not _in_file(path)
    assert db.get(kept)["text"] == "something else"
    assert db.forget(rid) is False
    stats = db.stats()
    assert stats["erased_memories"] == 1
    assert stats["tombstoned_with_text"] == 0
    assert stats["erase_scrub_pending"] is False
    assert stats["erase_wal_pending"] is False


def test_the_reason_stays_and_the_text_does_not(path):
    db = YantrikDB(str(path), 8)
    rid = _record(db, f"{WORD} is my locker word")
    assert db.forget_with_reason(rid, "saved by mistake") is True
    assert not _in_file(path)
    assert db.get(rid)["text"] == ""


@pytest.mark.parametrize("reason", [None, "out of date"])
def test_keeping_the_text(path, reason):
    db = YantrikDB(str(path), 8)
    rid = _record(db, f"{WORD} is my locker word")
    if reason is None:
        assert db.forget(rid, erase=False) is True
    else:
        assert db.forget_with_reason(rid, reason, erase=False) is True
    assert WORD in db.get(rid)["text"]
    assert db.stats()["tombstoned_with_text"] == 1
    # Asked for later: nothing newly forgotten, but the text goes.
    assert db.forget(rid) is False
    assert not _in_file(path)


def test_erase_is_keyword_only(path):
    """So that `forget(rid, False)` is an error and not a guess."""
    db = YantrikDB(str(path), 8)
    with pytest.raises(TypeError):
        db.forget("rid", False)


def test_a_store_that_joins_later_never_gets_the_text(path):
    a = YantrikDB(str(path), 8)
    rid = _record(a, f"{WORD} is my locker word")
    a.forget(rid)
    ops = a.extract_ops_page()["ops"]
    assert WORD not in str(ops)
    b = YantrikDB(":memory:", 8)
    b.apply_ops(ops)
    assert b.get(rid)["consolidation_status"] == "tombstoned"


def test_scrub_keeps_everything_else(path):
    db = YantrikDB(str(path), 8)
    rid = _record(db, "something else")
    assert db.scrub_erased() is None
    assert db.get(rid)["text"] == "something else"
    assert db.integrity_check() == "ok"
