"""End-to-end and filter forwarding checks for conversational evidence."""

import time

import pytest

from yantrikdb import YantrikDB
from yantrikdb.episode import recall_episode, session_records


class RecordedSearch:
    def __init__(self):
        self.calls = []
        self.rows = []

    def embed(self, text):
        return [1.0]

    def recall(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return self.rows[:40]
        return [r for r in self.rows[40:] if r["created_at"] == kwargs["time_window"][0]]


def fixture():
    db = RecordedSearch()
    records = session_records("plan", [("Rin", "Which room will Maya exhibit in?"),
                                       ("Maya", "I chose Hall C.")],
                              namespace="team", created_at=2.0)
    middle = session_records("other", [("Rin", "Saturday packing list and transport costs")] * 39,
                             namespace="team", created_at=3.0)
    db.rows = [dict(r, rid=str(i), current_status="active") for i, r in
               enumerate([records[0], *middle, records[1]])]
    return db


def search(db, **kwargs):
    return recall_episode(db, "Where will Maya exhibit?", namespace="team", count_tokens=len,
                          time_window=(1., 5.), domain="art", memory_type="episodic",
                          source="user", certainty_min=0.6, event_after=1., event_before=6.,
                          **kwargs)


def test_expansion_recovers_implicit_reply_within_all_filters():
    pytest.importorskip("nltk")
    db = fixture()
    hits = search(db, search_session_times=True)
    assert hits[:3] == db.rows[:3]
    assert db.rows[-1] in hits
    assert sum(len(h["text"]) for h in hits) <= sum(len(h["text"]) for h in db.rows[:8])
    assert [k["time_window"] for k in db.calls] == [(1., 5.), (2., 2.), (3., 3.)]
    for call in db.calls:
        assert call["skip_reinforce"] and not call["expand_entities"]
        assert call["namespace"] == "team" and call["domain"] == "art"
        assert call["memory_type"] == "episodic" and call["source"] == "user"
        assert call["certainty_min"] == 0.6
        assert (call["event_after"], call["event_before"]) == (1., 6.)
    db = fixture()
    assert db.rows[-1] not in search(db)
    assert len(db.calls) == 1
    db = fixture()
    assert db.rows[-1] not in search(db, use_context=False, search_session_times=True)


@pytest.mark.parametrize("change", ["duplicate", "gap", "same_author", "superseded", "session"])
def test_bad_pair_cannot_supply_a_reply(change):
    pytest.importorskip("nltk")
    db = fixture()
    row = db.rows[-1]
    if change == "duplicate":
        db.rows.append(dict(row, rid="duplicate"))
    elif change == "gap":
        row["metadata"]["turn_index"] = 2
    elif change == "same_author":
        row["metadata"]["speaker"] = "Rin"
    elif change == "session":
        row["metadata"]["session_id"] = "unrelated"
    else:
        row["current_status"] = "superseded"
    assert search(db, search_session_times=True) == db.rows[:8]


def test_probe_can_reveal_a_duplicate_of_a_base_position():
    pytest.importorskip("nltk")
    db = fixture()
    db.rows[39] = dict(db.rows[-1], rid="base-reply")
    # Both replies occupy the same position. Removing one from the
    # expansion pool cannot restore the other as an unambiguous pair.
    assert search(db, search_session_times=True) == db.rows[:8]


@pytest.mark.parametrize(("limit", "start"), [(6, 1), (3, 2), (1, 3), (None, 0)])
def test_text_limit_skips_an_oversized_early_turn_without_clipping(limit, start):
    db = fixture()
    db.rows = db.rows[:3]
    for row, text in zip(db.rows, ["too long", "tiny", "ok"]):
        row["text"] = text
    assert search(db, max_text_tokens=limit) == db.rows[start:]


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_budget_never_searches(limit):
    db = fixture()
    with pytest.raises(ValueError, match="max_text_tokens"):
        search(db, max_text_tokens=limit)
    assert not db.calls


@pytest.mark.parametrize("bad", [None, {}, {"speaker": "  "}, {"speaker": 42}])
def test_ordinary_note_cannot_disable_an_unrelated_conversation(bad):
    pytest.importorskip("nltk")
    db = fixture()
    db.rows[7]["metadata"] = bad
    hits = search(db, search_session_times=True)
    assert hits[7] is db.rows[7]
    assert db.rows[-1] in hits
    assert hits[:3] == db.rows[:3]


def test_unlabelled_text_cannot_impersonate_an_author():
    pytest.importorskip("nltk")
    db = fixture()
    db.rows[39].update(text="Maya: I chose an exhibit.", metadata={})
    hits = search(db, search_session_times=True)
    assert db.rows[-1] in hits
    assert db.rows[39] not in hits


def test_no_extra_probes_when_all_flexible_slots_are_notes():
    db = fixture()
    for row in db.rows[3:8]:
        row["metadata"] = {}
    assert search(db, search_session_times=True) == db.rows[:8]
    assert len(db.calls) == 1


def test_exact_timestamp_is_not_searched_twice():
    pytest.importorskip("nltk")
    db = fixture()
    for row in db.rows:
        row["created_at"] = 2.
    recall_episode(db, "Which exhibit?", namespace="team", count_tokens=len,
                   time_window=(2., 2.), search_session_times=True)
    assert len(db.calls) == 1


def test_reject_scope_violation_before_scoring():
    db = fixture()
    db.rows[-1]["namespace"] = "private"
    with pytest.raises(ValueError, match="scope"):
        search(db, search_session_times=True)


def test_chunked_import_and_current_only_reads():
    db = YantrikDB.with_default(":memory:")
    try:
        now = time.time()
        rows = session_records("trip", [("Rin", "Where are we going?"), ("Maya", "Hotel A")],
                               created_at=now, namespace="team")
        rows += session_records("trip", [("Maya", "Hotel B")], start_index=2,
                                created_at=now, namespace="team")
        assert [r["metadata"]["turn_index"] for r in rows] == [0, 1, 2]
        cue, old, new = db.record_batch(rows)
        db.record("Hotel C", namespace="private")
        db.link(new, old, "supersedes")

        def ids():
            return {h["rid"] for h in recall_episode(db, "Which hotel?", count_tokens=len,
                                                     namespace="team", search_session_times=True)}

        assert ids() == {cue, new}
        db.set_status_read_policy(False)
        assert ids() == {cue, new}
        db.forget(old)
        db.forget(new)
        assert ids() == {cue}
    finally:
        db.close()
