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


def test_unlabelled_timestamps_cannot_crowd_out_a_real_exchange():
    pytest.importorskip("nltk")
    db = fixture()
    for i, stamp in enumerate((4., 5.)):
        note = dict(db.rows[1], metadata=dict(session_id=f"notes-{i}", turn_index=0),
                    rid=f"note-{i}", created_at=stamp)
        db.rows.insert(0, note)
    hits = search(db, search_session_times=True)
    assert hits[:3] == db.rows[:3]
    assert db.rows[-1] in hits
    assert [k["time_window"] for k in db.calls] == [(1., 5.), (2., 2.), (3., 3.)]


def test_keep_timestamp_priority_if_a_later_seed_can_use_it():
    pytest.importorskip("nltk")
    db = fixture()
    db.rows[0], db.rows[3] = db.rows[3], db.rows[0]
    db.rows[0].update(created_at=2., metadata=dict(session_id="notes", turn_index=0))
    db.rows[2].update(created_at=4.)
    search(db, search_session_times=True)
    assert [k["time_window"] for k in db.calls] == [(1., 5.), (2., 2.), (3., 3.)]


def test_no_probes_when_only_notes_have_positions():
    pytest.importorskip("nltk")
    db = fixture()
    for i, row in enumerate(db.rows[:40]):
        if i < 3:
            row["metadata"].pop("speaker")
        else:
            row["metadata"] = {"speaker": "Maya"}
    search(db, search_session_times=True)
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


def test_dated_notes_and_distant_reply_in_native_store():
    pytest.importorskip("nltk")
    db = YantrikDB(":memory:", embedding_dim=8)
    try:
        class FixedEmbedder:
            def encode(self, text):
                return [1.] + [0.] * 7

        db.set_embedder(FixedEmbedder(), allow_unverified_embedder=True)
        now = time.time()
        q = "Where is the exhibit?"
        notes = [dict(text=f"{q} Note {n}", namespace="team", created_at=now - n,
                      metadata=dict(session_id=f"notes-{n}", turn_index=0),
                      embedding=[1.] + [0.] * 7) for n in (1, 2)]
        question, reply = session_records("trip", [("Rin", "Which exhibit?"), ("Maya", "Hall C.")],
                                          namespace="team", created_at=now - 3)
        question["embedding"] = [0.8, 0.6] + [0.] * 6
        reply["embedding"] = [0., 1.] + [0.] * 6
        others = session_records("other", [("Rin", f"Packing supplies and stock number {i}")
                                            for i in range(45)],
                                 namespace="team", created_at=now - 4)
        for row in others:
            row["embedding"] = [0.6, 0.8] + [0.] * 6
        ids = db.record_batch([*notes, question, *others, reply])
        base = db.recall(query=q, query_embedding=db.embed(q), namespace="team", top_k=40,
                         skip_reinforce=True, expand_entities=False, time_window=(0., now))
        assert {r["rid"] for r in base[:2]} == set(ids[:2])
        assert ids[2] in {r["rid"] for r in base}
        assert ids[-1] not in {r["rid"] for r in base}
        result = recall_episode(db, q, namespace="team", count_tokens=len,
                                time_window=(0., now), search_session_times=True)
        assert {r["rid"] for r in result[:2]} == set(ids[:2])
        assert ids[-1] in {r["rid"] for r in result}
    finally:
        db.close()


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


def extension_fixture():
    db = RecordedSearch()
    messages = [("Maya", "Booked exhibit " + str(i)) for i in range(16)]
    records = session_records("show", messages, namespace="team", created_at=2.)
    db.rows = [dict(r, rid=str(i), current_status="active") for i, r in enumerate(records)]
    return db


def test_extended_adds_only_whole_labelled_current_hits_after_original():
    pytest.importorskip("nltk")
    db = extension_fixture()
    db.rows[8]["metadata"] = {}
    db.rows[9]["current_status"] = "superseded"
    db.rows[10]["superseded_by"] = "later"
    db.rows[11]["text"] = "Maya: exhibit " + "x" * 256
    db.rows[12]["text"] = "Maya: exhibit " + "x" * 210
    db.rows[13]["text"] = "Maya: exhibit " + "x" * 210
    db.rows[14]["text"] = "Maya: exhibit " + "x" * 90
    original = search(db)
    db.calls.clear()
    extended = search(db, extended=True)
    assert len(db.calls) == 1 and db.calls[0]["skip_reinforce"]
    assert extended[:8] == original == db.rows[:8]
    assert [r["rid"] for r in extended[8:]] == ["12", "13", "15"]
    assert sum(len(r["text"]) for r in extended[8:]) <= 512


def test_extended_preserves_order_under_total_limits():
    pytest.importorskip("nltk")
    for limit in (1, 38, 170, 205, 512):
        db = extension_fixture()
        before = search(db, max_text_tokens=limit)
        db.calls.clear()
        after = search(db, extended=True, max_text_tokens=limit)
        assert after[:len(before)] == before
        assert len(after) <= 12 and len({r["rid"] for r in after}) == len(after)
        assert sum(len(r["text"]) for r in after) <= limit
    assert len(after) == 12


def test_extended_alternates_topic_and_original_speaker_order():
    pytest.importorskip("nltk")
    db = extension_fixture()
    db.rows[8]["metadata"]["speaker"] = "Rin"
    db.rows[8]["text"] = "Rin: Inventory counts"
    db.rows[9]["text"] = "Maya: I got the hall"
    result = search(db, extended=True)
    assert [r["rid"] for r in result[8:]] == ["10", "9", "11", "12"]


@pytest.mark.parametrize("value", [1, "false", None])
def test_extended_requires_explicit_boolean(value):
    db = fixture()
    with pytest.raises(ValueError, match="extended"):
        search(db, extended=value)
    assert not db.calls


def test_keep_cap_prevents_larger_budget_from_displacing_a_reply():
    db = fixture()
    db.rows = db.rows[:4]
    for row, text in zip(db.rows, ["first", "a longer turn", "yes", "here"]):
        row["text"] = text
    before = search(db, max_text_tokens=12)
    assert before == [db.rows[i] for i in (0, 2, 3)]
    db.calls.clear()
    ordinary = search(db, max_text_tokens=18)
    assert ordinary == db.rows[:2]
    db.calls.clear()
    assert search(db, max_text_tokens=18, keep_text_tokens=12) == before
    assert len(db.calls) == 1
    db.calls.clear()
    assert search(db, max_text_tokens=25, keep_text_tokens=12) == before + [db.rows[1]]
    assert len(db.calls) == 1


@pytest.mark.parametrize("cap,keep", [(None, 3), (4, 5), (4, True), (4, 0), (4, -1), (4, 2.)])
def test_invalid_keep_cap_never_searches(cap, keep):
    db = fixture()
    with pytest.raises(ValueError, match="keep_text_tokens"):
        search(db, max_text_tokens=cap, keep_text_tokens=keep)
    assert not db.calls


def test_keep_cap_reuses_counts_and_preserves_the_full_smaller_selection():
    from itertools import product
    from yantrikdb.episode import _pack_turns

    for lengths in product((0, 1, 3, 5), repeat=4):
        rows = [dict(text=i) for i in range(4)]
        for keep in range(1, 8):
            base = _pack_turns(rows, lengths.__getitem__, keep)
            for cap in (keep, keep + 1, keep + 6):
                counted = []

                def count(i):
                    counted.append(i)
                    return lengths[i]

                result = _pack_turns(rows, count, cap, keep=keep)
                assert counted == list(range(4))
                assert result[:len(base)] == base
                assert len({r["text"] for r in result}) == len(result)
                assert sum(lengths[r["text"]] for r in result) <= cap
                if cap == keep:
                    assert result == base


def test_keep_cap_works_with_session_probes_and_extended_selection():
    pytest.importorskip("nltk")
    db = fixture()
    before = search(db, search_session_times=True, extended=True, max_text_tokens=120)
    calls = db.calls.copy()
    db.calls.clear()
    wider = search(db, search_session_times=True, extended=True, max_text_tokens=180,
                   keep_text_tokens=120)
    assert wider[:len(before)] == before
    assert sum(len(r["text"]) for r in wider) <= 180
    assert db.calls == calls


def test_adaptive_threshold_counts_already_visible_top_match_and_skips_long_turns():
    from yantrikdb.episode import _adaptive_turns

    scores = [10., 3., 9., 8., 8., 7.99, 11., 8.]
    allowed = [True] * 8
    allowed[6] = False
    # The leading score sets the threshold even though it is already visible.
    # Two equal scores retain their original order. The 9-point turn cannot fit.
    lengths = [4, 6, 30, 2, 3, 1, 1, 0]
    assert _adaptive_turns([0, 1], scores, allowed, lengths, 10, 20) == [0, 1, 3, 4]
    assert _adaptive_turns([0, 1], scores, allowed, lengths, 10, 12) == [0, 1, 3]
    assert _adaptive_turns([0, 1], scores, [False] * 8, lengths, 10, 20) == [0, 1]


def test_adaptive_packs_only_relevant_labelled_turns_and_preserves_original_prefix():
    pytest.importorskip("nltk")
    db = extension_fixture()
    db.rows = db.rows[:4]
    for row, text in zip(db.rows, ["Maya: exhibit", "Maya: exhibit B", "Maya: exhibit C", "Maya: books"]):
        row["text"] = text
    db.rows[2]["metadata"] = {}
    assert search(db, max_text_tokens=13) == [db.rows[0]]
    db.calls.clear()
    assert search(db, adaptive=True, keep_text_tokens=13, max_text_tokens=65) == db.rows[:2]
    assert len(db.calls) == 1
    db.calls.clear()
    assert search(db, adaptive=True, max_text_tokens=10) == []
    assert len(db.calls) == 1


def test_adaptive_matches_session_prefix_does_not_expand_weak_evidence_or_add_reads():
    pytest.importorskip("nltk")
    db = fixture()
    opts = dict(search_session_times=True)
    prior = search(db, max_text_tokens=240, **opts)
    calls = db.calls.copy()
    db.calls.clear()
    result = search(db, adaptive=True, **opts)
    assert result[:len(prior)] == prior
    assert len(result) <= 8 and sum(len(row["text"]) for row in result) <= 304
    assert db.calls == calls
    db = extension_fixture()
    for row in db.rows:
        row["text"] = "Maya: A completely unrelated packing list."
    prior = search(db, max_text_tokens=240)
    db.calls.clear()
    assert search(db, adaptive=True) == prior


@pytest.mark.parametrize("options", [{"adaptive": 1}, {"adaptive": "true"},
                                     {"adaptive": "true", "extended": True}])
def test_adaptive_rejects_ambiguous_requests_before_search(options):
    db = fixture()
    with pytest.raises(ValueError, match="adaptive"):
        search(db, **options)
    assert not db.calls


def test_combined_preserves_eight_then_fills_by_topic_within_same_cap():
    pytest.importorskip("nltk")
    db = extension_fixture()
    prior = search(db, adaptive=True)
    db.calls.clear()
    db.rows[8]["metadata"] = {}
    db.rows[9]["text"] = "Maya: A packing list"
    db.rows[10]["text"] = "Maya: exhibit" + " " * 260
    result = search(db, adaptive=True, extended=True)
    assert len(db.calls) == 1
    assert result[:8] == prior
    assert result[8:] == db.rows[11:15]
    assert sum(len(r["text"]) for r in result) <= 304


def test_combined_skips_oversize_turns_and_preserves_short_prefix():
    from yantrikdb.episode import _adaptive_turns

    sizes = [30, 40, 12, 9, 8, 7, 6, 257]
    scores = [10., 6., 7., 5., 4., 3., 2., 7.5]
    allowed = [True, True, True, True, False, True, True, True]
    assert _adaptive_turns([0, 1], scores, allowed, sizes, 30, 51) == [0]
    assert _adaptive_turns([0, 1], scores, allowed, sizes, 30, 51, extended=True) == [0, 2, 3]
    assert _adaptive_turns([0, 1], scores, allowed, sizes, 30, 600, extended=True) == [0, 2, 1, 3, 5]


def test_combined_uses_the_same_session_reads_and_does_not_add_unmatched_notes():
    pytest.importorskip("nltk")
    db = fixture()
    baseline = search(db, search_session_times=True, adaptive=True)
    calls = db.calls.copy()
    db.calls.clear()
    result = search(db, search_session_times=True, adaptive=True, extended=True)
    assert db.calls == calls
    assert result == baseline
