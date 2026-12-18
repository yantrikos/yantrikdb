"""Check whether a single eligible result below the vector pool is reachable.

Run with the compiled Python binding. Only synthetic data, no network or disk.
"""

import math
import random
import time

from yantrikdb import Backpressure, YantrikDB


def test_creation_window_before_global_candidate_cap():
    db = YantrikDB(":memory:", embedding_dim=8)
    rng = random.Random(449)
    query = [1.0] + [0.0] * 7
    t = 4102444800.0
    rid = db.record(
        "unique eligible result",
        importance=0.4,
        created_at=t,
        embedding=[0.3, math.sqrt(0.91)] + [0.0] * 6,
        metadata={
            "event_dates": ["2100-01-01"],
            "event_time_min": t,
            "event_time_max": t,
        },
    )

    def ids(**kwargs):
        return [
            h["rid"]
            for h in db.recall(
                query_embedding=query,
                top_k=3,
                skip_reinforce=True,
                expand_entities=False,
                **kwargs,
            )
        ]

    # Stronger, newer records fill the entire global vector pool. Keep
    # importance low so the cold-memory lane cannot rescue the target.
    window = dict(time_window=(t, t))
    event = dict(event_after=t - 1, event_before=t + 1)
    assert ids(**window) == [rid]
    for start in range(0, 10100, 100):
        batch = []
        for i in range(start, start + 100):
            v = [1.0] + [rng.uniform(-0.05, 0.05) for _ in range(7)]
            mag = math.sqrt(sum(x * x for x in v))
            batch.append(
                dict(
                    text=f"decoy {i}",
                    importance=0.4,
                    created_at=t + 86400,
                    embedding=[x / mag for x in v],
                )
            )
        deadline = time.monotonic() + 10
        while True:
            try:
                db.record_batch(batch)
                break
            except Backpressure:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)

    assert rid not in ids()
    assert ids(**window) == [rid]
    # The first historical pass is full of future rows. Its retry must
    # reach the same exact date path, even beyond the global vector cap.
    assert db.recall_as_of(t - 1, query_embedding=query, top_k=1) == []
    at_cutoff = db.recall_as_of(t, query_embedding=query, top_k=1)
    assert [h["rid"] for h in at_cutoff] == [rid]

    # A complete date-first search never hit the global candidate cap.
    # A wider window still uses the bounded global search.
    def limits(bounds):
        return db.recall_with_response(
            query_embedding=query, top_k=3, time_window=bounds,
            skip_reinforce=True, expand_entities=False,
        )["retrieval_limits"]

    counter = "recall_candidate_cap_bound_since_boot"
    before = db.stats()[counter]
    for bounds, count in [((t, t), 1), ((t + 5, t + 10), 0)]:
        exact = limits(bounds)
        assert not exact["cap_bound"], exact
        assert exact["requested_candidates"] == exact["fetch_k"] == count
        assert exact["index_len"] > exact["candidate_cap"]
    assert db.stats()[counter] == before
    broad = limits((t, t + 86400))
    assert broad["cap_bound"]
    assert broad["fetch_k"] == broad["candidate_cap"] == 10_000
    assert db.stats()[counter] == before + 1

    assert ids(**event) == [rid]
    assert ids(**window, **event) == [rid]
    assert not ids(time_window=(t + 5, t + 10))
    assert not ids(**window, domain="another")
    assert not ids(**window, memory_type="procedural")
    assert not ids(**window, source="system")
    assert not ids(**window, namespace="other")
    old = db.record("previous result", embedding=query, created_at=t, importance=0.4)
    db.link(rid, old, "supersedes")
    assert ids(**window) == [rid]
    assert set(ids(**window, include_superseded=True)) == {old, rid}
    other = db.record(
        "other partition", embedding=query, created_at=t, namespace="other", importance=0.4
    )
    assert ids(**window, namespace="other") == [other]
    assert set(ids(**window)) == {other, rid}
    assert db.forget(other)
    assert ids(**window) == [rid]
    assert db.forget(rid)
    assert rid not in ids(**window)
    assert db.forget(old)
    assert not ids(**window)
    # The head is orthogonal to the query. Only the repeated tail windows
    # outrank the distractor, and the parent must appear exactly once.
    class TruncatingEmbedder:
        def encode(self, text):
            v = [0.0] * 8
            for char in text[:200]:
                v[ord(char) % 8] += 1
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            return [x / norm for x in v]

    db.set_embedder(TruncatingEmbedder(), allow_unverified_embedder=True)
    assert db.detect_embedder_window()
    distractor = db.record("hhhaaaa", created_at=t, importance=0.4)
    parent = db.record("a" * 600 + "h" * 600, created_at=t, importance=0.4)
    assert db.stats()["chunk_vectors"] > 1
    assert ids(**window) == [parent, distractor]
    db.close()


def test_historical_read_does_not_change_followup_eligibility():
    db = YantrikDB(":memory:", embedding_dim=8)
    try:
        t = time.time() - 3600
        q = [1.0] + [0.0] * 7
        old = db.record("original plan", embedding=q, created_at=t)
        new = db.record("revised plan", embedding=q, created_at=t + 1)
        db.link(new, old, "supersedes")
        extra = db.record(
            "additional detail", embedding=[0.8, 0.6] + [0.0] * 6, created_at=t + 2,
        )
        past = db.recall_as_of(t, query_embedding=q, top_k=1)
        assert [h["rid"] for h in past] == [old]
        followup = db.recall_refine(
            original_query_embedding=q, refinement_embedding=q,
            original_rids=[new], top_k=1,
        )
        assert [h["rid"] for h in followup["results"]] == [extra]
    finally:
        db.close()


if __name__ == "__main__":
    test_creation_window_before_global_candidate_cap()
