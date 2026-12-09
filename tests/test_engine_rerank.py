"""The opt-in rerank stage through the Python binding.

`set_reranker(obj)` attaches any object with `score(query, docs) ->
list[float]`; `recall(..., rerank=True)` and `recall_with_response(...,
rerank=True)` then let it reorder the engine's candidate pool. The engine
calls the object inside a detached call, re-attaching to the GIL, with no
engine lock held, so these tests also cover threads and re-entry.
"""

import threading

import pytest

from yantrikdb import YantrikDB

DIM = 64  # bundled dimension: the native embedder auto-attaches, no network

TEXTS = [
    "the deploy runbook lives in the ops wiki",
    "lunch on friday was noodles",
    "TARGET the answer is forty two",
    "backups rotate every seven days",
    "the cat sleeps on the keyboard",
    "release notes go out with every tag",
]
QUERY = "where does the deploy runbook live"


class FakeReranker:
    """Scores TARGET docs high, the rest by reverse position."""

    name = "fake"

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def score(self, query, docs):
        with self.lock:
            self.calls += 1
        return [9.0 if "TARGET" in d else -float(i) for i, d in enumerate(docs)]


def _db(tmp_path):
    db = YantrikDB(str(tmp_path / "rr.db"), embedding_dim=DIM)
    for t in TEXTS:
        db.record(t)
    return db


def _target_first(results):
    return "TARGET" in results[0]["text"]


def test_rerank_reorders_and_annotates(tmp_path):
    db = _db(tmp_path)
    rr = FakeReranker()
    db.set_reranker(rr)
    assert db.has_reranker()
    probe_calls = rr.calls  # set_reranker probes once

    results = db.recall(query=QUERY, top_k=3, rerank=True, skip_reinforce=True)
    assert len(results) == 3
    assert _target_first(results)
    assert rr.calls == probe_calls + 1
    for r in results:
        assert "rerank_score" in r and "pre_rerank_rank" in r
    assert results[0]["rerank_score"] == 9.0
    assert any(w.startswith("reranked by fake") for w in results[0]["why_retrieved"])


def test_plain_recall_is_unchanged(tmp_path):
    db = _db(tmp_path)
    before = db.recall(query=QUERY, top_k=3, skip_reinforce=True)
    rr = FakeReranker()
    db.set_reranker(rr)
    calls = rr.calls
    after = db.recall(query=QUERY, top_k=3, skip_reinforce=True)
    assert [r["rid"] for r in before] == [r["rid"] for r in after]
    assert all("rerank_score" not in r for r in after)
    assert rr.calls == calls, "plain recall must not call the reranker"


def test_response_carries_the_report(tmp_path):
    db = _db(tmp_path)
    db.set_reranker(FakeReranker())
    resp = db.recall_with_response(query=QUERY, top_k=3, rerank=True, skip_reinforce=True)
    rep = resp["rerank"]
    assert rep["applied"] is True
    assert rep["model"] == "fake"
    assert rep["model_fingerprint"] is None
    assert rep["fallback"] is None
    assert rep["pool_ms"] >= 0 and rep["ms"] >= 0
    assert rep["scored"] == len(TEXTS)
    assert [h["rid"] for h in rep["hits"]] == [r["rid"] for r in resp["results"]]
    assert "TARGET" in resp["results"][0]["text"]
    assert resp["results"][0]["rerank_score"] == 9.0

    plain = db.recall_with_response(query=QUERY, top_k=3, skip_reinforce=True)
    assert "rerank" not in plain


def test_misuse_is_refused(tmp_path):
    db = _db(tmp_path)
    with pytest.raises(ValueError, match="no reranker is attached"):
        db.recall(query=QUERY, rerank=True)
    with pytest.raises(ValueError, match="no reranker is attached"):
        db.recall_with_response(query=QUERY, rerank=True)
    db.set_reranker(FakeReranker())
    with pytest.raises(ValueError, match="min_score_ratio"):
        db.recall(query=QUERY, rerank=True, min_score_ratio=0.5)
    emb = db.embed(QUERY) if hasattr(db, "embed") else [0.1] * DIM
    with pytest.raises(ValueError, match="needs query text"):
        db.recall(query_embedding=emb, rerank=True)
    with pytest.raises(ValueError, match="needs query text"):
        db.recall_with_response(query_embedding=emb, rerank=True)


class NoScore:
    pass


class WrongCount:
    def score(self, query, docs):
        return [1.0]


class NotNumbers:
    def score(self, query, docs):
        return "nope"


class NaNScores:
    def score(self, query, docs):
        return [float("nan")] * len(docs)


@pytest.mark.parametrize("bad", [NoScore(), WrongCount(), NotNumbers(), NaNScores(), "a string"])
def test_set_reranker_validates(tmp_path, bad):
    db = _db(tmp_path)
    with pytest.raises(TypeError):
        db.set_reranker(bad)
    assert not db.has_reranker()


def test_detach_and_name_fallback(tmp_path):
    db = _db(tmp_path)

    class Unnamed:
        def score(self, query, docs):
            return [0.0] * len(docs)

    db.set_reranker(Unnamed())
    resp = db.recall_with_response(query=QUERY, top_k=2, rerank=True, skip_reinforce=True)
    assert resp["rerank"]["model"] == "Unnamed"
    db.set_reranker(None)
    assert not db.has_reranker()
    with pytest.raises(ValueError):
        db.recall(query=QUERY, rerank=True)


def test_a_failing_reranker_falls_back_not_fails(tmp_path):
    db = _db(tmp_path)

    class BreaksLater:
        name = "flaky"
        armed = False

        def score(self, query, docs):
            if self.armed:
                raise RuntimeError("model went away")
            return [0.0] * len(docs)

    rr = BreaksLater()
    db.set_reranker(rr)
    rr.armed = True
    plain = db.recall(query=QUERY, top_k=3, skip_reinforce=True)
    resp = db.recall_with_response(query=QUERY, top_k=3, rerank=True, skip_reinforce=True)
    rep = resp["rerank"]
    assert rep["applied"] is False
    assert "model went away" in rep["fallback"]
    assert len(resp["results"]) == 3
    assert all(h["rerank_score"] is None for h in rep["hits"])
    assert any(c.startswith("Rerank fell back") for c in resp["certainty_reasons"])
    results = db.recall(query=QUERY, top_k=3, rerank=True, skip_reinforce=True)
    # A fallback is exactly plain recall.
    assert [r["rid"] for r in results] == [r["rid"] for r in plain]
    assert all(r["rerank_score"] is None for r in results)
    assert all(
        any(w.startswith("rerank fallback") for w in r["why_retrieved"]) for r in results
    )


def test_reranker_may_call_back_into_the_store(tmp_path):
    db = _db(tmp_path)

    class Reentrant:
        name = "reentrant"

        def score(self, query, docs):
            db.recall(query=query, top_k=2, skip_reinforce=True)
            db.stats()
            return [9.0 if "TARGET" in d else 0.0 for d in docs]

    db.set_reranker(Reentrant())
    out = {}

    def run():
        out["r"] = db.recall(query=QUERY, top_k=3, rerank=True)

    t = threading.Thread(target=run)
    t.start()
    t.join(timeout=60)
    assert not t.is_alive(), "reranked recall deadlocked with a re-entrant reranker"
    assert _target_first(out["r"])


def test_concurrent_reranked_recalls(tmp_path):
    db = _db(tmp_path)
    rr = FakeReranker()
    db.set_reranker(rr)
    calls0 = rr.calls
    errors = []

    def worker():
        try:
            for _ in range(5):
                res = db.recall(query=QUERY, top_k=3, rerank=True)
                assert _target_first(res)
        except Exception as e:  # noqa: BLE001 - surfaced below
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not any(t.is_alive() for t in threads)
    assert not errors, errors
    assert rr.calls == calls0 + 40


def test_side_effects_only_on_returned_records(tmp_path):
    db = _db(tmp_path)
    db.set_reranker(FakeReranker())
    rids = {r["rid"] for r in db.recall(query=QUERY, top_k=len(TEXTS), skip_reinforce=True)}
    before = {rid: db.get(rid)["access_count"] for rid in rids}
    got = {r["rid"] for r in db.recall(query=QUERY, top_k=2, rerank=True)}
    for rid in rids:
        expected = before[rid] + (1 if rid in got else 0)
        assert db.get(rid)["access_count"] == expected, rid


def test_close_releases_the_reranker(tmp_path):
    import gc
    import weakref

    db = _db(tmp_path)
    rr = FakeReranker()
    ref = weakref.ref(rr)
    db.set_reranker(rr)
    del rr
    db.close()
    gc.collect()
    assert ref() is None, "close() must drop the reranker (it holds a model)"


def test_closed_store_refuses_set_reranker(tmp_path):
    db = _db(tmp_path)
    db.close()
    with pytest.raises(RuntimeError):
        db.set_reranker(FakeReranker())
