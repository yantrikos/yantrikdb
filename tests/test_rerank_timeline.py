"""The rerank stage's timeline rule through the Python binding.

A reranked query that asks for the current state ("now", "latest",
"currently", ...) gets its first five results newest first; the report says
so. `YANTRIKDB_RERANK_TIMELINE=off` turns the rule off. The tuning is read
once per process, so that switch is tested in a child process.
"""

import os
import subprocess
import sys
import textwrap
import time

from yantrikdb import YantrikDB

DIM = 64  # bundled dimension: the native embedder auto-attaches, no network
DAY = 86_400.0

# Oldest first, and a reranker that prefers them in this order, so the
# reranker's head is oldest first and the rule has work to do.
TEXTS = [
    "the deploy model is alpha",
    "the deploy model is beta",
    "the deploy model is gamma",
    "the deploy model is delta",
]


class ByListOrder:
    """Scores each document by its position in TEXTS: first is best."""

    name = "by-list-order"

    def score(self, query, docs):
        return [10.0 - TEXTS.index(d) if d in TEXTS else -10.0 for d in docs]


def _db(path):
    db = YantrikDB(str(path), embedding_dim=DIM)
    now = time.time()
    for i, t in enumerate(TEXTS):
        db.record(t, created_at=now - (len(TEXTS) - i) * 10 * DAY)
    db.set_reranker(ByListOrder())
    return db


def _texts(results):
    return [r["text"] for r in results]


def test_a_current_state_query_gets_the_newest_first(tmp_path):
    db = _db(tmp_path / "t.db")
    q = "which deploy model do we use now"
    results = db.recall(query=q, top_k=4, rerank=True, skip_reinforce=True)
    assert _texts(results) == list(reversed(TEXTS))
    assert all(
        any(w.startswith("timeline:") for w in r["why_retrieved"]) for r in results
    )

    resp = db.recall_with_response(query=q, top_k=4, rerank=True, skip_reinforce=True)
    assert _texts(resp["results"]) == list(reversed(TEXTS))
    assert resp["rerank"]["timeline"] == {"trigger": "now", "window": 4, "moved": 4}
    assert any("newest first" in c for c in resp["certainty_reasons"])


def test_other_queries_keep_the_reranker_order(tmp_path):
    db = _db(tmp_path / "t.db")
    q = "which deploy model do we use"
    resp = db.recall_with_response(query=q, top_k=4, rerank=True, skip_reinforce=True)
    assert _texts(resp["results"]) == TEXTS
    assert resp["rerank"]["timeline"] is None
    # A presentation order skips the rule too.
    by_cert = db.recall(
        query=q + " now", top_k=4, rerank=True, skip_reinforce=True, order="certainty"
    )
    assert all(
        not any(w.startswith("timeline:") for w in r["why_retrieved"]) for r in by_cert
    )


def test_the_env_switch_turns_it_off(tmp_path):
    script = textwrap.dedent(
        f"""
        import json, sys
        sys.path.insert(0, {os.path.dirname(__file__)!r})
        from test_rerank_timeline import _db, _texts
        db = _db({str(tmp_path / "child.db")!r})
        resp = db.recall_with_response(
            query="which deploy model do we use now", top_k=4, rerank=True,
            skip_reinforce=True)
        print(json.dumps([_texts(resp["results"]), resp["rerank"]["timeline"]]))
        """
    )

    def child(value):
        env = dict(os.environ)
        env.pop("YANTRIKDB_RERANK_TIMELINE", None)
        if value is not None:
            env["YANTRIKDB_RERANK_TIMELINE"] = value
        out = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        ).stdout
        import json

        return json.loads(out.strip().splitlines()[-1])

    texts, timeline = child("off")
    assert texts == TEXTS and timeline is None
    texts, timeline = child(None)
    assert texts == list(reversed(TEXTS)) and timeline["moved"] == 4
