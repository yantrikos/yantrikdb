"""Check whether a single eligible result below the vector pool is reachable.

Run with the compiled Python binding. Only synthetic data, no network or disk.
"""

import math
import random
import time
from yantrikdb._yantrikdb_rust import Backpressure, YantrikDB


def main():
    db = YantrikDB(":memory:", embedding_dim=8)
    rng = random.Random(449)
    query = [1.0] + [0.0] * 7
    t = 1767225600.0
    rid = db.record(
        "unique eligible result",
        importance=0.4,
        created_at=t,
        embedding=[0.3, math.sqrt(0.91)] + [0.0] * 6,
        metadata={
            "event_dates": ["2026-01-01"],
            "event_time_min": t,
            "event_time_max": t,
        },
    )

    def check():
        report = {}
        for name, kw in [
            ("unbounded", {}),
            ("created", dict(time_window=(t - 1, t + 1))),
            ("event", dict(event_after=t - 1, event_before=t + 1)),
            (
                "both",
                dict(time_window=(t - 1, t + 1), event_after=t - 1, event_before=t + 1),
            ),
        ]:
            hits = db.recall(
                query_embedding=query,
                top_k=3,
                skip_reinforce=True,
                expand_entities=False,
                **kw,
            )
            if name != "unbounded":
                assert all(h["rid"] == rid for h in hits)
            report[name] = any(h["rid"] == rid for h in hits)
        print(db.stats()["active_memories"], report, flush=True)
        assert report["event"] and report["both"] and report["created"], report
        if db.stats()["active_memories"] > 10000:
            assert not report["unbounded"]
            for filters in (
                {"domain": "another"},
                {"memory_type": "procedural"},
                {"source": "system"},
                {"time_window": (t + 5, t + 10)},
            ):
                options = {"time_window": (t, t), **filters}
                assert not db.recall(
                    query_embedding=query,
                    top_k=3,
                    skip_reinforce=True,
                    expand_entities=False,
                    **options,
                )
            assert [
                h["rid"]
                for h in db.recall(
                    query_embedding=query,
                    top_k=3,
                    skip_reinforce=True,
                    expand_entities=False,
                    time_window=(t, t),
                )
            ] == [rid]

    check()
    for start in range(0, 11000, 100):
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
        if start in (0, 9900, 10900):
            check()
    db.close()


if __name__ == "__main__":
    main()
