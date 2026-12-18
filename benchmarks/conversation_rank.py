"""Produce an offline engine ranking for conversation_evidence.py.

Usage: python benchmarks/conversation_rank.py INPUT.json RANKS.jsonl [workers]
The cache contains turn positions and scores. No turn text is written.
"""

import datetime as dt
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from yantrikdb import Backpressure, YantrikDB


def parse(date):
    return dt.datetime.strptime(date, "%Y/%m/%d (%a) %H:%M")


def rank(q, *, followup=False, refine=False, widen=False):
    db = YantrikDB.with_default(":memory:")
    try:
        reference = parse(q["question_date"])
        now = time.time()
        records = []
        positions = []
        for i, (date, turns) in enumerate(
            zip(q["haystack_dates"], q["haystack_sessions"], strict=True)
        ):
            created = now - (reference - parse(date)).total_seconds()
            for j, turn in enumerate(turns):
                if turn["content"].strip():
                    records.append(dict(text=turn["content"], created_at=created))
                    if followup or widen:
                        # Isolated benchmark stores have no application domains.
                        # Label session occurrences without using support labels.
                        records[-1]["domain"] = f"session-{i}"
                    positions.append((i, j))
        ids = []
        for start in range(0, len(records), 100):
            deadline = time.monotonic() + 15
            while True:
                try:
                    ids.extend(db.record_batch(records[start : start + 100]))
                    break
                except Backpressure:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
        index = dict(zip(ids, positions, strict=True))
        assert len(index) == len(records) == db.stats()["active_memories"]
        question = q["question"]
        vector = db.embed(question)
        start = time.perf_counter()
        hits = db.recall(
            query=question, query_embedding=vector, top_k=40, skip_reinforce=True,
            **({"time_window": (0., now)} if widen else {}),
        )
        elapsed = (time.perf_counter() - start) * 1000
        row = dict(
            id=q["question_id"],
            ms=elapsed,
            hits=[[*index[h["rid"]], h["score"]] for h in hits],
        )
        if widen:
            anchors = list(dict.fromkeys(i for i, _, _ in row["hits"][:6]))[:2]
            row["scoped"] = []
            start = time.perf_counter()
            for anchor in anchors:
                fresh = db.recall(
                    query=question, query_embedding=vector, top_k=8,
                    domain=f"session-{anchor}", time_window=(0., now),
                    skip_reinforce=True,
                )
                positions = [index[h["rid"]] for h in fresh]
                assert all(i == anchor for i, _ in positions)
                row["scoped"].append(positions)
            row["scoped_ms"] = (time.perf_counter() - start) * 1000
        elif followup:
            session = row["hits"][0][0]
            for scoped in (False, True):
                start = time.perf_counter()
                fresh = db.recall(
                    query=question, query_embedding=vector, top_k=12,
                    domain=f"session-{session}" if scoped else None,
                    skip_reinforce=True,
                )
                ms = (time.perf_counter() - start) * 1000
                pairs = [index[h["rid"]] for h in fresh]
                if scoped:
                    assert all(i == session for i, _ in pairs)
                row["local" if scoped else "global"] = dict(ms=ms, hits=pairs)
        if refine:
            # Stress overlap by holding the query fixed. This is an unseen
            # pagination check, not a simulation of natural user refinements.
            previous = [h["rid"] for h in hits[:8]]
            start = time.perf_counter()
            more = db.recall_refine(
                vector, refinement_embedding=vector, original_rids=previous, top_k=4
            )
            ms = (time.perf_counter() - start) * 1000
            fresh = [h["rid"] for h in more["results"]]
            assert not set(fresh).intersection(previous)
            assert len(set(fresh)) == len(fresh) <= 4
            row["refined"] = dict(
                hits=[index[rid] for rid in fresh], ms=ms,
                outcome=more["coverage"]["outcome"], confidence=more["confidence"],
            )
        return row
    finally:
        db.close()


if __name__ == "__main__":
    dataset = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    with (
        Path(sys.argv[2]).open("x", encoding="utf8") as out,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for i, row in enumerate(pool.map(rank, dataset), 1):
            print(json.dumps(row), file=out, flush=True)
            if i % 25 == 0:
                print(i, flush=True)
