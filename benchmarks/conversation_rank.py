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


def rank(q):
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
            query=question, query_embedding=vector, top_k=40, skip_reinforce=True
        )
        elapsed = (time.perf_counter() - start) * 1000
        return dict(
            id=q["question_id"],
            ms=elapsed,
            hits=[[*index[h["rid"]], h["score"]] for h in hits],
        )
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
