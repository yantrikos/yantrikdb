"""Offline retrieval-only diagnostic for public LongMemEval-S.

python benchmarks/temporal_replay.py longmemeval_s_cleaned.json results.jsonl 10
Uses the first N answerable questions of each type, a separate store per
question, and session-level support labels for evaluation. The oracle day
arm uses the gold date explicitly. No judge or LLM.
"""

import collections
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import json
import sys
import time
from pathlib import Path

from yantrikdb._yantrikdb_rust import Backpressure, YantrikDB


def parse(date):
    return dt.datetime.strptime(date, "%Y/%m/%d (%a) %H:%M")


def ranked(db, query, vector, bounds, limit=20):
    start = time.perf_counter()
    hits = db.recall(
        query=query,
        query_embedding=vector,
        top_k=limit,
        time_window=bounds,
        skip_reinforce=True,
    )
    return hits, (time.perf_counter() - start) * 1000


def replay(q):
    db = YantrikDB.with_default(":memory:")
    now = time.time()
    ages = [
        (parse(q["question_date"]) - parse(date)).total_seconds()
        for date in q["haystack_dates"]
    ]
    sessions = {}
    batch = []
    labels = []

    def flush():
        if batch:
            deadline = time.monotonic() + 15
            while True:
                try:
                    rids = db.record_batch(batch)
                    break
                except Backpressure:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("ingest timeout") from None
                    time.sleep(0.05)
            sessions.update(zip(rids, labels, strict=True))
            batch.clear()
            labels.clear()

    for sid, age, turns in zip(
        q["haystack_session_ids"], ages, q["haystack_sessions"], strict=True
    ):
        for turn in turns:
            if not turn["content"].strip():
                continue
            batch.append(dict(text=turn["content"], created_at=now - age))
            labels.append(sid)
            if len(batch) == 100:
                flush()
    flush()
    assert db.stats()["active_memories"] == len(sessions)
    question = q["question"]
    vector = db.embed(question)
    # Inputs have minute precision. Shift all session dates by the same
    # amount so decay reflects their age at question time. Avoid double
    # counting rows at the engine's inclusive window boundaries.
    cuts = [
        now + max(0, -min(ages)),
        now - 7 * 86400,
        now - 30 * 86400,
        now - 90 * 86400,
        0.0,
    ]
    bands = [(cuts[i + 1], cuts[i] - (0.001 if i else 0)) for i in range(4)]
    ranked(db, question, vector, None)  # warm up
    glob, gtime = ranked(db, question, vector, None)
    wide, wtime = ranked(db, question, vector, None, limit=80)
    parts = [ranked(db, question, vector, b) for b in bands]
    # Oracle only: quantify the value of a correct day supplied by a caller.
    # Never used to choose a window or adjust scoring for any other arm.
    clue = None
    if len(q["answer_session_ids"]) == 1:
        sid = q["answer_session_ids"][0]
        date = parse(q["haystack_dates"][q["haystack_session_ids"].index(sid)])
        midnight = date.replace(hour=0, minute=0)
        start = now - (parse(q["question_date"]) - midnight).total_seconds()
        clue = ranked(db, question, vector, (start, start + 86400 - 0.001))
    db.close()

    def unique(rows):
        return list(dict.fromkeys(sessions[h["rid"]] for h in rows))[:5]

    by_score = sorted(glob, key=lambda h: -h["score"])
    choices = {
        "global": (unique(glob), gtime),
        "global_score": (unique(by_score), gtime),
        "keep_first": (unique(glob[:1] + by_score), gtime),
        # Same three-session protection as hybrid, without extra calls.
        "keep_three": (
            list(dict.fromkeys(unique(glob)[:3] + unique(by_score)))[:5],
            gtime,
        ),
        "global80": (unique(wide), wtime),
        "global80_score": (unique(sorted(wide, key=lambda h: -h["score"])), wtime),
        "7d": (unique(parts[0][0]), parts[0][1]),
    }
    combined = []
    cost = 0.0
    for idx, (hits, ms) in enumerate(parts):
        cost += ms
        combined.extend(hits)
        combined.sort(key=lambda h: -h["score"])
        # Illustrative early exit only. No fitted threshold or oracle.
        if "widen" not in choices and (
            idx == 3
            or (
                len(unique(combined)) == 5
                and combined[0]["score"] - combined[1]["score"] >= 0.1
            )
        ):
            choices["widen"] = (unique(combined), cost)
    choices["bands"] = (unique(combined), cost)
    # Give the global top three seats, then fill from the pooled bands.
    hybrid = list(dict.fromkeys(unique(glob)[:3] + unique(combined) + unique(glob)))[:5]
    choices["hybrid"] = (hybrid, gtime + cost)
    if clue is not None:
        choices["oracle_day"] = (unique(clue[0]), clue[1])
    gold = set(q["answer_session_ids"])
    assert gold and gold <= set(sessions.values())
    old = any(
        age > 7 * 86400 and sid in gold
        for sid, age in zip(q["haystack_session_ids"], ages)
    )
    return dict(
        id=q["question_id"],
        type=q["question_type"],
        gold=len(gold),
        older=old,
        elapsed=[round(ms, 3) for _, ms in parts],
        same_as_global={k: s == unique(glob) for k, (s, _) in choices.items()},
        results={
            k: dict(hits=len(gold.intersection(s)), ms=round(t, 3))
            for k, (s, t) in choices.items()
        },
    )


def main():
    counts = collections.Counter()
    dataset = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    selected = []
    for q in dataset:
        kind = q["question_type"]
        if (
            q["question_id"].endswith("_abs")
            or not q["answer_session_ids"]
            or counts[kind] >= int(sys.argv[3])
        ):
            continue
        selected.append(q)
        counts[kind] += 1
    with (
        Path(sys.argv[2]).open("x", encoding="utf8") as out,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        for i, row in enumerate(pool.map(replay, selected), 1):
            print(json.dumps(row), file=out, flush=True)
            print(i, row["type"], row["id"], flush=True)


if __name__ == "__main__":
    main()
