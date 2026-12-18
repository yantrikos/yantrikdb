"""Paired search stress test. Withhold complete labelled session IDs before indexing."""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from conversation_rank import rank
from widen_rank import inputs


def withheld(q, *, marked_only=False):
    ids = q["haystack_session_ids"]
    marked = {
        ids[i] for i, turns in enumerate(q["haystack_sessions"])
        if any(t.get("has_answer") for t in turns)
    }
    if (q["question_id"].endswith("_abs") or not marked
            or marked != set(q["answer_session_ids"])):
        return None
    # Preserve every occurrence index, including repeated session IDs.
    item = next(inputs([q]))
    for i, sid in enumerate(ids):
        if sid not in marked:
            continue
        if marked_only:
            for j, turn in enumerate(q["haystack_sessions"][i]):
                if turn.get("has_answer"):
                    item["haystack_sessions"][i][j]["content"] = ""
        else:
            item["haystack_sessions"][i] = []
    return item


def negative_rank(item):
    row = rank(item, widen=True)
    for i, j, _ in row["hits"]:
        assert item["haystack_sessions"][i][j]["content"].strip()
    return {"id": row["id"], "hits": row["hits"]}


def main(path, target, marked_only=False):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = json.loads(path.read_text(encoding="utf8"))
    jobs = (
        item for q in data
        if not marked_only or hashlib.sha256(q["question_id"].encode()).digest()[0] >= 128
        if (item := withheld(q, marked_only=marked_only)) is not None
    )
    with (
        target.open("x", encoding="utf8") as out,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        n = 0
        for n, row in enumerate(pool.map(negative_rank, jobs), 1):
            print(json.dumps(dict(row, sha256=digest)), file=out, flush=True)
            if n % 50 == 0:
                print(n, flush=True)
        print("withheld", n, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--marked-only", action="store_true",
                        help="Keep unmarked context on the confirmation split.")
    args = parser.parse_args()
    main(args.dataset, args.target, args.marked_only)
