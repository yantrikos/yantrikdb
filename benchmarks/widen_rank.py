"""Rank unlabelled conversation turns for the fixed-budget widening experiment."""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from conversation_rank import rank


def inputs(dataset):
    for q in dataset:
        yield {
            "question_id": q["question_id"],
            "question": q["question"],
            "question_date": q["question_date"],
            "haystack_dates": q["haystack_dates"],
            "haystack_sessions": [
                [{"content": t["content"]} for t in session]
                for session in q["haystack_sessions"]
            ],
        }


if __name__ == "__main__":
    path = Path(sys.argv[1])
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = json.loads(path.read_text(encoding="utf8"))
    with (
        Path(sys.argv[2]).open("x", encoding="utf8") as out,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        for i, row in enumerate(pool.map(partial(rank, widen=True), inputs(data)), 1):
            print(json.dumps(dict(row, sha256=digest)), file=out, flush=True)
            if i % 50 == 0:
                print(i, flush=True)
