"""Post-hoc upper bounds using labels for diagnosis only. Never selects live results."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

from widen_select import pools


def diagnose(path, cache):
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    data = json.loads(path.read_text(encoding="utf8"))
    totals = defaultdict(Counter)
    enc = tiktoken.get_encoding("cl100k_base")
    with cache.open(encoding="utf8") as rows:
        for q, line in zip(data, rows, strict=True):
            row = json.loads(line)
            if row["id"] != q["question_id"] or digest != row["sha256"]:
                raise ValueError("ranking and dataset differ")
            turns = q["haystack_sessions"]
            ids = q["haystack_session_ids"]
            gold = set(q["answer_session_ids"])
            marks = {(i, j) for i, session in enumerate(turns)
                     for j, t in enumerate(session) if t.get("has_answer")}
            if not gold or row["id"].endswith("_abs") or gold != {ids[i] for i, _ in marks}:
                continue
            pool, fresh = pools(row)
            visible = {p for p in marks.intersection(pool + fresh)
                       if len(enc.encode_ordinary(turns[p[0]][p[1]]["content"])) <= 256}

            def covered(positions):
                return {ids[i] for i, j in visible.intersection(positions)}

            first = covered(pool[:6])
            missing = gold - first
            base = gold <= covered(pool[:8])
            for group in ["all", q["question_type"]]:
                totals[group].update(
                    n=1, baseline=base,
                    in_scoped_pool=gold <= covered(pool[:8] + fresh),
                    scoped_possible=len(missing) <= 2 and missing <= covered(pool[6:8] + fresh),
                    deeper_possible=len(missing) <= 2 and missing <= covered(pool[6:16]),
                    global40=gold <= covered(pool) and len(gold) <= 8,
                    new_support=bool(covered(fresh) - covered(pool)),
                )
    for group, count in totals.items():
        print(group, dict(count))


if __name__ == "__main__":
    diagnose(*map(Path, sys.argv[1:]))
