"""Score only global positions. Never send query or memory text to a service."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

from widen_score import parse


def documents(q, hits):
    cutoff = q["question_date"]
    sessions = q["haystack_sessions"]
    seen = set()
    docs = []
    for i, j, score in hits:
        if i < 0 or j < 0 or (i, j) in seen or not math.isfinite(score):
            raise ValueError("invalid position or engine score")
        if parse(q["haystack_dates"][i]) > parse(cutoff):
            raise ValueError("future position")
        seen.add((i, j))
        docs.append(sessions[i][j]["content"])
    return docs


def main(path, ranks, target):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from yantrikdb_mcp.reranker import OnnxCrossEncoder, WINDOW_HEAD

    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = json.loads(path.read_text(encoding="utf8"))
    by_key = {q["question_id"]: q for q in data}
    if len(by_key) != len(data):
        raise ValueError("duplicate question")
    model = OnnxCrossEncoder(window_head=WINDOW_HEAD)
    seen = set()
    with ranks.open(encoding="utf8") as rows, target.open("x", encoding="utf8") as out:
        for n, line in enumerate(rows, 1):
            row = json.loads(line)
            key = row["id"]
            if row["sha256"] != digest or key in seen:
                raise ValueError("ranking cache mismatch")
            seen.add(key)
            q = by_key[key]
            docs = documents(q, row["hits"])
            scores = model.score(q["question"], docs) if docs else []
            if len(scores) != len(docs) or not all(map(math.isfinite, scores)):
                raise ValueError("invalid model scores")
            print(json.dumps(dict(id=key, sha256=digest, model=model.name,
                                  hits=row["hits"], scores=scores)), file=out, flush=True)
            if n % 50 == 0:
                print(n, flush=True)
    print(model.name, len(seen), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
