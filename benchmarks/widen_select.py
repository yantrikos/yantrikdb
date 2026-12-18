"""Select eight positions with a shared offline MCP scorer. No answer labels."""

import hashlib
import json
import math
import os
import sys
import time
from itertools import zip_longest
from pathlib import Path


def pools(row):
    global_hits = [(i, j) for i, j, _ in row["hits"]]
    if len(global_hits) != len(set(global_hits)):
        raise ValueError("duplicate global position")
    initial = global_hits[:8]
    anchors = list(dict.fromkeys(i for i, _ in initial[:6]))[:2]
    for anchor, hits in zip(anchors, row["scoped"], strict=True):
        if any(i != anchor for i, _ in hits):
            raise ValueError("scoped result escaped its session")
    fresh = []
    for group in zip_longest(*row["scoped"]):
        for hit in group:
            if hit is not None:
                pos = tuple(hit)
                if pos not in initial and pos not in fresh:
                    fresh.append(pos)
    # Match available room even for a short global ranking.
    fresh = fresh[:min(8, len(global_hits[8:]))]
    return global_hits, fresh


def select(global_hits, fresh, scores):
    def best(pool, k):
        return sorted(pool, key=lambda p: -scores[p])[:k]

    head, tail = global_hits[:6], global_hits[6:8]
    return {
        "baseline": global_hits[:8],
        "scoped": head + best(tail + fresh, 2),
        "matched": head + best(tail + global_hits[8:8 + len(fresh)], 2),
        "deeper": head + best(tail + global_hits[8:16], 2),
        "rerank40": best(global_hits, 8),
    }


def main(path, cache, output):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from yantrikdb_mcp.reranker import OnnxCrossEncoder, WINDOW_HEAD

    model = OnnxCrossEncoder(window_head=WINDOW_HEAD)
    print(model.name, flush=True)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = json.loads(path.read_text(encoding="utf8"))
    with cache.open(encoding="utf8") as ranks, output.open("x", encoding="utf8") as out:
        for n, (q, line) in enumerate(zip(data, ranks, strict=True), 1):
            row = json.loads(line)
            if row["sha256"] != digest or row["id"] != q["question_id"]:
                raise ValueError("ranking and dataset differ")
            global_hits, fresh = pools(row)
            union = list(dict.fromkeys(global_hits + fresh))
            docs = [q["haystack_sessions"][i][j]["content"] for i, j in union]
            start = time.perf_counter()
            values = model.score(q["question"], docs) if docs else []
            elapsed = (time.perf_counter() - start) * 1000
            if not all(map(math.isfinite, values)):
                raise ValueError("non-finite model score")
            scores = dict(zip(union, values, strict=True))
            picks = select(global_hits, fresh, scores)
            result = dict(id=row["id"], sha256=digest, picks=picks, ms=elapsed,
                          fresh=len(fresh), outside=sum(p not in global_hits for p in fresh))
            print(json.dumps(result), file=out, flush=True)
            if n % 50 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
