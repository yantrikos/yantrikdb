"""Offline MCP model control for the frozen conversation ranking pool.

Set PYTHONPATH to the MCP src directory. Requires its ONNX dependencies
and cached models. Usage: INPUT.json ENGINE.jsonl OUTPUT.jsonl
"""

import json
import math
import os
import sys
import time
from pathlib import Path


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from yantrikdb_mcp import reranker as rr

    pre = rr.OnnxCrossEncoder(
        rr.PRESCREEN_MODEL, onnx_file=rr.PRESCREEN_ONNX,
        max_length=rr.PRESCREEN_TOKENS, window_head=rr.WINDOW_HEAD,
    )
    final = rr.OnnxCrossEncoder(window_head=rr.WINDOW_HEAD)
    model = rr.CascadeReranker(pre, final, rr.DEFAULT_KEEP)
    print(model.name, flush=True)
    dataset = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    with (
        Path(sys.argv[2]).open(encoding="utf8") as engine,
        Path(sys.argv[3]).open("x", encoding="utf8") as out,
    ):
        for n, (q, line) in enumerate(zip(dataset, engine, strict=True), 1):
            row = json.loads(line)
            assert row["id"] == q["question_id"]
            pool = [(i, j) for i, j, _ in row["hits"]]
            docs = [q["haystack_sessions"][i][j]["content"] for i, j in pool]
            start = time.perf_counter()
            scores = model.score(q["question"], docs)
            elapsed = 1000 * (time.perf_counter() - start)
            if len(scores) != len(pool) or not all(map(math.isfinite, scores)) or model._warned:
                raise ValueError("incomplete cascade")
            positions = sorted(range(len(pool)), key=lambda i: -scores[i])
            print(json.dumps(dict(id=row["id"], order=positions, ms=elapsed)), file=out, flush=True)
            if n % 50 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    main()
