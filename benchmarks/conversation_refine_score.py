"""Compare two --refine caches. Usage: INPUT.json BEFORE.jsonl AFTER.jsonl."""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import tiktoken


def summarize(dataset, before, after):
    enc = tiktoken.get_encoding("cl100k_base")
    counts = [Counter(), Counter()]
    times = [[], []]
    paired = Counter()
    for q, a, b in zip(dataset, before, after, strict=True):
        assert q["question_id"] == a["id"] == b["id"]
        sessions = q["haystack_sessions"]
        ids = q["haystack_session_ids"]
        gold = set(q["answer_session_ids"])
        marked = {
            (i, j) for i, s in enumerate(sessions)
            for j, t in enumerate(s) if t.get("has_answer")
        }
        aligned = not a["id"].endswith("_abs") and gold == {ids[i] for i, _ in marked}
        initial = []
        covered = []
        for idx, row in enumerate((a, b)):
            result = row["refined"]
            base = [(i, j) for i, j, _ in row["hits"][:8]]
            initial.append(base)
            fresh = [tuple(p) for p in result["hits"]]
            assert len(set(fresh)) == len(fresh) <= 4
            assert not set(fresh).intersection(base)
            times[idx].append(result["ms"])
            c = counts[idx]
            c["questions"] += 1
            c["empty"] += not fresh
            c["empty_matched"] += not fresh and result["outcome"] == "matched"
            c["full"] += len(fresh) == 4
            c["new_results"] += len(fresh)
            lengths = {
                pos: len(enc.encode_ordinary(sessions[pos[0]][pos[1]]["content"]))
                for pos in base + fresh
            }
            c["new_tokens"] += sum(min(lengths[p], 256) for p in fresh)
            visible = {pos for pos in marked.intersection(lengths) if lengths[pos] <= 256}
            if aligned:
                c["aligned"] += 1
                covered.append(gold <= {ids[i] for i, _ in visible})
                c["complete"] += covered[-1]
                c["base_complete"] += gold <= {ids[i] for i, _ in visible.intersection(base)}
            elif a["id"].endswith("_abs"):
                c["abstain_with_mark"] += bool(visible)
        paired["same_eight"] += initial[0] == initial[1]
        if aligned and initial[0] == initial[1]:
            paired["aligned_same_eight"] += 1
            paired["gained"] += covered[1] and not covered[0]
            paired["lost"] += covered[0] and not covered[1]
    for name, c, t in zip(("before", "after"), counts, times):
        print(name, dict(c), "median_ms", round(statistics.median(t), 3))
    print("paired", dict(paired))


if __name__ == "__main__":
    with (
        Path(sys.argv[2]).open(encoding="utf8") as before,
        Path(sys.argv[3]).open(encoding="utf8") as after,
    ):
        summarize(
            json.loads(Path(sys.argv[1]).read_text(encoding="utf8")),
            map(json.loads, before),
            map(json.loads, after),
        )
