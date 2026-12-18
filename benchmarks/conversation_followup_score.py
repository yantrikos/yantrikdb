"""Score scoped and global follow-ups using the frozen eight-slot baseline.

python benchmarks/conversation_followup_score.py INPUT.json RANKS.jsonl
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import tiktoken


def options(row):
    native = [(i, j) for i, j, _ in row["hits"]]
    keep = native[:8]
    assert len(keep) == len(set(keep)) == 8
    local = [tuple(p) for p in row["local"]["hits"]]
    wide = [tuple(p) for p in row["global"]["hits"]]
    assert all(i == keep[0][0] for i, j in local)
    return {
        "initial": keep,
        "global": list(dict.fromkeys(keep + wide))[:12],
        "cached": native[:12],
        "local": list(dict.fromkeys(keep + local))[:12],
        "local_fill": list(dict.fromkeys(keep + local + native))[:12],
    }


def main():
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    enc = tiktoken.get_encoding("cl100k_base")
    sums = {}
    times = {"local": [], "global": []}
    with Path(sys.argv[2]).open(encoding="utf8") as cache:
        for q, line in zip(data, cache, strict=True):
            row = json.loads(line)
            assert row["id"] == q["question_id"]
            for name in times:
                times[name].append(row[name]["ms"])
            arms = options(row)
            sessions = q["haystack_sessions"]
            ids = q["haystack_session_ids"]
            gold = set(q["answer_session_ids"])
            marks = {
                (i, j)
                for i, s in enumerate(sessions)
                for j, t in enumerate(s)
                if t.get("has_answer")
            }
            start = arms["initial"]
            if "lure" in q:
                group = q["question_type"]
            elif row["id"].endswith("_abs"):
                group = "abstain"
            elif gold != {ids[i] for i, _ in marks}:
                group = "inconsistent"
            elif not gold <= {ids[i] for i, _ in start}:
                group = "missing_session"
            elif not gold <= {ids[i] for i, _ in marks.intersection(start)}:
                group = "wrong_turn"
            else:
                group = "reached"
            groups = [group]
            if group in ("missing_session", "wrong_turn", "reached"):
                groups.append("aligned")
            lengths = {
                (i, j): len(enc.encode_ordinary(sessions[i][j]["content"]))
                for i, j in set().union(*arms.values())
            }
            for name, slots in arms.items():
                assert slots[:8] == start and len(slots) == len(set(slots)) <= 12
                reached = marks.intersection(slots)
                visible = {p for p in reached if lengths[p] <= 256}
                for label in groups:
                    counts = sums.setdefault((label, name), Counter())
                    counts.update(
                        n=1,
                        complete=bool(gold) and gold <= {ids[i] for i, _ in visible},
                        all_reached=bool(gold) and gold <= {ids[i] for i, _ in reached},
                        any_visible=bool(visible),
                        slots=len(slots),
                        tokens=sum(min(lengths[p], 256) for p in slots),
                        lure=tuple(q.get("lure", ())) in slots,
                    )
    print("median_ms", {name: round(statistics.median(t), 3) for name, t in times.items()})
    print("group arm n complete all_reached any_visible lure mean_slots mean_tokens")
    for (label, name), c in sums.items():
        print(label, name, c["n"], c["complete"], c["all_reached"], c["any_visible"],
              c["lure"], round(c["slots"] / c["n"], 2), round(c["tokens"] / c["n"], 1))


if __name__ == "__main__":
    main()
