"""Compare evidence coverage and displacement after selection, never during search."""

import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

def parse(date):
    from datetime import datetime
    return datetime.strptime(date, "%Y/%m/%d (%a) %H:%M")


def assess(picks, lengths, marks, ids, gold, ceiling):
    visible = set()
    spend = 0
    for pos in picks:
        used = min(256, lengths[pos], ceiling - spend)
        spend += used
        if used == lengths[pos] and pos in marks:
            visible.add(ids[pos[0]])
    return bool(gold) and gold <= visible, bool(visible), spend


def evaluate(q, row, enc, *, protected=6):
    ids = q["haystack_session_ids"]
    sessions = q["haystack_sessions"]
    times = list(map(parse, q["haystack_dates"]))
    cutoff = parse(q["question_date"])
    marks = {(i, j) for i, turns in enumerate(sessions)
             for j, turn in enumerate(turns) if turn.get("has_answer")}
    gold = set(q["answer_session_ids"])
    key = q["question_id"]
    arms = {name: list(map(tuple, picks)) for name, picks in row["picks"].items()}
    base = arms["baseline"]
    if "lure" in q:
        groups = ["synthetic", q["question_type"]]
    elif key.endswith("_abs"):
        groups = ["abstain"]
    elif not gold or gold != {ids[i] for i, _ in marks}:
        groups = ["inconsistent"]
    else:
        groups = ["aligned", q["question_type"]]
        groups.append("dev" if hashlib.sha256(key.encode()).digest()[0] < 128 else "confirmation")
        if max(times) <= cutoff:
            groups.append("no_future")
        if gold <= {ids[i] for i, _ in base} and not gold <= {
            ids[i] for i, _ in marks.intersection(base)
        }:
            groups.append("wrong_turn")
    lengths = {}
    for name, picks in arms.items():
        if len(picks) != len(set(picks)) or len(picks) != len(base) or len(picks) > 8:
            raise ValueError("invalid slot count")
        if name != "rerank40" and picks[:protected] != base[:protected]:
            raise ValueError("protected results changed")
        for pos in picks:
            i, j = pos
            if i < 0 or j < 0 or times[i] > cutoff:
                raise ValueError("invalid or future position")
            if pos not in lengths:
                lengths[pos] = len(enc.encode_ordinary(sessions[i][j]["content"]))
    budget = sum(min(256, lengths[p]) for p in base)
    result = {}
    for name, picks in arms.items():
        complete, visible, spend = assess(picks, lengths, marks, ids, gold, 2048)
        strict, _, _ = assess(picks, lengths, marks, ids, gold, budget)
        result[name] = dict(complete=complete, strict=strict, visible=visible, tokens=spend,
                            lure=tuple(q.get("lure", ())) in picks, changed=set(picks) != set(base))
    return groups, result


def report(path, cache, output):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = json.loads(path.read_text(encoding="utf8"))
    enc = tiktoken.get_encoding("cl100k_base")
    stats = defaultdict(Counter)
    timings = []
    with cache.open(encoding="utf8") as rows, output.open("x", encoding="utf8") as out:
        for q, line in zip(data, rows, strict=True):
            row = json.loads(line)
            if row["sha256"] != digest or row["id"] != q["question_id"]:
                raise ValueError("selection and dataset differ")
            timings.append(row["ms"])
            groups, results = evaluate(q, row, enc)
            for group in groups:
                for name, result in results.items():
                    ref = results["baseline"]["complete"]
                    ok = result["complete"]
                    stats[group, name].update(n=1, **result, gain=ok and not ref, loss=ref and not ok)
            print(json.dumps(dict(id=row["id"], groups=groups, results=results)), file=out)
    print("median scoring ms", round(statistics.median(timings), 2))
    print("group method n complete gain loss strict visible lure changed mean_tokens")
    for (group, name), values in stats.items():
        print(group, name, *(values[k] for k in
              ("n", "complete", "gain", "loss", "strict", "visible", "lure", "changed")),
              round(values["tokens"] / values["n"], 1))


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
