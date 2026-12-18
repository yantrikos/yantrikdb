"""Score cached conversation retrieval offline. Requires tiktoken, no engine.

python benchmarks/conversation_evidence.py INPUT.json RANKS.jsonl REPORT.jsonl
"""

import collections
import json
import statistics
import sys
from pathlib import Path

import tiktoken

SLOTS = 8
TOKENS = 256


def choices(sessions, dates, hits):
    native = [(i, j) for i, j, _ in hits]
    score = [(i, j) for i, j, _ in sorted(hits, key=lambda h: -h[2])]
    assert len(set(native)) == len(native)
    anchors = native[:4]

    def expand(seeds):
        ordered = list(anchors)
        for step in (1, -1):
            for i, j in seeds:
                k = j + step
                if 0 <= k < len(sessions[i]) and sessions[i][k]["content"].strip():
                    ordered.append((i, k))
        return list(dict.fromkeys(ordered + native))[:SLOTS]

    controls = []
    for a, _ in anchors:
        for i, j in native[len(anchors) :]:
            if dates[i][:10] != dates[a][:10] and (i, j) not in controls:
                controls.append((i, j))
                break
    return {
        "global": native[:SLOTS],
        "score": score[:SLOTS],
        "nearby": expand(anchors),
        "wrong_day": expand(controls),
    }


def evaluate(q, row, encoder):
    assert row["id"] == q["question_id"]
    sessions = q["haystack_sessions"]
    dates = q["haystack_dates"]
    ids = q["haystack_session_ids"]
    arms = choices(sessions, dates, row["hits"])
    gold = set(q["answer_session_ids"])
    marked = {
        (i, j)
        for i, turns in enumerate(sessions)
        for j, t in enumerate(turns)
        if t.get("has_answer")
    }
    if "lure" in q:
        cohort = "probe"
    elif row["id"].endswith("_abs"):
        cohort = "abstain"
    elif gold == {ids[i] for i, j in marked}:
        cohort = "aligned"
    else:
        cohort = "inconsistent"
    lengths = {
        (i, j): len(encoder.encode_ordinary(sessions[i][j]["content"]))
        for i, j in set().union(*arms.values())
    }
    results = {}
    for name, slots in arms.items():
        assert len(slots) == len(set(slots)) <= SLOTS
        reached = marked.intersection(slots)
        visible = {pos for pos in reached if lengths[pos] <= TOKENS}
        represented = {ids[i] for i, j in visible}
        lure = tuple(q.get("lure", ())) in slots
        results[name] = dict(
            slots=len(slots),
            tokens=sum(min(lengths[pos], TOKENS) for pos in slots),
            reached=len(reached),
            visible=len(visible),
            any_visible=bool(visible),
            complete=bool(gold) and gold <= represented,
            all_reached=bool(gold) and gold <= {ids[i] for i, j in reached},
            lure=lure,
            lure_only=lure and not visible,
        )
    return dict(
        id=row["id"],
        kind=q["question_type"],
        cohort=cohort,
        future=any(d > q["question_date"] for d in dates),
        ms=row["ms"],
        results=results,
    )


def report(label, rows):
    if not rows:
        return
    print(label, len(rows))
    for arm in rows[0]["results"]:
        total = collections.Counter()
        for row in rows:
            r = row["results"][arm]
            total.update(r)
            if r["complete"] != row["results"]["global"]["complete"]:
                total["gain" if r["complete"] else "loss"] += 1
        fields = (
            "complete", "gain", "loss", "any_visible", "visible", "reached",
            "all_reached", "lure", "lure_only", "slots",
        )
        print(arm, *(total[k] for k in fields), round(total["tokens"] / len(rows), 1))


def main():
    encoder = tiktoken.get_encoding("cl100k_base")
    dataset = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    rows = []
    with (
        Path(sys.argv[2]).open(encoding="utf8") as cache,
        Path(sys.argv[3]).open("x", encoding="utf8") as out,
    ):
        for q, line in zip(dataset, cache, strict=True):
            row = evaluate(q, json.loads(line), encoder)
            print(json.dumps(row), file=out)
            rows.append(row)
    print("Median search ms", round(statistics.median(r["ms"] for r in rows), 2))
    print("arm complete gain loss any_visible visible reached all_reached lure lure_only slots mean_tokens")
    for cohort in ("aligned", "inconsistent", "abstain", "probe"):
        group = [r for r in rows if r["cohort"] == cohort]
        report(cohort, group)
        if cohort == "aligned":
            report("aligned-without-future", [r for r in group if not r["future"]])
        if cohort in ("aligned", "probe"):
            for kind in sorted({r["kind"] for r in group}):
                report(kind, [r for r in group if r["kind"] == kind])


if __name__ == "__main__":
    main()
