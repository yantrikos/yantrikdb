"""Summarize temporal_replay.py output. No question text or answers required."""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def subset(rows, mode):
    cohort = [r for r in rows if mode in r["results"]]
    old = [r for r in cohort if r["older"]]
    elapsed = sorted(r["results"][mode]["ms"] for r in cohort)
    diffs = [
        r["results"][mode]["hits"] - r["results"]["global"]["hits"] for r in cohort
    ]
    print(
        "|",
        mode,
        "|",
        len(cohort),
        "|",
        sum(r["results"][mode]["hits"] > 0 for r in cohort),
        "|",
        sum(r["results"][mode]["hits"] == r["gold"] for r in cohort),
        "|",
        sum(r["results"][mode]["hits"] for r in cohort),
        "/",
        sum(r["gold"] for r in cohort),
        "|",
        sum(r["results"][mode]["hits"] for r in old),
        "/",
        sum(r["gold"] for r in old),
        "|",
        sum(d > 0 for d in diffs),
        "/",
        sum(d < 0 for d in diffs),
        "|",
        round(statistics.median(elapsed), 2),
        "|",
        round(elapsed[(95 * len(elapsed) - 1) // 100], 2),
        "|",
    )


def report(rows):
    print(
        "| Method | Queries | Any @5 | All @5 | Support hits | Support hits on older questions | Wins / losses vs global | p50 ms | p95 ms |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode in (
        "global",
        "global_score",
        "keep_first",
        "keep_three",
        "global80",
        "global80_score",
        "7d",
        "widen",
        "bands",
        "hybrid",
        "oracle_day",
    ):
        if any(mode in r["results"] for r in rows):
            subset(rows, mode)


def main():
    rows = [
        json.loads(line)
        for line in Path(sys.argv[1]).read_text(encoding="utf8").splitlines()
    ]
    assert len({r["id"] for r in rows}) == len(rows)
    print("Query counts by category", dict(Counter(r["type"] for r in rows)))
    print("Questions with older evidence", sum(r["older"] for r in rows))
    print("Questions requiring over five sessions", sum(r["gold"] > 5 for r in rows))
    report(rows)
    if len(sys.argv) > 2:
        questions = json.loads(Path(sys.argv[2]).read_text(encoding="utf8"))
        clean = {
            q["question_id"]
            for q in questions
            if max(q["haystack_dates"]) <= q["question_date"]
        }
        print("\nNo sessions after the question timestamp\n")
        report([r for r in rows if r["id"] in clean])
    print("\nSingle supporting session\n")
    report([r for r in rows if r["gold"] == 1])
    print(
        "\nPer-band median milliseconds",
        [
            round(statistics.median(band), 2)
            for band in zip(*(r["elapsed"] for r in rows))
        ],
    )


if __name__ == "__main__":
    main()
