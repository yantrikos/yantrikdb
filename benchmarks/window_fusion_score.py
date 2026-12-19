"""Summarize paired runs of window_fusion and window_transfer."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from window_fusion import ARMS, HASHES
from window_histories import corpus

TAGS = {
    "held": HASHES["held"],
    "recent": "4ac6babcf1ba5d85a1e72e2b9d00cf1e91ef20e58b2f87af684a4f5fcdd7b597",
    "public": "91064861190eab37ab3c1fb8480ea9583058fd1c77370fcbc29997568da8b45a",
}


def paired(rows, arm, ref, metric):
    delta = Counter()
    wins = losses = 0
    for row in rows:
        diff = int(row[arm][metric]) - int(row[ref][metric])
        wins += diff > 0
        losses += diff < 0
        delta[row["seed"]] += diff
    positive = sum(x > 0 for x in delta.values())
    negative = sum(x < 0 for x in delta.values())
    n = positive + negative
    p = min(
        1.0, 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n
    )
    return wins, losses, positive, negative, p


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def summarize(rows, public):
    primary = "sessions" if public else "exact"
    groups = sorted({r["group"] for r in rows})
    metrics = primary, "complete"
    noise = [
        sum(r["global"][m] != r["repeat"][m] for r in rows) for m in (*metrics, "ids")
    ]
    print("A/A different answers (public sessions), coverage, lists", noise)
    for arm in ARMS:
        ms = [r[arm]["ms"] for r in rows]
        diff = [r[arm]["ms"] - r["global"]["ms"] for r in rows]
        totals = [
            tuple(
                sum(r[arm][metric] for r in rows if g == "all" or r["group"] == g)
                for metric in metrics
            )
            for g in ["all", *groups]
        ]
        print(
            arm,
            totals,
            "calls",
            sum(r[arm]["calls"] for r in rows),
            "p50/p95/delta95",
            *(round(v, 2) for v in (median(ms), p95(ms), p95(diff))),
        )
    for arm in ("fusion", "gate"):
        passed = not any(noise[:2])
        if arm == "gate":
            passed &= sum(r[arm]["calls"] for r in rows) < sum(
                r["fusion"]["calls"] for r in rows
            )
        for ref in ("global", "depth"):
            checks = []
            for g in groups:
                sub = [r for r in rows if r["group"] == g]
                for metric in metrics:
                    w, l, *_ = paired(sub, arm, ref, metric)
                    checks.append((w, l))
                    passed &= w > l if g in ("change", "state") else l == 0
            focus = (
                rows
                if public
                else [r for r in rows if r["group"] in ("state", "change")]
            )
            w, l, plus, minus, p = paired(focus, arm, ref, primary)
            passed &= plus > minus and p < 0.05 / 12
            print(
                arm,
                ref,
                checks,
                "focus",
                w,
                l,
                "histories",
                plus,
                minus,
                "p",
                round(p, 6),
            )
        if not public:
            print(arm, "passes" if passed else "fails")


def diagnose_stops(rows):
    """Post-hoc error audit. No changes to the selector or the promotion rule."""
    samples = {s["seed"]: s for s in corpus("held")}
    errors = Counter()
    for row in rows:
        gate = row["gate"]
        if gate["calls"] != 1 or gate["exact"] or not row["global"]["exact"]:
            continue
        sample = samples[row["seed"]]
        messages = sample["rows"]
        gold = sample["queries"][row["q"]]["gold"]
        errors["lost"] += 1
        errors["planning_first"] += messages[gate["ids"][0]][1].startswith("Discuss ")
        errors["older_required"] += any(messages[i][0] > 7 for i in gold)
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        parts = [
            json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
        ]
        first = parts[0]
        split = first["split"]
        public = split == "public"
        expected = {"held": 192, "recent": 96, "public": 12}[split]
        dims = [64] if public else [64, 256, 384]
        if {p["dim"] for p in parts} != set(dims):
            raise ValueError("missing or unexpected dimension")
        for key in ("engine", "corpus", "runner", "split"):
            if any(p[key] != first[key] for p in parts):
                raise ValueError(f"inconsistent {key}")
        if first["corpus"] != TAGS[split]:
            raise ValueError("wrong corpus")
        if not public:
            cutoffs = json.loads(
                Path(__file__).with_name("window_cutoffs.json").read_text()
            )
            if split == "held" and any(
                p["cutoff"] != cutoffs[str(p["dim"])] for p in parts
            ):
                raise ValueError("threshold mismatch")
        for dim in dims:
            rows = [r for p in parts if p["dim"] == dim for r in p["records"]]
            if (
                len(rows) != expected
                or len({(r["seed"], r.get("q")) for r in rows}) != expected
            ):
                raise ValueError("incomplete or duplicate results")
            if public:
                if Counter(r["group"] for r in rows) != {
                    "knowledge-update": 6,
                    "multi-session": 6,
                }:
                    raise ValueError("wrong transfer cells")
            else:
                seeds = range(900, 924) if split == "held" else range(1200, 1212)
                expected_keys = {(s, i) for s in seeds for i in range(8)}
                if {(r["seed"], r["q"]) for r in rows} != expected_keys:
                    raise ValueError("wrong histories")
                for r in rows:
                    if (
                        r["group"]
                        != ("state", "change", "history", "multi")[r["q"] % 4]
                    ):
                        raise ValueError("mislabeled question")
            for r in rows:
                for arm in ARMS:
                    ids = r[arm]["ids"]
                    if len(ids) != len(set(ids)) or len(ids) > 8:
                        raise ValueError("invalid retrieval list")
            print(split, dim, len(rows), sorted({r["group"] for r in rows}))
            summarize(rows, public)
            if split == "held":
                print("early-stop losses", dict(diagnose_stops(rows)))


if __name__ == "__main__":
    main()
