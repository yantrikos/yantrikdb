"""Score an entire saved run. Recomputing summaries makes no model or engine calls."""

import itertools
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from temporal_expansion import POLICIES, dataset


def adjusted_p(differences):
    observed = abs(sum(differences))
    n = len(differences)
    extreme = sum(abs(sum(x * y for x, y in zip(differences, signs))) >= observed
                  for signs in itertools.product((-1, 1), repeat=n))
    return min(1, 3 * extreme / 2**n)


def counts(rows, arm, metric):
    return sum(r["scores"][arm][metric] for r in rows)


def delta(rows, arm, control, metric):
    return sum(r["scores"][arm][metric] and not r["scores"][control][metric] for r in rows)


def validate(rows, data):
    expected = [(s["sample_id"], n) for s in data for n in range(len(s["qa"]))]
    if [(r["history"], r["n"]) for r in rows] != expected:
        raise ValueError("incomplete, misordered or duplicated run")
    if any(set(r["scores"]) != set(POLICIES) for r in rows):
        raise ValueError("missing or unknown policy")


def report(rows):
    print("groups", Counter(r["group"] for r in rows))
    eligible = [r for r in rows if r["group"] == "eligible"]
    older = [r for r in eligible if r["old"]]
    adversarial = [r for r in rows if r["group"] == "adversarial"]
    print("older", len(older), "adversarial", len(adversarial))
    print("first full by call", Counter(r["calls"] for r in eligible))
    print("bands new candidates mean", round(statistics.mean(r["extra"] for r in eligible), 2))
    print("arm complete gain loss strict any lose_last older older_gain older_loss",
          "adv_hits adv_overlap tokens median_ms")
    for i, arm in enumerate(POLICIES):
        print(arm, counts(eligible, arm, "complete"), delta(eligible, arm, "global", "complete"),
              delta(eligible, "global", arm, "complete"), counts(eligible, arm, "strict"),
              counts(eligible, arm, "any"), delta(eligible, "global", arm, "any"),
              counts(older, arm, "complete"), delta(older, arm, "global", "complete"),
              delta(older, "global", arm, "complete"),
              sum(r["scores"][arm]["hits"] > 0 for r in adversarial),
              counts(adversarial, arm, "any"), round(counts(eligible, arm, "tokens") / len(eligible), 1),
              round(statistics.median(r["ms"][i] for r in eligible), 3))
    groups = [[r for r in eligible if r["history"] == key]
              for key in dict.fromkeys(r["history"] for r in rows)]
    for group in groups:
        print(group[0]["history"], len(group), *(counts(group, a, "complete") for a in POLICIES))
    for control in ("global", "first_full", "depth"):
        diffs = [counts(g, "bands", "complete") - counts(g, control, "complete") for g in groups]
        print("bands vs", control, "paired gains", delta(eligible, "bands", control, "complete"),
              "losses", delta(eligible, control, "bands", "complete"),
              "adjusted p", adjusted_p(diffs))


if __name__ == "__main__":
    source, split, cache = sys.argv[1:]
    if split not in ("dev", "held"):
        raise SystemExit("specify dev or held")
    with Path(cache).open(encoding="utf8") as f:
        results = [json.loads(line) for line in f]
    validate(results, dataset(Path(source), split))
    report(results)
