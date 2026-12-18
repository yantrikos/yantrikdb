"""Evaluate the frozen two-turn protocol with no annotations in the selector."""

import json
import sys
from pathlib import Path

import tiktoken

from complement import select
from confidence_score import bootstrap, load, read_cache
from confidence_stress import validate_redaction
from widen_score import evaluate


def compare(data, cache, enc, hard=None):
    digest, qs = load(data)
    original = read_cache(cache, digest)
    if len(original) != len(qs) or set(original) != {q["question_id"] for q in qs}:
        raise ValueError("incomplete original rankings")
    red = read_cache(hard, digest) if hard else {}
    expected = set()
    results = []
    for q in qs:
        key = q["question_id"]
        picks, _ = select(q, original[key], enc)
        groups, outcomes = evaluate(q, {"picks": picks}, enc, protected=1)
        if "aligned" in groups:
            n = len(set(q["answer_session_ids"]))
            groups.append({1: "one", 2: "two"}.get(n, "over_two"))
        row = dict(id=key, groups=groups, outcomes=outcomes)
        if "confirmation" in groups:
            expected.add(key)
        if key in red:
            validate_redaction(q, red[key])
            alternate, _ = select(q, red[key], enc)
            row["withheld"] = {a: pair != alternate["baseline"] for a, pair in alternate.items()}
        results.append(row)
    if expected != set(red):
        raise ValueError("the redacted cache must match the confirmation split")
    return results


def summarize(rows):
    print("group n method complete gained lost strict changed visible new_visible lost_visible lure new_lure mean_tokens")
    for group in ("aligned", "confirmation", "dev", "one", "two", "over_two",
                  "knowledge-update", "temporal-reasoning", "multi-session", "no_future",
                  "abstain", "inconsistent", "synthetic", "missing", "revision", "history"):
        cases = [r["outcomes"] for r in rows if group in r["groups"]]
        if not cases:
            continue
        base = [r["baseline"] for r in cases]
        for name in cases[0]:
            vals = [r[name] for r in cases]

            def total(field):
                return sum(v[field] for v in vals)

            def gain(field, a=base, b=vals):
                return sum(y[field] and not x[field] for x, y in zip(a, b))

            print(group, len(vals), name, total("complete"), gain("complete"),
                  gain("complete", vals, base), total("strict"), total("changed"),
                  total("visible"), gain("visible"), gain("visible", vals, base),
                  total("lure"), gain("lure"), round(total("tokens") / len(vals), 1))
        if group in ("aligned", "confirmation", "two"):
            for control in ("baseline", "different", "conditional"):
                deltas = [r["complement"]["complete"] - r[control]["complete"] for r in cases]
                print("paired", group, "vs", control, "wins", deltas.count(1), "losses",
                      deltas.count(-1), "95% interval pp", bootstrap(deltas))
    redacted = [r["withheld"] for r in rows if "withheld" in r]
    print("changed vs rank two with marked turns removed", len(redacted),
          {arm: sum(r[arm] for r in redacted) for arm in redacted[0]})


if __name__ == "__main__":
    data, intact, redacted, synthetic, probes, output = map(Path, sys.argv[1:])
    encoder = tiktoken.get_encoding("cl100k_base")
    rows = compare(data, intact, encoder, redacted)
    rows.extend(compare(synthetic, probes, encoder))
    with output.open("x", encoding="utf8") as out:
        for row in rows:
            print(json.dumps(row), file=out)
    summarize(rows)
