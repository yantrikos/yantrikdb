"""Score the frozen experiment. Model features never include dates, IDs or labels."""

import hashlib
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import tiktoken

from confidence_policy import calibrate, choose
from widen_score import evaluate, parse


def development(key):
    return hashlib.sha256(key.encode()).digest()[0] < 128


def read_cache(path, digest):
    result = {}
    with path.open(encoding="utf8") as data:
        for line in data:
            row = json.loads(line)
            if (digest != row["sha256"] or row["id"] in result
                    or row["model"] != "ms-marco-MiniLM-L6-v2@int8-128w32"):
                raise ValueError("mismatched dataset, repeated ID or unexpected scoring model")
            result[row["id"]] = row
    return result


def vectors(row):
    return [s for _, _, s in row["hits"]], row["scores"]


def positions(q, row, negative=False):
    pool = [(i, j) for i, j, _ in row["hits"]]
    if len(pool) > 40 or len(pool) != len(set(pool)):
        raise ValueError("invalid global pool")
    cutoff = parse(q["question_date"])
    for i, j in pool:
        if (min(i, j) < 0 or j >= len(q["haystack_sessions"][i])
                or parse(q["haystack_dates"][i]) > cutoff):
            raise ValueError("invalid or future position")
        if negative and q["haystack_session_ids"][i] in q["answer_session_ids"]:
            raise ValueError("support session in withheld pool")
    return pool


def score(q, row, neg, cutoffs, encoder):
    pool = positions(q, row)
    picks, triggers = choose(*vectors(row), cutoffs)
    selections = {k: [pool[i] for i in indices] for k, indices in picks.items()}
    groups, outcomes = evaluate(q, {"picks": selections}, encoder, protected=0)
    result = dict(id=row["id"], groups=groups, outcomes=outcomes, triggers=triggers)
    if ("aligned" in groups) != (neg is not None):
        raise ValueError("paired negative missing or outside cohort")
    if neg is not None:
        positions(q, neg, negative=True)
        alt, flags = choose(*vectors(neg), cutoffs)
        result["negative_triggers"] = flags
        result["negative_change"] = {
            name: set(order) != set(alt["baseline"]) for name, order in alt.items()
        }
    return result


def bootstrap(deltas):
    # Resample whole questions, keeping both arms together.
    rng = random.Random(291)
    n = len(deltas)
    samples = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(5000))
    return [round(100 * samples[i], 1) for i in (125, 4874)]


def report(rows):
    arms = list(rows[0]["outcomes"])
    print("group n arm complete strict gained lost changed negative_changed visible new_visible lost_visible lure new_lure")
    for group in ("aligned", "dev", "confirmation", "knowledge-update", "no_future",
                  "abstain", "synthetic", "missing"):
        subset = [r for r in rows if group in r["groups"]]
        if not subset:
            continue
        for name in arms:
            a = [r["outcomes"]["baseline"] for r in subset]
            b = [r["outcomes"][name] for r in subset]

            def total(field):
                return sum(r[field] for r in b)

            def new(field, before=a, after=b):
                return sum(y[field] and not x[field] for x, y in zip(before, after))

            negative = [r["negative_change"][name] for r in subset if "negative_change" in r]
            print(group, len(subset), name, total("complete"), total("strict"), new("complete"),
                  new("complete", b, a), total("changed"), sum(negative) if negative else "-",
                  total("visible"), new("visible"), new("visible", b, a), total("lure"), new("lure"))

    hold = [r for r in rows if "confirmation" in r["groups"]]
    if hold:
        for name in ("model", "engine", "both", "strict_swap"):
            if name == "strict_swap":
                a = [r["outcomes"][name]["changed"] for r in hold]
                b = [r["negative_change"][name] for r in hold]
            else:
                a = [r["triggers"][name] for r in hold]
                b = [r["negative_triggers"][name] for r in hold]
            print("paired", name, "intact", sum(a), "withheld", sum(b),
                  "difference 95% interval in pp", bootstrap([x-y for x, y in zip(a, b)]))
        for name in ("full", "model", "strict_swap"):
            print("coverage difference vs baseline in pp", name, bootstrap([
                r["outcomes"][name]["complete"] - r["outcomes"]["baseline"]["complete"]
                for r in hold
            ]))


def load(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = json.loads(path.read_text(encoding="utf8"))
    return digest, data


def main(path, positives, negatives, probes, probe_cache, output):
    digest, questions = load(path)
    pos = read_cache(positives, digest)
    neg = read_cache(negatives, digest)
    dev = [vectors(row) for key, row in neg.items() if development(key)]
    if len(dev) != 217 or len(neg) != 438 or not neg.keys() <= pos.keys():
        raise ValueError("unexpected calibration split")
    cutoffs = calibrate(dev)
    print(asdict(cutoffs))
    synth_digest, synthetic = load(probes)
    syn = read_cache(probe_cache, synth_digest)
    enc = tiktoken.get_encoding("cl100k_base")
    rows = []
    for qs, scores, paired in [(questions, pos, neg), (synthetic, syn, {})]:
        if len(scores) != len(qs) or set(scores) != {q["question_id"] for q in qs}:
            raise ValueError("incomplete cache")
        for q in qs:
            key = q["question_id"]
            rows.append(score(q, scores[key], paired.get(key), cutoffs, enc))
    with output.open("x", encoding="utf8") as out:
        for row in rows:
            print(json.dumps(row), file=out)
    report(rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
