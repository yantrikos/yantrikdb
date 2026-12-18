"""Compare original and context-preserving negative controls at fixed cutoffs."""

import sys
from collections import Counter
from pathlib import Path

from confidence_policy import calibrate, choose
from confidence_score import bootstrap, development, load, positions, read_cache, vectors


def actions(row, cutoffs):
    picks, triggers = choose(*vectors(row), cutoffs)
    return dict(triggers, strict_swap=set(picks["strict_swap"]) != set(picks["baseline"]))


def validate_redaction(q, row):
    for i, j in positions(q, row):
        if q["haystack_sessions"][i][j].get("has_answer"):
            raise ValueError("marked answer leaked into the redacted pool")


def run(path, original, redacted):
    digest, questions = load(path)
    by_id = {q["question_id"]: q for q in questions}
    whole = read_cache(original, digest)
    turns = read_cache(redacted, digest)
    for key, row in whole.items():
        positions(by_id[key], row, negative=True)
    dev = [vectors(row) for key, row in whole.items() if development(key)]
    if (len(dev) != 217 or len(turns) != 221
            or set(turns) != {key for key in whole if not development(key)}):
        raise ValueError("stress test does not match the confirmation split")
    cutoffs = calibrate(dev)
    pairs = []
    context = Counter()
    for key, row in turns.items():
        validate_redaction(by_id[key], row)
        before, after = actions(whole[key], cutoffs), actions(row, cutoffs)
        pairs.append((before, after))
        # Post-hoc localization only. Never feed support labels to the policy.
        if after["model"] and not before["model"]:
            q = by_id[key]
            idx = max(range(len(row["scores"])), key=row["scores"].__getitem__)
            i, j, _ = row["hits"][idx]
            turns = q["haystack_sessions"][i]
            context["new"] += 1
            context["support_session"] += q["haystack_session_ids"][i] in q["answer_session_ids"]
            context["immediate_neighbor"] += any(
                0 <= k < len(turns) and turns[k].get("has_answer", False)
                for k in (j - 1, j + 1)
            )
    print("New model triggers by winning position", dict(context))
    print("policy whole_session marked_only newly_active inactive_now paired_difference_pp_95")
    for policy in pairs[0][0]:
        a = [x[policy] for x, _ in pairs]
        b = [y[policy] for _, y in pairs]
        deltas = [y - x for x, y in zip(a, b)]
        print(policy, sum(a), sum(b), deltas.count(1), deltas.count(-1), bootstrap(deltas))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
