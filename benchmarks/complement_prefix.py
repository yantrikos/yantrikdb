"""Exploratory check of promoting a turn from another session within an existing eight."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

import tiktoken

from complement import CUES, ordered
from confidence_score import load, positions, read_cache
from widen_score import evaluate


def promote(query, head, *, slot=2):
    """An occurrence ID must be known. Preserve membership and all other relative ranks."""
    if not 2 <= slot <= 8:
        raise ValueError("choose a slot from 2 through 8")
    if len(head) <= slot or head[0][0] is None or not CUES.search(query):
        return head
    for i, (session, _) in enumerate(head[1:8], 1):
        if session is None:
            return head
        if session != head[0][0]:
            if i < slot:
                return head
            return head[:slot - 1] + [head[i]] + head[slot - 1:i] + head[i + 1:]
    return head


def main(path, cache):
    digest, data = load(path)
    scores = read_cache(cache, digest)
    enc = tiktoken.get_encoding("cl100k_base")
    totals = defaultdict(Counter)
    for q in data:
        row = scores[q["question_id"]]
        base = ordered(row, positions(q, row))[:8]
        moved = promote(q["question"], base)
        fourth = promote(q["question"], base, slot=4)
        if fourth[:3] != base[:3]:
            raise ValueError("displaced a protected result")
        if set(moved) != set(base) or len(moved) != len(base):
            raise ValueError("changed membership")
        for k in range(2, 9):
            expected = base if k < 4 else moved
            if set(fourth[:k]) != set(expected[:k]):
                raise ValueError("fourth-slot policy changed unexpected positions")
            picks = {"baseline": base[:k], "move": moved[:k], "fourth": fourth[:k]}
            groups, arms = evaluate(q, {"picks": picks}, enc, protected=1)
            a = arms["baseline"]
            for policy in ("move", "fourth"):
                b = arms[policy]
                for group in groups:
                    totals[group, k, policy].update(
                        n=1, changed=b["changed"], original=a["complete"], moved=b["complete"],
                        strict=b["strict"], gained=b["complete"] and not a["complete"],
                        lost=a["complete"] and not b["complete"],
                        gained_any=b["visible"] and not a["visible"],
                        lost_any=a["visible"] and not b["visible"],
                        strict_gained=b["strict"] and not a["strict"],
                        strict_lost=a["strict"] and not b["strict"],
                    )
    columns = "n changed original moved strict gained lost gained_any lost_any strict_gained strict_lost".split()
    print("group policy k", *columns)
    for group in ("aligned", "confirmation", "abstain"):
        for policy in ("move", "fourth"):
            for k in range(2, 9):
                print(group, policy, k, *(totals[group, k, policy][c] for c in columns))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
