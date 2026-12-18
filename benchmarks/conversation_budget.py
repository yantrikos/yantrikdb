"""Exploratory context ceiling sensitivity. No changes to ranking or the engine.

python benchmarks/conversation_budget.py INPUT.json RANKS.jsonl
"""

import collections
import json
import sys
from pathlib import Path

import tiktoken

from conversation_evidence import SLOTS, TOKENS, choices


def allocate(lengths, policy, budget=SLOTS * TOKENS):
    """Reserve equal shares, then distribute unused space without changing rank."""
    if not lengths:
        return []
    cap = budget // len(lengths)
    amounts = [min(n, cap) for n in lengths]
    spare = budget - sum(amounts)
    if policy == "fixed":
        return amounts
    if policy == "rank":
        for i, n in enumerate(lengths):
            take = min(spare, n - amounts[i])
            amounts[i] += take
            spare -= take
        return amounts
    if policy != "fair":
        raise ValueError(policy)
    while spare:
        pending = [i for i, n in enumerate(lengths) if amounts[i] < n]
        if not pending:
            break
        share = max(1, spare // len(pending))
        for i in pending:
            take = min(share, spare, lengths[i] - amounts[i])
            amounts[i] += take
            spare -= take
    return amounts


def main():
    encoder = tiktoken.get_encoding("cl100k_base")
    dataset = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    totals = collections.defaultdict(collections.Counter)
    breakdown = collections.Counter()
    with Path(sys.argv[2]).open(encoding="utf8") as cache:
        for q, line in zip(dataset, cache, strict=True):
            row = json.loads(line)
            assert row["id"] == q["question_id"]
            if row["id"].endswith("_abs"):
                continue
            turns = q["haystack_sessions"]
            ids = q["haystack_session_ids"]
            gold = set(q["answer_session_ids"])
            if gold != {
                ids[i] for i, s in enumerate(turns) if any(t.get("has_answer") for t in s)
            }:
                continue
            arms = choices(turns, q["haystack_dates"], row["hits"])
            counts = {
                pos: len(encoder.encode_ordinary(turns[pos[0]][pos[1]]["content"]))
                for pos in set().union(*arms.values())
            }
            for arm, slots in arms.items():
                assert len(slots) == SLOTS
                lengths = [counts[p] for p in slots]
                base = allocate(lengths, "fixed")
                for policy in ("fixed", "fair", "rank"):
                    allocated = allocate(lengths, policy)
                    if policy != "fixed":
                        assert sum(allocated) == min(sum(lengths), SLOTS * TOKENS)
                    assert all(b <= a <= n for b, a, n in zip(base, allocated, lengths))
                    covered = {
                        ids[i]
                        for (i, j), size in zip(slots, allocated)
                        if turns[i][j].get("has_answer") and size == counts[i, j]
                    }
                    if arm == "global" and policy == "fixed":
                        reached = {
                            ids[i] for i, j in slots if turns[i][j].get("has_answer")
                        }
                        if gold <= covered:
                            breakdown["complete"] += 1
                        elif gold <= reached:
                            breakdown["clipping"] += 1
                        elif gold <= {ids[i] for i, j in slots}:
                            breakdown["wrong_turn"] += 1
                        else:
                            breakdown["missing_session"] += 1
                    totals[arm, policy].update(
                        count=1, complete=int(gold <= covered), used=sum(allocated)
                    )
    print("Global fixed", dict(breakdown))
    print("arm policy n complete mean_tokens")
    for (arm, policy), total in totals.items():
        print(arm, policy, total["count"], total["complete"],
              round(total["used"] / total["count"], 1))


if __name__ == "__main__":
    main()
