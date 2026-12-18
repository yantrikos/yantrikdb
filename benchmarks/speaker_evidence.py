"""Compare speaker cues on cached rankings. No labels are used by choose().

python benchmarks/speaker_evidence.py INPUT.json ENGINE.jsonl CASCADE.jsonl OUTPUT.jsonl
"""

import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

from conversation_evidence import SLOTS, TOKENS


def cue(query):
    if re.search(r"\byou(?:'ve)?\s+(?:said|told|suggested|recommended|gave|wrote|provided|mentioned|listed|explained|shared)\b|\bdid you\b|\byour (?:answer|advice|suggestion|recommendation|response)\b", query, re.I):
        return "assistant"
    if re.search(r"\b(?:i|me|my|mine)\b", query, re.I):
        return "user"
    return None


def choose(query, roles, arm):
    roles = list(roles)
    preferred = cue(query)
    if arm == "always_user":
        preferred = "user"
    elif arm == "shuffled":
        random.Random(hashlib.sha256(query.encode()).digest()).shuffle(roles)
    elif arm == "base":
        preferred = None
    elif arm != "cue":
        raise ValueError(arm)
    order = list(range(len(roles)))
    if preferred:
        order.sort(key=lambda i: i - 4 * (roles[i] == preferred))
    return order[:SLOTS]


def evaluate(q, pool, orders, enc):
    turns = q["haystack_sessions"]
    ids = q["haystack_session_ids"]
    gold = set(q["answer_session_ids"])
    marks = {
        (i, j) for i, session in enumerate(turns)
        for j, t in enumerate(session) if t.get("has_answer")
    }
    key = q["question_id"]
    groups = []
    if "lure" in q:
        groups = ["synthetic", q["question_type"]]
    elif key.endswith("_abs"):
        groups = ["abstain"]
    elif {ids[i] for i, _ in marks} != gold:
        groups = ["inconsistent"]
    else:
        groups = [
            "aligned",
            "dev" if hashlib.sha256(key.encode()).digest()[0] < 128 else "confirmation",
            q["question_type"],
        ]
        first = pool[:SLOTS]
        if gold <= {ids[i] for i, j in first} and not gold <= {
            ids[i] for i, j in marks.intersection(first)
        }:
            groups.append("wrong_turn")
    lengths = {}
    outcomes = {}
    original_budget = None
    for method, order in orders.items():
        assert sorted(order) == list(range(len(pool)))
        ranked = [pool[k] for k in order]
        roles = [turns[i][j].get("role") for i, j in ranked]
        for arm in ("base", "cue", "always_user", "shuffled"):
            picks = [ranked[k] for k in choose(q["question"], roles, arm)]
            assert len(picks) == len(set(picks)) == SLOTS
            for i, j in picks:
                if (i, j) not in lengths:
                    lengths[i, j] = len(enc.encode_ordinary(turns[i][j]["content"]))
            spend = sum(min(lengths[p], TOKENS) for p in picks)
            if arm == "base":
                budget = spend
                if method == "engine":
                    original_budget = spend

            def assess(ceiling):
                visible = set()
                for pos in picks:
                    used = min(lengths[pos], TOKENS, ceiling)
                    ceiling -= used
                    if used == lengths[pos] and pos in marks:
                        visible.add(ids[pos[0]])
                return bool(gold) and gold <= visible

            outcomes[method + "/" + arm] = dict(
                complete=assess(spend),
                matched=assess(budget),
                engine_budget=assess(original_budget),
                reached=bool(gold) and gold <= {ids[i] for i, j in marks.intersection(picks)},
                lure=tuple(q.get("lure", ())) in picks,
                exposed=bool(marks.intersection(picks)),
                tokens=spend,
            )
    return dict(id=key, groups=groups, cue=cue(q["question"]), outcomes=outcomes)


def main():
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    enc = tiktoken.get_encoding("cl100k_base")
    times = []
    sums = defaultdict(Counter)
    with (
        Path(sys.argv[2]).open(encoding="utf8") as original,
        Path(sys.argv[3]).open(encoding="utf8") as cascade,
        Path(sys.argv[4]).open("x", encoding="utf8") as out,
    ):
        for q, line, second in zip(data, original, cascade, strict=True):
            row, scored = json.loads(line), json.loads(second)
            assert row["id"] == scored["id"] == q["question_id"]
            times.append(scored["ms"])
            pool = [(i, j) for i, j, _ in row["hits"]]
            arms = {"engine": range(len(pool)), "cascade": scored["order"]}
            result = evaluate(q, pool, arms, enc)
            print(json.dumps(result), file=out)
            for group in result["groups"]:
                for name, values in result["outcomes"].items():
                    count = sums[group, name]
                    count.update(values)
                    count["n"] += 1
                    base = result["outcomes"][name.split("/")[0] + "/base"]
                    if base["complete"] != values["complete"]:
                        count["gain" if values["complete"] else "loss"] += 1
    print("ms median", round(statistics.median(times), 2))
    fields = "n complete matched engine_budget reached gain loss lure exposed".split()
    print("group method", *fields, "tokens")
    for (group, name), c in sorted(sums.items()):
        print(group, name, *(c[k] for k in fields), round(c["tokens"] / c["n"], 1))


if __name__ == "__main__":
    main()
