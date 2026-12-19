"""Joint suffix selection over the frozen episode search results."""

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb import YantrikDB

from temporal_expansion import assess, dataset, populate
from turn_pairs import eligible, extend, score_turns, select
from turn_replay import histories
from turn_transfer import history, read


def best_suffix(scores, allowed, lengths, protect):
    """For each slot count, keep only nondominated (cost, score) states."""
    if protect not in (1, 3) or len(scores) != len(allowed) or len(scores) != len(lengths):
        raise ValueError("invalid budget inputs")
    if len(scores) <= 8:
        return tuple(range(len(scores)))
    slots = 8 - protect
    budget = sum(min(n, 256) for n in lengths[protect:8])
    dp = [{} for _ in range(slots + 1)]
    dp[0][0] = (0.0, ())
    for i in range(protect, len(scores)):
        if i >= 8 and (not allowed[i] or lengths[i] > 256):
            continue
        cost = min(256, lengths[i])
        for k in range(min(slots, i - protect + 1), 0, -1):
            dest = dp[k]
            for used, (value, path) in dp[k - 1].items():
                total = used + cost
                if total <= budget and (total not in dest or value + scores[i] > dest[total][0]):
                    dest[total] = (value + scores[i], path + (i,))
            best = float("-inf")
            for used in sorted(dest):
                if dest[used][0] <= best:
                    del dest[used]
                else:
                    best = dest[used][0]
    keep = dp[slots][max(dp[slots])][1]
    # Preserve original positions of incumbents. Fill holes in candidate order.
    incoming = iter(i for i in keep if i >= 8)
    return tuple(range(protect)) + tuple(i if i in keep else next(incoming) for i in range(protect, 8))


def choose(q, rows, cost, protect):
    scores, allowed = score_turns(q, rows)
    if not scores:
        return rows[:8]
    indices = best_suffix(scores, allowed, [cost[r["rid"]] for r in rows], protect)
    return [rows[i] for i in indices]


def run(data, enc):
    totals = defaultdict(lambda: defaultdict(Counter))
    times = []
    for texts, ages, meta, questions in data:
        now = float(int(time.time()))
        db = YantrikDB.with_default(":memory:")
        try:
            index = populate(db, texts, {i: now - a for i, a in ages.items()}, metadata=meta)
            lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
            costs = {r: lengths[i] for r, i in index.items()}
            for qa in questions:
                q = qa["question"]
                vec = db.embed(q)
                raw = db.recall(query=q, query_embedding=vec, top_k=40, time_window=(0., now),
                                namespace="default", expand_entities=False, skip_reinforce=True)
                rows = extend(db, q, vec, eligible(raw, "default"), "default")
                t0 = time.perf_counter()
                picks = {"global": rows[:8], "greedy": select(q, rows, costs)}
                t1 = time.perf_counter()
                picks["joint"] = choose(q, rows, costs, 3)
                t2 = time.perf_counter()
                picks["relaxed"] = choose(q, rows, costs, 1)
                picks = {k: [index[r["rid"]] for r in v] for k, v in picks.items()}
                group, _, stats = assess(qa, picks, lengths, ages)
                for name, ids in picks.items():
                    prefix = 1 if name == "relaxed" else 3
                    initial = picks["global"]
                    if (len(set(ids)) != len(ids) or len(ids) != len(initial)
                            or ids[:prefix] != initial[:prefix]
                            or stats[name]["tokens"] > stats["global"]["tokens"]
                            or sum(lengths[i] for i in ids) > sum(lengths[i] for i in initial)):
                        raise ValueError("invalid selection")
                if group != "eligible":
                    continue
                times.append((t1 - t0, t2 - t1))
                multi = len({meta[i]["session_id"] for i in qa["evidence"]}) > 1
                for key in (("all", "multi") if multi else ("all",)):
                    for name, row in stats.items():
                        c = totals[key][name]
                        c["n"] += 1
                        c["tokens"] += row["tokens"]
                        for metric in ("complete", "any"):
                            old = stats["greedy"][metric]
                            c[metric] += row[metric]
                            c[metric + "_won"] += row[metric] and not old
                            c[metric + "_lost"] += old and not row[metric]
        finally:
            db.close()
    return dict(totals=totals, median_ms=[round(statistics.median(v) * 1000, 3) for v in zip(*times)])


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard")
    part = slice(args.index, None, args.shards)
    if args.split in ("dev", "held"):
        data = histories(dataset(args.source, args.split)[part])
    else:
        data = map(history, read(args.source, args.split == "remainder")[part])
    print(json.dumps(run(data, tiktoken.get_encoding("cl100k_base"))))
