"""Replay the fixed-budget episode experiment. Save aggregates only."""

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from episode_select import clues, message, pools, retrieve, select
from temporal_expansion import assess, dataset, populate, read_turns


def evaluate(sample, enc):
    from yantrikdb import YantrikDB

    conversation = sample["conversation"]
    texts, ages = read_turns(conversation)
    lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
    turns = {r["dia_id"]: message(r["speaker"], k, r["text"], lengths[r["dia_id"]])
             for k, rows in conversation.items() if re.fullmatch(r"session_\d+", k)
             for r in rows}
    roster = {doc.speaker for doc in turns.values()}
    db = YantrikDB.with_default(":memory:")
    now = float(int(time.time()))
    try:
        index = populate(db, texts, {i: now - a for i, a in ages.items()})
        for qa in sample["qa"]:
            def search(text, n):
                return [index[rid] for rid in retrieve(db, text, n, now, "default")]

            q = qa["question"]
            started = time.perf_counter()
            base = search(q, 40)
            t1 = time.perf_counter()
            deep = search(q, 80)
            t2 = time.perf_counter()
            named, topic, queries = clues(q, roster)
            t3 = time.perf_counter()
            extra = [search(c, 20) for c in queries]
            t4 = time.perf_counter()
            candidates = pools(base, deep, extra)
            picks = {"global": base[:8]}
            ms = {"global": t1 - started}
            for name, pool in candidates.items():
                t = time.perf_counter()
                picks[name] = select(base, pool, turns, named, topic)
                ms[name] = ms["global"] + (t3 - t2) + (time.perf_counter() - t)
            ms["depth"] += t2 - t1
            ms["split"] += t4 - t3
            picks["no_speaker"] = select(base, base, turns, named, topic, speakers=False)
            for name in ("single", "depth", "split"):
                key = "plain_" + name
                candidates[key] = candidates[name]
                start = time.perf_counter()
                picks[key] = select(base, candidates[name], turns, named, topic, complement=False)
                ms[key] = ms["global"] + (t3 - t2) + (time.perf_counter() - start)
            ms["plain_depth"] += t2 - t1
            ms["plain_split"] += t4 - t3
            picks["plain_no_speaker"] = select(base, base, turns, named, topic,
                                                speakers=False, complement=False)
            group, old, scores = assess(qa, picks, lengths, ages)
            for name, ids in picks.items():
                if (ids[:3] != base[:3] or len(ids) != len(set(ids)) or len(ids) != len(base[:8])
                        or scores[name]["tokens"] > scores["global"]["tokens"]
                        or not set(ids) <= set(candidates.get(name, base))):
                    raise ValueError("invalid selection")
            refs = set(qa.get("evidence", []))
            multi = group == "eligible" and len({turns[i].session for i in refs}) > 1
            yield group, multi, old, scores, candidates, picks, refs, ms, len(queries)
    finally:
        db.close()


def summarize(samples, enc):
    groups = Counter()
    totals = defaultdict(lambda: defaultdict(Counter))
    times = defaultdict(list)
    histories = []
    for sample in samples:
        counts = Counter()
        for group, multi, old, scores, candidates, picks, refs, ms, n in evaluate(sample, enc):
            groups[group] += 1
            if group != "eligible":
                continue
            counts["questions"] += 1
            for name, seconds in ms.items():
                times[name].append(seconds * 1000)
            for name, row in scores.items():
                counts[name] += row["complete"]
                for sub in ["eligible"] + (["multi"] if multi else []) + (["older"] if old else []):
                    out = totals[sub][name]
                    out["n"] += 1
                    out["coverage"] += refs <= set(candidates.get(name, candidates["single"]))
                    out["changed"] += picks[name] != picks["global"]
                    out["tokens"] += row["tokens"]
                    out["calls"] += 1 + (n if name.endswith("split") else int(name.endswith("depth")))
                    for metric in ("complete", "any"):
                        out[metric] += row[metric]
                        for control in ("global", "single", "plain_single"):
                            before = scores[control][metric]
                            out[f"{metric}_win_{control}"] += row[metric] and not before
                            out[f"{metric}_loss_{control}"] += before and not row[metric]
        histories.append(counts)
    return dict(groups=groups, totals=totals, histories=histories,
                median_ms={k: round(statistics.median(v), 2) for k, v in times.items()})


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held"])
    args = parser.parse_args()
    stats = summarize(dataset(args.source, args.split), tiktoken.get_encoding("cl100k_base"))
    print(json.dumps(stats, indent=2))
