"""Replay session probes against the same candidates and diagnose missing references."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb.episode import _expand_turns, _neighbors, _pack_turns

from model_episode import factory
from temporal_expansion import assess, dataset, eligibility, populate
from turn_pairs import eligible, score_turns, select
from turn_replay import histories
from turn_transfer import history, read


def orders(q, base):
    stamps = list(dict.fromkeys(h["created_at"] for h in base))
    scores, allowed = score_turns(q, base)
    rank = {}
    links = _neighbors(base)
    for i, row in enumerate(base):
        if not scores or not allowed[i]:
            continue
        # Missing context is potentially useful only at an open edge.
        if (i, -1) in links and (i, 1) in links:
            continue
        stamp = row["created_at"]
        rank[stamp] = max(rank.get(stamp, 0), scores[i])
    focused = stamps[:2] + sorted(stamps[2:], key=lambda t: -rank.get(t, 0))
    return dict(two=stamps[:2], four=stamps[:4], six=stamps[:6],
                focus4=focused[:4], focus6=focused[:6])


def expand(base, stamps, fetch, *, fill=False):
    # Reuse production adjacency and ambiguity checks, with an explicit
    # probe schedule. Reordering the base would change protected positions.
    combined = {r["rid"]: r for r in base}
    for stamp in stamps:
        for row in fetch((stamp, stamp)):
            combined.setdefault(row["rid"], row)
    rows = list(combined.values())
    links = _neighbors(rows)
    keep = dict.fromkeys(range(len(base)))
    for i in range(len(base)):
        for side in (-1, 1):
            if (i, side) in links:
                keep[links[i, side]] = None
    if fill:
        # Spend unused candidate slots on the remainder of the same sessions.
        # Interleave timestamps, retaining their own local order.
        positions = {r["rid"]: i for i, r in enumerate(rows)}
        keys = {(r["created_at"], r["metadata"]["session_id"]) for r in base}
        groups = [fetch((s, s)) for s in stamps]
        for pos in range(max(map(len, groups), default=0)):
            for group in groups:
                if pos < len(group):
                    row = group[pos]
                    if (row["created_at"], row["metadata"]["session_id"]) in keys:
                        keep[positions[row["rid"]]] = None
    return [rows[j] for j in list(keep)[:80]]


def diagnose(base, refs, meta, positions):
    seen = {r["rid"] for r in base}
    sessions = {meta[i]["session_id"] for i in seen}
    possible = set(seen)
    for i in seen:
        key, n = meta[i]["session_id"], meta[i]["turn_index"]
        for side in (-1, 1):
            j = positions.get((key, n + side))
            if j is not None and meta[j]["speaker"] != meta[i]["speaker"]:
                possible.add(j)
    if refs <= seen:
        return "in_base"
    if not all(meta[i]["session_id"] in sessions for i in refs):
        return "missing_session"
    return "reachable" if refs <= possible else "beyond_neighbor"


def evaluate(data, make_db, enc, policies):
    totals = defaultdict(lambda: defaultdict(Counter))
    missing = defaultdict(Counter)
    runs = []
    for texts, ages, meta, questions in data:
        counts = Counter()
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        token_counts = {texts[i]: n for i, n in lengths.items()}
        positions = {(m["session_id"], m["turn_index"]): i for i, m in meta.items()}
        if len(positions) != len(meta):
            raise ValueError("ambiguous positions in corpus")
        db = make_db()
        now = float(int(time.time()))
        try:
            index = populate(db, texts, {i: now - a for i, a in ages.items()}, metadata=meta)
            for qa in questions:
                q = qa["question"]
                vec = db.embed(q)
                cache = {}

                def fetch(bounds):
                    if bounds not in cache:
                        hits = db.recall(query=q, query_embedding=vec, top_k=40, namespace="default",
                                         skip_reinforce=True, expand_entities=False, time_window=bounds)
                        cache[bounds] = [dict(r, rid=index[r["rid"]]) for r in eligible(hits, "default")]
                    return cache[bounds]

                base = fetch((0., now))
                schedules = orders(q, base)
                schedules.update(fill2=schedules["two"], fill6=schedules["six"])
                pools = {k: expand(base, schedules[k], fetch, fill=k.startswith("fill")) for k in policies}
                if pools["two"] != _expand_turns(base, fetch)[0]:
                    raise ValueError("baseline changed")
                picks = {"global": [r["rid"] for r in base[:8]]}
                packed = {}
                for name, rows in pools.items():
                    out = select(q, rows, lengths)
                    ids = [r["rid"] for r in out]
                    picks[name] = ids
                    packed[name] = {r["rid"] for r in _pack_turns(out, token_counts.__getitem__, 240)}
                    if (ids[:3] != picks["global"][:3] or len(set(ids)) != len(picks["global"])
                            or len(ids) != len(picks["global"]) or len(rows) > 80
                            or sum(lengths[i] for i in ids) > sum(lengths[i] for i in picks["global"])):
                        raise ValueError("invalid selection")
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                _, old, stats = assess(qa, picks, lengths, ages)
                multi = len({meta[i]["session_id"] for i in refs}) > 1
                reason = diagnose(base, refs, meta, positions)
                counts["n"] += 1
                for name in policies:
                    counts[name] += stats[name]["complete"]
                for g in ["all"] + (["multi"] if multi else []) + (["old"] if old else []):
                    missing[g][reason] += 1
                    for name, pool in pools.items():
                        c = totals[g][name]
                        c["n"] += 1
                        c["calls"] += 1 + len(schedules[name])
                        c["pool"] += refs <= {r["rid"] for r in pool}
                        c["tokens"] += stats[name]["tokens"]
                        for metric in ("complete", "any", "capped"):
                            a = refs <= packed["two"] if metric == "capped" else stats["two"][metric]
                            b = refs <= packed[name] if metric == "capped" else stats[name][metric]
                            c[metric] += b
                            c[metric + "_gain"] += b and not a
                            c[metric + "_loss"] += a and not b
            runs.append(counts)
        finally:
            db.close()
    return dict(missing=missing, totals=totals, runs=runs)


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--policies", nargs="+", choices=["four", "six", "focus4", "focus6", "fill2", "fill6"],
                        default=["four", "six", "focus4", "focus6"])
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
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
    print(json.dumps(evaluate(data, factory(args.cache, "base"),
                              tiktoken.get_encoding("cl100k_base"), ["two", *args.policies])))
