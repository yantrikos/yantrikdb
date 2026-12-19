"""Small budget changes with eight slots. Compare ranking and final packing separately."""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb.episode import _neighbors, _pack_turns, _select, _topic

from coverage_replay import calendar_window, dated_histories
from inferred_day import candidates
from model_episode import factory
from temporal_expansion import dataset, eligibility, populate
from turn_pairs import score_turns
from turn_transfer import read

CAPS = (240, 248, 256, 272, 304)


def exchange(old, scores, allowed, names, named, costs, headroom, *, drop_two=False):
    if not scores:
        return old
    spare = sum(min(256, n) for n in costs[:8]) - sum(min(256, costs[i]) for i in old) + headroom
    if drop_two:
        weak = sorted((i for i in old[3:] if not allowed[i]), key=lambda i: -costs[i])
        options = [weak[:n] for n in (1, 2) if len(weak) >= n]
    else:
        options = [[i] for i in sorted(old[3:], key=scores.__getitem__)]
    for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
        if i in old or not allowed[i] or costs[i] > 256 or (named and names[i] not in named):
            continue
        for removed in options:
            if (costs[i] <= spare + sum(min(256, costs[j]) for j in removed)
                    and scores[i] > sum(scores[j] for j in removed) + (0 if drop_two else 4)):
                return [i if j == removed[0] else j for j in old if j not in removed[1:]]
    return old


def assess(totals, q, rows, original, costs, refs, meta, days):
    ids = [r["rid"] for r in rows]
    index = {rid: i for i, rid in enumerate(ids)}
    sizes = [costs[r["text"]] for r in rows]
    prior = [index[r["rid"]] for r in original]
    scores, allowed = score_turns(q, rows)
    names = [r["metadata"]["speaker"].casefold() for r in rows]
    named, _ = _topic(q, names, lambda t: t)
    if not named and "user" in names and "assistant" in names and re.search(r"\b(i|my|me|mine)\b", q, re.I):
        named.add("user")
    groups = ["all"]
    if len({meta[i]["session_id"] for i in refs}) > 1:
        groups.append("multi")
    if len({days[i] for i in refs}) > 1:
        groups.append("days")

    def record(key, base, pick, *, cap=None):
        if len(pick) > 8 or len(pick) != len(set(pick)):
            raise ValueError("invalid selection")
        def visible(seq):
            return {ids[i] for i in seq if cap is not None or sizes[i] <= 256}
        def tokens(seq):
            return sum(sizes[i] if cap is not None else min(256, sizes[i]) for i in seq)
        a, b = visible(base), visible(pick)
        if cap is not None and tokens(pick) > cap:
            raise ValueError("over cap")
        for g in groups:
            c = totals[g][key]
            c.update(n=1, complete=refs <= b, won=refs <= b and not refs <= a,
                     lost=refs <= a and not refs <= b, any=bool(refs & b),
                     any_lost=bool(refs & a) and not refs & b, dropped=bool(a - b),
                     tokens=tokens(pick), added=tokens(pick) - tokens(base), turns=len(pick))

    record("prior", prior, prior)
    for extra in (0, 8, 16, 32):
        pick = exchange(prior, scores, allowed, names, named, sizes, extra)
        record("swap" + str(extra), prior, pick)
    pick = exchange(prior, scores, allowed, names, named, sizes, 0, drop_two=True)
    record("two", prior, pick)

    def pack(seq, cap):
        chosen = _pack_turns([rows[i] for i in dict.fromkeys(seq)], costs.__getitem__, cap)
        return [index[r["rid"]] for r in chosen[:8]]

    extended = _select(rows, q, costs.__getitem__, voice=True, links=_neighbors(rows), extended=True)
    if extended[:8] != original:
        raise ValueError("unexpected baseline")
    more = [index[r["rid"]] for r in extended]
    base = pack(prior, 240)
    ranked = sorted((i for i, ok in enumerate(allowed) if ok), key=lambda i: -scores[i])
    reordered = sorted(prior, key=lambda i: -scores[i]) if scores else prior
    for cap in CAPS:
        for key, seq in (("plain", prior), ("keep", base + prior), ("score", base + ranked + prior),
                         ("order", reordered), ("extended", more)):
            pick = pack(seq, cap)
            if key == "keep":
                actual = _pack_turns(original, costs.__getitem__, cap, keep=240)
                if [index[r["rid"]] for r in actual] != pick:
                    raise ValueError("packing differs from replay")
            if key in ("keep", "score") and pick[:len(base)] != base:
                raise ValueError("lost original prefix")
            record(key + str(cap), base, pick, cap=cap)


def evaluate(data, make_db, enc):
    totals = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions, clock in data:
        costs = {t: len(enc.encode_ordinary(t)) for t in texts.values()}
        now = float(int(time.time()))
        created = {i: now - age for i, age in ages.items()}
        days = {i: calendar_window(stamp, now, clock) for i, stamp in created.items()}
        db = make_db()
        try:
            index = populate(db, texts, created, metadata=meta)
            for qa in questions:
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                q = qa["question"]
                _, rows, original, _, calls = candidates(db, q, now, index, costs)
                if calls > 3:
                    raise ValueError("extra searches")
                assess(totals, q, rows, original, costs, refs, meta, days)
        finally:
            db.close()
    return totals


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard")
    locomo = args.split in ("dev", "held")
    samples = dataset(args.source, args.split) if locomo else read(args.source, args.split == "remainder")
    data = dated_histories(samples[args.index::args.shards], locomo)
    print(json.dumps(evaluate(data, factory(args.cache, "base"), tiktoken.get_encoding("cl100k_base"))))
