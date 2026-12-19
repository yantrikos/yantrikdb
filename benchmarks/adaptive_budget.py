"""Evaluate extra evidence at a bounded adaptive text budget."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb.episode import _neighbors, _pack_turns, _select
from coverage_replay import calendar_window, dated_histories
from inferred_day import candidates
from model_episode import factory
from temporal_expansion import dataset, eligibility, populate
from turn_pairs import score_turns
from turn_transfer import read


def assess(totals, q, rows, original, costs, refs, meta, days):
    ids = [r["rid"] for r in rows]
    index = {rid: i for i, rid in enumerate(ids)}
    sizes = [costs[r["text"]] for r in rows]
    prior = [index[r["rid"]] for r in original]
    scores, allowed = score_turns(q, rows)
    groups = ["all"]
    if len({meta[i]["session_id"] for i in refs}) > 1:
        groups.append("multi")
    if len({days[i] for i in refs}) > 1:
        groups.append("days")

    def pack(seq, cap):
        chosen = _pack_turns([rows[i] for i in dict.fromkeys(seq)], costs.__getitem__, cap)
        return [index[r["rid"]] for r in chosen[:8]]

    base = pack(prior, 240)
    ranked = sorted((i for i, ok in enumerate(allowed) if ok), key=lambda i: -scores[i])
    picks = {"base": base}
    for limit in (272, 304):
        picks["keep" + str(limit)] = pack(base + prior, limit)
        picks["pool" + str(limit)] = pack(base + ranked + prior, limit)
    for n in (1, 2, 3, 4, 5, 6, 8):
        picks["top" + str(n)] = pack(base + ranked[:n], 304)
    for gap in (0.5, 0.67, 0.8, 1.):
        picks["relative" + str(gap)] = pack(base + [
            i for i in ranked if scores[i] >= gap * scores[ranked[0]]], 304)
    for gap in (4, 6, 8):
        picks["floor" + str(gap)] = pack(base + [i for i in ranked if scores[i] >= gap], 304)

    # The source histories have unique positions within a session.
    actual = _select(rows, q, costs.__getitem__, voice=True, links=_neighbors(rows),
                     adaptive_limits=(240, 304))
    if [index[r["rid"]] for r in actual] != picks["relative0.8"]:
        raise ValueError("engine differs from adaptive replay")

    def covered(pick):
        return {ids[i] for i in pick}
    baseline = covered(base)
    for name, pick in picks.items():
        total = sum(sizes[i] for i in pick)
        if pick[:len(base)] != base or total > 304 or len(pick) > 8 or len(set(pick)) != len(pick):
            raise ValueError("invalid selection")
        observed = covered(pick)
        added = observed - baseline
        for g in groups:
            c = totals[g][name]
            c.update(n=1, complete=refs <= observed, any=bool(refs & observed),
                     tokens=total, extra=sum(sizes[i] for i in pick[len(base):]),
                     changed=bool(added), additions=len(added), cited=len(refs & added))
            for key in ("keep272", "keep304", "pool272", "pool304"):
                other = covered(picks[key])
                c[key + "_gain"] += refs <= observed and not refs <= other
                c[key + "_loss"] += refs <= other and not refs <= observed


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
