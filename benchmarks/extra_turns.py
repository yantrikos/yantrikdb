"""Compare bounded extensions of an unchanged episode result with the same searches."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb.episode import _neighbors, _pack_turns, _select

from coverage_replay import calendar_window, dated_histories, score
from inferred_day import candidates
from model_episode import factory
from temporal_expansion import dataset, eligibility, populate, visible
from turn_pairs import score_turns
from turn_transfer import read


def append_in_order(original, order, sizes, limit):
    result = original.copy()
    for i in order:
        if i not in result and 0 < sizes[i] <= min(256, limit):
            result.append(i)
            limit -= sizes[i]
            if len(result) == 12:
                break
    return result


def relax(original, scores, allowed, sizes):
    result = original.copy()
    credit = 32 + sum(min(n, 256) for n in sizes[:8]) - sum(min(sizes[i], 256) for i in result)
    for _ in range(5):
        best = None
        gain = 0.
        for slot in range(3, 8):
            old = result[slot]
            for i, ok in enumerate(allowed):
                if not ok or i in result or sizes[i] > min(256, min(256, sizes[old]) + credit):
                    continue
                if scores[i] - scores[old] > gain:
                    best, gain = (slot, i), scores[i] - scores[old]
        if best is None:
            break
        slot, i = best
        credit += min(sizes[result[slot]], 256) - sizes[i]
        result[slot] = i
    return result


def selections(q, rows, original, costs):
    pos = {r["rid"]: i for i, r in enumerate(rows)}
    sizes = [costs[r["text"]] for r in rows]
    before = [pos[r["rid"]] for r in original]
    scores, allowed = score_turns(q, rows)
    ranked = sorted((i for i, ok in enumerate(allowed) if ok), key=lambda i: -scores[i])
    yield "prior", original
    for limit in (128, 512):
        for name, order in (("pool", range(len(rows))), ("score", ranked)):
            indices = append_in_order(before, order, sizes, limit)
            yield name + str(limit), [rows[i] for i in indices]
    yield "relax32", [rows[i] for i in relax(before, scores, allowed, sizes)]
    # Histories have unique session positions. Recreate their edges from the pool.
    extended = _select(rows, q, costs.__getitem__, voice=True, links=_neighbors(rows), extended=True)
    if extended[:8] != original or len(extended) > 12:
        raise ValueError("original selection changed")
    yield "extended", extended


def evaluate(data, make_db, enc):
    totals = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions, clock in data:
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        costs = {texts[i]: n for i, n in lengths.items()}
        now = float(int(time.time()))
        created = {i: now - age for i, age in ages.items()}
        db = make_db()
        try:
            index = populate(db, texts, created, metadata=meta)
            for qa in questions:
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                q = qa["question"]
                _, rows, original, _, calls = candidates(db, q, now, index, costs)
                baseline = [r["rid"] for r in original]
                cap = _pack_turns(original, costs.__getitem__, 240)
                groups = ["all"]
                if len({meta[i]["session_id"] for i in refs}) > 1:
                    groups.append("multi")
                if len({calendar_window(created[i], now, clock) for i in refs}) > 1:
                    groups.append("days")
                for method, picked in selections(q, rows, original, costs):
                    ids = [r["rid"] for r in picked]
                    extra = ids[8:]
                    added = sum(lengths[i] for i in extra)
                    packed = _pack_turns(picked, costs.__getitem__, 240)
                    if calls > 3 or len(set(ids)) != len(ids) or ids[:3] != baseline[:3]:
                        raise ValueError("invalid selection")
                    if method != "relax32" and (packed[:len(cap)] != cap or ids[:8] != baseline):
                        raise ValueError("prefix mismatch")
                    if added > (128 if method.endswith("128") else 512) or any(
                            not 0 < lengths[i] <= 256 for i in extra):
                        raise ValueError("invalid extension")
                    for g in groups:
                        c = totals[g][method]
                        score(c, ids, baseline, refs, lengths, meta)
                        c.update(at10=int(refs <= visible(ids[:10], lengths)[0]),
                                 capped=int(refs <= {r["rid"] for r in packed}),
                                 calls=calls, added=len(extra), cited=len(refs.intersection(extra)),
                                 extra_tokens=added)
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
