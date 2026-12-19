"""Test a wider response at the same adaptive text ceiling and search cost."""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb.episode import _extra_turns, _neighbors, _pack_turns, _select, _topic

from conversation_chain import fill
from coverage_replay import calendar_window, dated_histories
from inferred_day import candidates
from model_episode import factory
from temporal_expansion import dataset, eligibility, populate
from turn_pairs import score_turns
from turn_transfer import read


def assess(totals, q, rows, costs, refs, meta, days):
    ids = [r["rid"] for r in rows]
    index = {rid: i for i, rid in enumerate(ids)}
    sizes = [costs[r["text"]] for r in rows]
    scores, allowed = score_turns(q, rows)
    speakers = [r["metadata"]["speaker"].casefold() for r in rows]
    named, _ = _topic(q, speakers, lambda t: t)
    if not named and "user" in speakers and "assistant" in speakers and re.search(r"\b(i|my|me|mine)\b", q, re.I):
        named.add("user")
    links = _neighbors(rows)
    prefix = _select(rows, q, costs.__getitem__, voice=True, links=links, adaptive_limits=(240, 304))
    extended = _select(rows, q, costs.__getitem__, voice=True, links=links, extended=True)
    base = [index[r["rid"]] for r in prefix]
    space = 304 - sum(sizes[i] for i in base)
    ranked = sorted((i for i, ok in enumerate(allowed) if ok), key=lambda i: -scores[i])
    sessions = [r["metadata"]["session_id"] for r in rows]
    anchor = next((i for i in ranked if i in base), None)
    distant = [i for i in ranked if anchor is not None and sessions[i] != sessions[anchor]]
    strong = [i for i in ranked if scores[i] >= 0.8 * scores[ranked[0]]]

    def append(order):
        return fill(base, [i for i in order if sizes[i] <= 256], sizes, len(base) + 4, 304)

    picks = dict(adaptive=base, strong=append(strong), score=append(ranked), distant=append(distant),
                 alternate=base + _extra_turns(base, scores, allowed, speakers, named, sizes, space),
                 extended=[index[r["rid"]] for r in _pack_turns(extended, costs.__getitem__, 304)])
    actual = _select(rows, q, costs.__getitem__, voice=True, links=links,
                     adaptive_limits=(240, 304), extended=True)
    if [index[r["rid"]] for r in actual] != picks["score"]:
        raise ValueError("engine differs from score-order replay")
    groups = ["all"]
    if len({days[i] for i in refs}) > 1:
        groups.append("days")
    old = {ids[i] for i in base}
    control = {ids[i] for i in picks["extended"]}
    for name, pick in picks.items():
        tokens = sum(sizes[i] for i in pick)
        if tokens > 304 or len(pick) > 12 or len(pick) != len(set(pick)):
            raise ValueError("invalid selection")
        if name != "extended" and pick[:len(base)] != base:
            raise ValueError("lost prefix")
        shown = {ids[i] for i in pick}
        for group in groups:
            c = totals[group][name]
            c.update(n=1, complete=refs <= shown, any=bool(refs & shown),
                     at10=refs <= {ids[i] for i in pick[:10]}, tokens=tokens,
                     changed=pick != base, added=len(shown - old), cited=len((shown - old) & refs),
                     won=refs <= shown and not refs <= control, lost=refs <= control and not refs <= shown)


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
                _, rows, _, _, calls = candidates(db, q, now, index, costs)
                if calls > 3:
                    raise ValueError("unexpected baseline reads")

                assess(totals, q, rows, costs, refs, meta, days)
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
