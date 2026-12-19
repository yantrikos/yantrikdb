"""Measure a guessed conversation day separately from using a known one."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb.episode import _expand_turns, _neighbors, _pack_turns, _select

from coverage_replay import calendar_window, dated_histories, score
from model_episode import factory
from temporal_expansion import dataset, eligibility, populate, visible
from turn_pairs import choose_scored, eligible, score_turns
from turn_transfer import read


def predict(days, scores, allowed):
    """Return three day guesses in original rank order on ties."""
    choices = dict.fromkeys(("first", "strong", "vote"), days[0])
    by_day = defaultdict(list)
    for day, value, use in zip(days, scores, allowed):
        if use:
            by_day[day].append(value)
    if not by_day:
        return choices, False
    choices["strong"] = max(by_day, key=lambda day: max(by_day[day]))
    votes = {day: sum(s * w for s, w in zip(sorted(values, reverse=True), (1., .5, .25)))
             for day, values in by_day.items()}
    winner = choices["vote"] = max(votes, key=votes.get)
    second = max((v for day, v in votes.items() if day != winner), default=0.)
    return choices, winner == choices["strong"] and votes[winner] >= 1.25 * second


def prefer(pool, lengths, scores, allowed, days, guess):
    if not scores:
        return pool[:8]
    values = [s + 1.5 if ok and d == guess else s for s, ok, d in zip(scores, allowed, days)]
    return choose_scored(pool, lengths, values, allowed)


def preserve_sessions(original, proposed, *, single=False):
    """Keep the original if any represented session would disappear."""
    if single and len({r["rid"] for r in proposed} - {r["rid"] for r in original}) > 1:
        return original
    retained = {r["metadata"]["session_id"] for r in proposed}
    if any(r["metadata"]["session_id"] not in retained for r in original):
        return original
    return proposed


def candidates(db, q, now, index, costs):
    vec = db.embed(q)
    cache = {}

    def fetch(bounds):
        if bounds not in cache:
            hits = db.recall(query=q, query_embedding=vec, top_k=40, namespace="default",
                             skip_reinforce=True, expand_entities=False, time_window=bounds)
            if any(not bounds[0] <= r["created_at"] <= bounds[1] for r in hits):
                raise ValueError("outside requested window")
            cache[bounds] = [dict(r, rid=index[r["rid"]]) for r in eligible(hits, "default")]
        return cache[bounds]

    base = fetch((0., now))
    if len(base) != 40:
        raise ValueError("expected full first search")
    pool, links = _expand_turns(base, fetch)
    baseline = _select(pool, q, costs.__getitem__, voice=True, links=links)
    return base, pool, baseline, fetch, len(cache)


def evaluate(data, make_db, enc, method):
    totals = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions, clock in data:
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        costs = {texts[i]: n for i, n in lengths.items()}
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
                base, pool, old, fetch, calls = candidates(db, q, now, index, costs)
                base_days = [days[r["rid"]] for r in base]
                predictions, confident = predict(base_days, *score_turns(q, base))
                guess = predictions[method]
                day_pool = fetch(guess)
                hard = _select(day_pool, q, costs.__getitem__, voice=True,
                               links=_neighbors(day_pool))
                scores, allowed = score_turns(q, pool)
                soft = prefer(pool, lengths, scores, allowed, [days[r["rid"]] for r in pool], guess)
                use = confident and guess == predictions["vote"]
                picks = dict(prior=old, hard=hard, soft=soft, guarded=soft if use else old)
                for name in ("soft", "guarded"):
                    picks[name + "_keep"] = preserve_sessions(old, picks[name])
                    picks[name + "_single"] = preserve_sessions(old, picks[name], single=True)
                if calls > 3 or len(pool) > 80 or soft[:3] != base[:3]:
                    raise ValueError("invalid search budget or ordering")
                baseline = [r["rid"] for r in old]
                budget = visible([r["rid"] for r in base[:8]], lengths)[1]
                original_cap = {r["rid"] for r in _pack_turns(old, costs.__getitem__, 240)}
                ref_days = {days[i] for i in refs}
                groups = ["all", "one" if len(ref_days) == 1 else "many",
                          "correct" if ref_days == {guess} else "partial" if guess in ref_days else "wrong"]
                if len({meta[i]["session_id"] for i in refs}) > 1:
                    groups.append("multi")
                if use:
                    groups.append("guard")
                if len(ref_days) == 1:
                    for name, prediction in predictions.items():
                        totals["accuracy"][name].update(n=1, correct=int(prediction in ref_days))
                for name, rows in picks.items():
                    ids = [r["rid"] for r in rows]
                    if len(ids) > 8 or len(set(ids)) != len(ids):
                        raise ValueError("invalid selection")
                    if name != "hard" and (len(ids) != 8 or visible(ids, lengths)[1] > budget):
                        raise ValueError("text allowance exceeded")
                    packed = {r["rid"] for r in _pack_turns(rows, costs.__getitem__, 240)}
                    for g in groups:
                        c = totals[g][name]
                        score(c, ids, baseline, refs, lengths, meta)
                        c.update(capped=int(refs <= packed), changed=int(ids != baseline),
                                 cap_gain=int(refs <= packed and not refs <= original_cap),
                                 cap_loss=int(refs <= original_cap and not refs <= packed))
        finally:
            db.close()
    return totals


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--method", choices=["first", "strong", "vote"], required=True)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard")
    part = slice(args.index, None, args.shards)
    locomo = args.split in ("dev", "held")
    samples = dataset(args.source, args.split) if locomo else read(args.source, args.split == "remainder")
    print(json.dumps(evaluate(dated_histories(samples[part], locomo), factory(args.cache, "base"),
                              tiktoken.get_encoding("cl100k_base"), args.method)))
