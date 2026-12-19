"""Measure conversational recall with and without an ideal timestamp hint."""

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from yantrikdb.episode import _stemmer, _topic, recall_episode

from model_episode import factory
from temporal_expansion import DAY, dataset, eligibility, populate, visible
from topic_probe import compare
from turn_pairs import score_turns
from turn_replay import histories
from turn_transfer import date, history, read

POLICIES = [p + "_" + f for p in ("two", "topic") for f in ("words", "sessions", "both")]


def classify(pool, selected, refs, lengths, meta):
    """Classify misses after selection. Ignore score and admission for the ceiling."""
    shown, _ = visible(selected, lengths)
    if refs <= shown:
        return "complete"
    if not {meta[i]["session_id"] for i in refs} <= {meta[i]["session_id"] for i in pool}:
        return "session"
    if not refs <= set(pool):
        return "turn"
    if any(lengths[i] > 256 for i in refs):
        return "long"
    required = refs.union(pool[:3])
    if len(required) > 8:
        return "prefix"
    budget = sum(min(256, lengths[i]) for i in pool[:8])
    mandatory = sum(min(256, lengths[i]) for i in required)
    fillers = sorted(min(256, lengths[i]) for i in pool if i not in required)
    if mandatory + sum(fillers[:8 - len(required)]) > budget:
        return "budget"
    return "selection"


def replace_one(chosen, scores, allowed, costs, features):
    """Reward each distinct feature once. Break ties by slot and then rank."""
    credit = sum(min(n, 256) for n in costs[:8]) - sum(min(costs[i], 256) for i in chosen)
    best = chosen
    gain = 0.
    for slot in range(3, 8):
        old = chosen[slot]
        rest = set().union(*(features[j] for j in chosen if j != old))
        removed = len(features[old] - rest)
        for i, score in enumerate(scores):
            if i in chosen or not allowed[i] or costs[i] > min(256, min(costs[old], 256) + credit):
                continue
            delta = score - scores[old] + 1.5 * (len(features[i] - rest) - removed)
            if delta > gain:
                gain = delta
                best = chosen[:slot] + [i] + chosen[slot + 1:]
    return best


def complementary(q, rows, chosen, lengths, policies):
    scores, allowed = score_turns(q, rows)
    if not scores:
        return {name: chosen for name in policies}
    stem = lru_cache(maxsize=2048)(_stemmer().stem)
    names = [r["metadata"]["speaker"] for r in rows]
    _, topic = _topic(q, (name.casefold() for name in names), stem)
    words, sessions = [], []
    for row, speaker in zip(rows, names):
        body = row["text"].removeprefix(speaker + ": ").lower()
        terms = set(stem(t) for t in re.findall(r"[^\W_]{2,}", body))
        words.append({("term", t) for t in terms & topic})
        sessions.append({("session", row["metadata"]["session_id"])})
    features = dict(words=words, sessions=sessions, both=[a | b for a, b in zip(words, sessions)])
    pos = {r["rid"]: i for i, r in enumerate(rows)}
    keep = [pos[r["rid"]] for r in chosen]
    costs = [lengths[r["rid"]] for r in rows]
    picks = {}
    for name in policies:
        result = replace_one(keep, scores, allowed, costs, features[name.split("_")[1]])
        picks[name] = [rows[i] for i in result]
    return picks


def score(c, ids, baseline, refs, lengths, meta):
    sessions = {meta[i]["session_id"] for i in refs}
    shown, tokens = visible(ids, lengths)
    original, _ = visible(baseline, lengths)
    c.update(n=1, tokens=tokens, first=int(bool(ids) and meta[ids[0]]["session_id"] in sessions),
             sessions=int(sessions <= {meta[i]["session_id"] for i in ids}))
    for key, before, after in (("complete", refs <= original, refs <= shown),
                               ("any", bool(refs & original), bool(refs & shown))):
        c[key] += after
        c[key + "_won"] += after and not before
        c[key + "_lost"] += before and not after


def dated_histories(samples, locomo):
    """Keep the dataset's clock when shifting the histories to the present."""
    for sample in samples:
        if locomo:
            conv = sample["conversation"]
            latest = max(datetime.strptime(t, "%I:%M %p on %d %B, %Y")
                         for k, t in conv.items() if re.fullmatch(r"session_\d+_date_time", k))
            data = next(histories([sample]))
        else:
            latest = max(map(date, sample["haystack_dates"]))
            data = history(sample)
        yield (*data, latest.hour * 3600 + latest.minute * 60)


def calendar_window(stamp, now, latest_clock):
    # Compute midnight in the source clock, before rebasing. Upper bound is inclusive.
    start = stamp - ((latest_clock - (now - stamp)) % DAY)
    return start, min(now, math.nextafter(start + DAY, -math.inf))


def hinted(db, q, stamp, now, index, costs, latest_clock):
    half = DAY * 3.5
    results = {}
    for label, bounds in (("stamp", (stamp, stamp)),
                          ("day", calendar_window(stamp, now, latest_clock)),
                          ("week", (stamp - half, min(now, math.nextafter(stamp + half, -math.inf))))):
        hits = recall_episode(db, q, count_tokens=costs.__getitem__, namespace="default",
                              time_window=bounds, search_session_times=True)
        results[label] = [index[r["rid"]] for r in hits]
    return results


def evaluate(data, make_db, enc, policies):
    totals = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions, latest_clock in data:
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        costs = {texts[i]: n for i, n in lengths.items()}
        db = make_db()
        now = float(int(time.time()))
        created = {i: now - a for i, a in ages.items()}
        try:
            index = populate(db, texts, created, metadata=meta)
            for qa in questions:
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                q = qa["question"]
                base, results = compare(db, q, now, index, lengths, costs, ["topic"])
                sessions = {meta[i]["session_id"] for i in refs}
                groups = ["all", "multi" if len(sessions) > 1 else "single"]
                baseline = [r["rid"] for r in results["two"][1]]
                for key, (pool, chosen, _, _) in results.items():
                    variants = [name for name in policies if name.startswith(key + "_")]
                    picks = {key: chosen}
                    if variants:
                        picks.update(complementary(q, pool, chosen, lengths, variants))
                    pool_ids = [r["rid"] for r in pool]
                    reason = classify(pool_ids, [r["rid"] for r in chosen], refs, lengths, meta)
                    for g in groups:
                        totals[g][key + "_gap"][reason] += 1
                    for name, rows in picks.items():
                        ids = [r["rid"] for r in rows]
                        if (len(ids) != 8 or len(set(ids)) != 8 or ids[:3] != baseline[:3]
                                or visible(ids, lengths)[1] > visible(pool_ids[:8], lengths)[1]):
                            raise ValueError("invalid selection")
                        for g in groups:
                            score(totals[g][name], ids, baseline, refs, lengths, meta)
                stamps = {created[i] for i in refs}
                if len(stamps) == 1:
                    hints = hinted(db, q, next(iter(stamps)), now, index, costs, latest_clock)
                    for name, ids in {"blind": baseline, **hints}.items():
                        score(totals["hint"][name], ids, baseline, refs, lengths, meta)
        finally:
            db.close()
    return totals


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard")
    part = slice(args.index, None, args.shards)
    if args.split in ("dev", "held"):
        data = dated_histories(dataset(args.source, args.split)[part], True)
    else:
        data = dated_histories(read(args.source, args.split == "remainder")[part], False)
    print(json.dumps(evaluate(data, factory(args.cache, "base"),
                              tiktoken.get_encoding("cl100k_base"), args.policies)))
