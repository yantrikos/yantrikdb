"""Replay a topic-only search against the second exact timestamp probe."""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb.episode import _STOP, _expand_turns, _pack_turns, _select

from model_episode import factory
from session_depth import diagnose
from temporal_expansion import assess, dataset, eligibility, populate
from turn_pairs import eligible, score_turns, select
from turn_replay import histories
from turn_transfer import history, read

POLICIES = ["topic", "topic_rank", "named", "named_rank"]


def cue(query, names, *, keep_names=False):
    body = query
    for name in sorted(set(names), key=lambda s: (-len(s), s)):
        if name.strip():
            body = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", body, flags=re.I)

    def content(text):
        return [w for w in re.findall(r"[^\W_]{2,}", text) if w.casefold() not in _STOP]

    words = content(body)
    if not words:
        return ""
    return " ".join(content(query) if keep_names else words)


def merge(base, hits):
    rows = {r["rid"]: r for r in base}
    for hit in hits:
        rows.setdefault(hit["rid"], hit)
    return list(rows.values())[:80]


def compare(db, q, now, index, lengths, token_counts, policies):
    cache, vectors = {}, {}
    window = (0., now)

    def fetch(bounds, query=q):
        key = query, bounds
        if key not in cache:
            if query not in vectors:
                vectors[query] = db.embed(query)
            hits = db.recall(query=query, query_embedding=vectors[query], top_k=40,
                             namespace="default", skip_reinforce=True,
                             expand_entities=False, time_window=bounds)
            cache[key] = [dict(r, rid=index[r["rid"]]) for r in eligible(hits, "default")]
        return cache[key]

    base = fetch(window)
    if len(base) != 40:
        raise ValueError("expected a full pool")
    original, links = _expand_turns(base, fetch)
    out = _select(original, q, token_counts.__getitem__, voice=True, links=links)
    if out != select(q, original, lengths):
        raise ValueError("baseline differs from package")
    baseline = original, out, len(cache), 1
    results = {"two": baseline}
    first = base[0]["created_at"]
    near, _ = _expand_turns(base, lambda w: fetch(w) if w[0] == first else [])
    names = [r["metadata"]["speaker"] for r in base]
    for policy in policies:
        query = cue(q, names, keep_names=policy.startswith("named"))
        if not query or query == q:
            results[policy] = baseline
            continue
        hits = fetch(window, query)
        rows = merge(near, hits)
        ranks = {r["rid"]: i for i, r in enumerate(hits)} if policy.endswith("_rank") else None
        results[policy] = rows, select(q, rows, lengths, topic_ranks=ranks), 3, 2
    return base, results


def record_refill(totals, question, pool, chosen, lengths, costs, refs, multi):
    """Check whole-message backfill on the same two-probe results."""
    scores, allowed = score_turns(question, pool)
    taken = {r["rid"] for r in chosen}
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    extra = [pool[i] for i in order if allowed[i] and pool[i]["rid"] not in taken]
    for cap in (120, 240, 480):
        before = _pack_turns(chosen, costs.__getitem__, cap)
        after = _pack_turns(chosen + extra, costs.__getitem__, cap)[:8]
        old = {r["rid"] for r in before}
        new = {r["rid"] for r in after}
        spend = sum(lengths[i] for i in new)
        if after[:len(before)] != before or spend > cap or len(new) != len(after):
            raise ValueError("invalid refill")
        for group in (("all", "multi") if multi else ("all",)):
            c = totals[group][cap]
            c.update(n=1, before=int(refs <= old), after=int(refs <= new),
                     any_before=int(bool(refs & old)), any_after=int(bool(refs & new)),
                     added=len(new - old), cited=len((new - old) & refs),
                     changed=int(old != new), tokens=sum(lengths[i] for i in new - old))


def evaluate(data, make_db, enc, policies):
    totals = defaultdict(lambda: defaultdict(Counter))
    totals["refill"] = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions in data:
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        costs = {texts[i]: n for i, n in lengths.items()}
        positions = {(m["session_id"], m["turn_index"]): i for i, m in meta.items()}
        db = make_db()
        now = float(int(time.time()))
        try:
            index = populate(db, texts, {i: now - a for i, a in ages.items()}, metadata=meta)
            for qa in questions:
                base, results = compare(db, qa["question"], now, index, lengths, costs, policies)
                picks = {"global": [r["rid"] for r in base[:8]]}
                packed = {}
                for name, (pool, out, calls, embeds) in results.items():
                    ids = [r["rid"] for r in out]
                    picks[name] = ids
                    packed[name] = {r["rid"] for r in _pack_turns(out, costs.__getitem__, 240)}
                    if (len(ids) != 8 or len(set(ids)) != 8 or ids[:3] != picks["global"][:3]
                            or len(pool) > 80 or calls > 3 or embeds > 2
                            or sum(lengths[i] for i in ids) > sum(lengths[i] for i in picks["global"])):
                        raise ValueError("selection exceeded budget")
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                _, old, stats = assess(qa, picks, lengths, ages)
                multi = len({meta[i]["session_id"] for i in refs}) > 1
                pool, chosen, _, _ = results["two"]
                record_refill(totals["refill"], qa["question"], pool, chosen, lengths, costs, refs, multi)
                groups = ["all"]
                if multi:
                    groups.extend(["multi", diagnose(base, refs, meta, positions)])
                if old:
                    groups.append("old")
                for g in groups:
                    for name, (pool, _, calls, embeds) in results.items():
                        c = totals[g][name]
                        c.update(n=1, calls=calls, embeddings=embeds, tokens=stats[name]["tokens"])
                        c["pool"] += refs <= {r["rid"] for r in pool}
                        for metric in ("complete", "any", "capped"):
                            a = refs <= packed["two"] if metric == "capped" else stats["two"][metric]
                            b = refs <= packed[name] if metric == "capped" else stats[name][metric]
                            c[metric] += b
                            c[metric + "_gain"] += b and not a
                            c[metric + "_loss"] += a and not b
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
        data = histories(dataset(args.source, args.split)[part])
    else:
        data = map(history, read(args.source, args.split == "remainder")[part])
    print(json.dumps(evaluate(data, factory(args.cache, "base"),
                              tiktoken.get_encoding("cl100k_base"), args.policies)))
