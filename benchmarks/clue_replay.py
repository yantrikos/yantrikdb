"""Compare independent clue searches against the same initial 40 results."""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from yantrikdb.episode import _expand_turns, _pack_turns, _select, _topic

from coverage_replay import score
from model_episode import factory
from temporal_expansion import dataset, eligibility, populate, visible
from topic_probe import cue
from turn_pairs import choose_scored, eligible, score_turns, select
from turn_replay import histories
from turn_transfer import history, read

POLICIES = [a + "_" + b for a in ("clauses", "halves") for b in ("plain", "rank", "voice")]


def clues(q, names, halve):
    """Prefer explicit coordination. Do not split inside a speaker name."""
    text = q
    for name in sorted(set(names), key=lambda s: (-len(s), s)):
        if name.strip():
            text = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", text, flags=re.I)
    for m in re.finditer(r"\b(?:and|or|then|before|after|while|versus)\b|[,;]", text, re.I):
        a, b = cue(text[:m.start()], []), cue(text[m.end():], [])
        if a and b:
            return [a, b] if a.casefold() != b.casefold() else [a]
    phrase = cue(text, [])
    if not phrase:
        return []
    words = phrase.split()
    if halve and len(words) >= 2:
        mid = (len(words) + 1) // 2
        a, b = " ".join(words[:mid]), " ".join(words[mid:])
        return [a, b] if a.casefold() != b.casefold() else [a]
    return [phrase]


def interleave(base, groups):
    rows = {r["rid"]: r for r in base}
    ranks = {}
    for rank, same_rank in enumerate(zip_longest(*groups)):
        for row in same_rank:
            if row is not None:
                ranks.setdefault(row["rid"], rank)
                rows.setdefault(row["rid"], row)
    return list(rows.values())[:80], ranks


def admissions(q, rows, ranks):
    authors = [r["metadata"]["speaker"] for r in rows]
    names = {a.casefold() for a in authors}
    named, _ = _topic(q, names, str.casefold)
    if not named and {"user", "assistant"} <= names and re.search(r"\b(i|my|me|mine)\b", q, re.I):
        named.add("user")
    result = set()
    for i, (r, author) in enumerate(zip(rows, authors)):
        if author.casefold() not in named or ranks.get(r["rid"], 99) >= 5:
            continue
        body = r["text"].removeprefix(author + ": ").strip()
        if not body.endswith("?") and re.search(r"\b(i|my|we|our|me)\b", body, re.I):
            result.add(i)
    return result


def rerank(q, rows, lengths, ranks, mode):
    if mode == "plain":
        return select(q, rows, lengths)
    scores, allowed = score_turns(q, rows)
    if not scores:
        return rows[:8]
    if mode == "voice":
        for i in admissions(q, rows, ranks):
            if not allowed[i]:
                # Same author and first-person bonuses as a lexical match.
                allowed[i] = True
                scores[i] += 3.5
    for i, r in enumerate(rows):
        rank = ranks.get(r["rid"])
        if rank is not None and allowed[i]:
            scores[i] += 2 / (1 + rank / 8)
    return choose_scored(rows, lengths, scores, allowed)


def compare(db, q, index, now, lengths, costs, policies):
    window = (0., now)
    vectors, cache = {}, {}

    def fetch(bounds, query=q):
        if query not in vectors:
            vectors[query] = db.embed(query)
        key = query, bounds
        if key not in cache:
            hits = db.recall(query=query, query_embedding=vectors[query], top_k=40,
                             namespace="default", skip_reinforce=True,
                             expand_entities=False, time_window=bounds)
            if len(hits) > 40 or any(not bounds[0] <= h["created_at"] <= bounds[1] for h in hits):
                raise ValueError("invalid engine scope")
            cache[key] = [dict(r, rid=index[r["rid"]]) for r in eligible(hits, "default")]
        return cache[key]

    base = fetch(window)
    if len(base) != 40:
        raise ValueError("expected full candidate pool")
    rows, links = _expand_turns(base, fetch)
    original = _select(rows, q, costs.__getitem__, voice=True, links=links)
    if original != select(q, rows, lengths):
        raise ValueError("package baseline differs")
    baseline = rows, original, len(cache), 1, False
    results = {"two": baseline}
    first = base[0]["created_at"]
    near, _ = _expand_turns(base, lambda w: fetch(w) if w[0] == first else [])
    names = [r["metadata"]["speaker"] for r in base]
    for key in ["topic_plain", *policies]:
        strategy, mode = key.split("_")
        parts = [cue(q, names)] if strategy == "topic" else clues(q, names, strategy == "halves")
        if not parts or not parts[0] or parts == [q]:
            results[key] = baseline
            continue
        groups = [fetch(window, part) for part in parts]
        pool, ranks = interleave(base if len(parts) == 2 else near, groups)
        chosen = rerank(q, pool, lengths, ranks, mode)
        results[key] = pool, chosen, 3, 1 + len(parts), len(parts) == 2
    return results


def evaluate(data, make_db, enc, policies):
    totals = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions in data:
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        costs = {texts[i]: n for i, n in lengths.items()}
        now = float(int(time.time()))
        db = make_db()
        try:
            index = populate(db, texts, {i: now - a for i, a in ages.items()}, metadata=meta)
            for qa in questions:
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                results = compare(db, qa["question"], index, now, lengths, costs, policies)
                base = [r["rid"] for r in results["two"][0][:8]]
                baseline = [r["rid"] for r in results["two"][1]]
                multi = len({meta[i]["session_id"] for i in refs}) > 1
                original_pool = {r["rid"] for r in results["two"][0]}
                for name, (pool, out, calls, embeds, split) in results.items():
                    ids = [r["rid"] for r in out]
                    pool_ids = {r["rid"] for r in pool}
                    if (len(ids) != 8 or len(set(ids)) != 8 or ids[:3] != base[:3]
                            or calls > 3 or embeds > 3 or len(pool) > 80 or len(pool_ids) != len(pool)
                            or visible(ids, lengths)[1] > visible(base, lengths)[1]):
                        raise ValueError("invalid selection")
                    packed = {r["rid"] for r in _pack_turns(out, costs.__getitem__, 240)}
                    groups = ["all"] + (["multi"] if multi else [])
                    if split:
                        groups += ["split"] + (["split_multi"] if multi else [])
                    for g in groups:
                        c = totals[g][name]
                        score(c, ids, baseline, refs, lengths, meta)
                        c.update(calls=calls, embeds=embeds, capped=int(refs <= packed),
                                 pool=int(refs <= pool_ids), prior_pool=int(refs <= original_pool),
                                 pool_won=int(refs <= pool_ids and not refs <= original_pool),
                                 pool_lost=int(refs <= original_pool and not refs <= pool_ids),
                                 new_complete=int(refs <= visible(ids, lengths)[0] and not refs <= original_pool))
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
