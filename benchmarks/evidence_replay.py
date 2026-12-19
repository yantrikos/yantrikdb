"""Evaluate repeat imports and evidence ranking using the same eligible candidates."""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from yantrikdb.episode import (_STOP, _expand_turns, _pack_turns, _position, _speaker,
                              _stemmer, _topic, recall_episode)

from coverage_replay import score
from model_episode import factory
from temporal_expansion import dataset, eligibility, populate, visible
from turn_pairs import choose_scored, score_turns
from turn_replay import histories
from turn_transfer import history, read
from turn_verify import Trace

POLICIES = ["overlap", "statement", "both"]


def _same_turn(a, b):
    """Require an exact positioned replay. Repeated words alone are not enough."""
    if _position(a) is None or _position(b) is None or not _speaker(a) or a.get("created_at") is None:
        return False
    return all(a.get(k) == b.get(k) for k in (
        "namespace", "created_at", "text", "metadata", "source", "domain", "type", "memory_type",
    ))


def _replace_copies(rows, selected, scores, allowed, lengths):
    # Work after packing. Replacing a long duplicate before packing could
    # let a skipped row push out another selected turn. Keep all original
    # position conflicts intact while computing neighbor links and scores.
    result = list(selected)
    for slot in range(3, len(result)):
        old = result[slot]
        if not any(_same_turn(old, prev) for prev in result[:slot]):
            continue
        old_index = next(i for i, row in enumerate(rows) if row["rid"] == old["rid"])
        cap = min(256, lengths[old_index])
        texts = {r["text"] for r in result}
        best = None
        for i, row in enumerate(rows):
            if not allowed[i] or lengths[i] > cap or row["text"] in texts:
                continue
            if _position(row) is None:
                continue
            if best is None or scores[i] > scores[best]:
                best = i
        if best is not None:
            result[slot] = rows[best]
    return result


def adjusted(q, rows, lengths, policies):
    scores, allowed = score_turns(q, rows)
    if not scores:
        return {k: rows[:8] for k in policies}
    authors = [r["metadata"]["speaker"] for r in rows]
    stem = lru_cache(maxsize=2048)(_stemmer().stem)
    _, topic = _topic(q, (a.casefold() for a in authors), stem)
    terms = []
    bonus = []
    for r, author in zip(rows, authors):
        body = r["text"].removeprefix(author + ": ").strip().casefold()
        content = {stem(t) for t in re.findall(r"[^\W_]{3,}", body)
                   if t not in _STOP} - topic
        terms.append(content)
        firsthand = re.search(r"\b(i|my|we|our|me)\b", body)
        # Discourage questions without treating a mixed statement and
        # follow-up question as a pure request for information.
        question = body.endswith("?") and not re.search(r"[.!]\s", body)
        bonus.append(-1.5 if question else 1.0 if firsthand and len(content) >= 2 else 0.)
    result = {}
    for policy in policies:
        values = [s + (bonus[i] if policy != "overlap" and allowed[i] else 0.)
                  for i, s in enumerate(scores)]
        chosen = choose_scored(rows, lengths, values, allowed)
        if policy != "statement":
            chosen = exchange(rows, chosen, lengths, values, allowed, terms, authors)
        result[policy] = chosen
    return result


def exchange(rows, chosen, lengths, values, allowed, terms, authors):
    """One exchange to reduce the sum of same-author Jaccard overlaps."""
    positions = {r["rid"]: i for i, r in enumerate(rows)}
    ids = [positions[r["rid"]] for r in chosen]
    costs = [lengths[r["rid"]] for r in rows]
    credit = sum(min(n, 256) for n in costs[:8]) - sum(min(costs[i], 256) for i in ids)

    @lru_cache(None)
    def penalty(i, j):
        if authors[i] != authors[j] or min(len(terms[i]), len(terms[j])) < 2:
            return 0.
        return 3. * len(terms[i] & terms[j]) / len(terms[i] | terms[j])

    best, gain = chosen, 0.
    for slot in range(3, 8):
        old = ids[slot]
        rest = ids[:slot] + ids[slot + 1:]
        overlap = sum(penalty(old, j) for j in rest)
        if not overlap:
            continue
        for i in range(len(rows)):
            if i in ids or not allowed[i] or costs[i] > min(256, min(256, costs[old]) + credit):
                continue
            delta = values[i] - values[old] + overlap - sum(penalty(i, j) for j in rest)
            if delta > gain:
                gain = delta
                best = chosen[:slot] + [rows[i]] + chosen[slot + 1:]
    return best


def import_history(db, texts, meta, ages, now, repeated):
    keys = list(texts)
    if repeated:
        keys.extend(keys[::5])
    # Map distinct physical records back to their original evidence identity
    # only during evaluation. The selector always sees opaque native IDs.
    index = populate(db, dict(enumerate(texts[i] for i in keys)),
                     {n: now - ages[i] for n, i in enumerate(keys)},
                     metadata=dict(enumerate(meta[i] for i in keys)))
    return {rid: keys[n] for rid, n in index.items()}


def replay(db, q, now, costs, lengths, policies):
    traced = Trace(db)
    args = dict(namespace="default", time_window=(0., now), count_tokens=costs.__getitem__,
                search_session_times=True)
    prior = recall_episode(traced, q, **args)
    windows = set(traced.by_window)
    packed_prior = recall_episode(traced, q, max_text_tokens=240, **args)
    if len(windows) > 3 or set(traced.by_window) != windows:
        raise ValueError("search budget changed")
    base = traced.by_window[(0., now)]
    if len(base) != 40:
        raise ValueError("expected full pool")
    pool, _ = _expand_turns(base, traced.by_window.__getitem__)
    scores, allowed = score_turns(q, pool)
    sizes = [lengths[row["rid"]] for row in pool]
    selected, capped = prior, packed_prior
    if scores:
        selected = _replace_copies(pool, prior, scores, allowed, sizes)
        capped = _replace_copies(pool, packed_prior, scores, allowed, sizes)
    variants = {"prior": prior, "copies": selected}
    if policies:
        variants.update(adjusted(q, pool, lengths, policies))
    for key, rows in variants.items():
        if (len(rows) != 8 or rows[:3] != base[:3] or len({r["rid"] for r in rows}) != 8
                or sum(min(256, costs[r["text"]]) for r in rows) >
                sum(min(256, costs[r["text"]]) for r in base[:8])):
            raise ValueError("invalid selection")
        packed = capped if key == "copies" else _pack_turns(rows, costs.__getitem__, 240)
        if sum(costs[r["text"]] for r in packed) > 240:
            raise ValueError("packing overflow")
        yield key, rows, packed


def evaluate(data, make_db, enc, policies, repeated):
    totals = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions in data:
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        costs = {texts[i]: n for i, n in lengths.items()}
        db = make_db()
        now = float(int(time.time()))
        try:
            index = import_history(db, texts, meta, ages, now, repeated)
            native_costs = {rid: lengths[i] for rid, i in index.items()}
            for qa in questions:
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                groups = ["all"]
                if len({meta[i]["session_id"] for i in refs}) > 1:
                    groups.append("multi")
                variants = replay(db, qa["question"], now, costs, native_costs,
                                  [] if repeated else policies)
                baseline = None
                for key, rows, packed in variants:
                    ids = [index[r["rid"]] for r in rows]
                    short = {index[r["rid"]] for r in packed}
                    if baseline is None:
                        baseline, first, original = ids, short, (rows, packed)
                    if key == "copies":
                        if not repeated and (rows, packed) != original:
                            raise ValueError("clean selection changed")
                        if not visible(baseline, lengths)[0] <= visible(ids, lengths)[0] or not first <= short:
                            raise ValueError("lost a visible source turn")
                    for g in groups:
                        c = totals[g][key]
                        score(c, ids, baseline, refs, lengths, meta)
                        c.update(changed=int(ids != baseline), repeated=len(ids) - len(set(ids)),
                                 capped=int(refs <= short), cap_gain=int(refs <= short and not refs <= first),
                                 cap_loss=int(refs <= first and not refs <= short))
        finally:
            db.close()
    return totals


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--repeat", action="store_true")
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
                              tiktoken.get_encoding("cl100k_base"), args.policies, args.repeat)))
