"""Compare temporal candidate policies on a pinned LoCoMo snapshot, without a judge."""

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

SNAPSHOT = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
DAY = 86400
CUTS = (7, 30, 90)
POLICIES = ("global", "first_full", "bands", "depth")


def windows(now):
    """Both engine endpoints are inclusive. Give each boundary to the newer band."""
    upper = now
    for days in CUTS:
        lower = now - days * DAY
        yield lower, upper
        upper = math.nextafter(lower, -math.inf)
    yield 0.0, upper


def terms(text):
    return frozenset(re.findall(r"[^\W_]{2,}", text.lower()))


class Lexical:
    def __init__(self, texts):
        self.docs = {i: terms(text) for i, text in texts.items()}
        counts = Counter(t for tokens in self.docs.values() for t in tokens)
        self.weights = {t: 1 + math.log((1 + len(texts)) / (1 + n)) for t, n in counts.items()}

    def select(self, query, pool, base):
        positions = {i: j for j, i in enumerate(base)}
        keys = terms(query)

        def order(i):
            doc = self.docs[i]
            weight = math.fsum(self.weights[t] for t in sorted(keys & doc))
            return -weight / math.sqrt(8 + len(doc)), positions.get(i, len(base))

        return base[:4] + sorted(pool[4:], key=order)[:4]


def band_pool(base, bands):
    pool = dict.fromkeys(base[:4])
    for band in bands:
        n = 0
        for rid in band:
            if rid not in pool:
                pool[rid] = None
                n += 1
                if n == 9:
                    break
    pool.update(dict.fromkeys(base))
    return list(pool)[:40]


def choose(query, search, lex, now):
    base, global_ms = search((0.0, now), 40)
    bands = list(windows(now))
    # The 7-day call can serve both policies for membership only if the
    # requested depth is identical. Measure each policy's own calls here.
    cost = 0
    for calls, days in enumerate((*CUTS, None), 1):
        if days is None:
            recent, ms = base, global_ms
        else:
            recent, ms = search((now - days * DAY, now), 40)
        cost += ms
        if len(recent) >= 8:
            break
    pools, times = zip(*(search(bounds, 13) for bounds in bands))
    candidates = band_pool(base, pools)
    start = time.perf_counter()
    selected = lex.select(query, candidates, base)
    band_ms = global_ms + sum(times) + 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    depth = lex.select(query, base, base)
    depth_ms = global_ms + 1000 * (time.perf_counter() - start)
    picks = dict(zip(POLICIES, (base[:8], recent[:8], selected, depth)))
    for name, ids in picks.items():
        if len(set(ids)) != len(ids) or len(ids) > 8:
            raise ValueError("invalid selection")
        if name in ("bands", "depth") and ids[:4] != base[:4]:
            raise ValueError("protected positions changed")
    return picks, [global_ms, cost, band_ms, depth_ms], calls, len(set(candidates) - set(base))


def read_turns(conversation):
    messages = {}
    dates = {}
    for key, rows in conversation.items():
        if not re.fullmatch(r"session_\d+", key):
            continue
        date = datetime.strptime(conversation[key + "_date_time"], "%I:%M %p on %d %B, %Y")
        for row in rows:
            i = row["dia_id"]
            if i in messages or not row["text"].strip():
                raise ValueError("duplicate or empty conversation turn")
            messages[i] = row["speaker"] + ": " + row["text"]
            dates[i] = date
    latest = max(dates.values())
    return messages, {i: (latest - d).total_seconds() for i, d in dates.items()}


def populate(db, texts, created, *, metadata=None):
    from yantrikdb import Backpressure

    items = [dict(text=t, created_at=created[i]) for i, t in texts.items()]
    if metadata is not None:
        for i, item in zip(texts, items, strict=True):
            item["metadata"] = metadata[i]
    ids = []
    for first in range(0, len(items), 100):
        deadline = time.monotonic() + 15
        while True:
            try:
                ids.extend(db.record_batch(items[first:first + 100]))
                break
            except Backpressure:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
    if len(set(ids)) != len(texts) or db.stats()["active_memories"] != len(texts):
        raise ValueError("incomplete or duplicate records")
    return dict(zip(ids, texts, strict=True))


def rank(db, index, created, lex, query, now):
    vector = db.embed(query)

    def search(bounds, k):
        start = time.perf_counter()
        hits = db.recall(query=query, query_embedding=vector, top_k=k, time_window=bounds,
                         skip_reinforce=True, expand_entities=False)
        elapsed = 1000 * (time.perf_counter() - start)
        ids = [index[h["rid"]] for h in hits]
        if len(ids) != len(set(ids)) or len(ids) > k:
            raise ValueError("invalid engine pool")
        for i, hit in zip(ids, hits):
            if not bounds[0] <= created[i] <= bounds[1] or hit["created_at"] != created[i]:
                raise ValueError("out-of-window hit")
        return ids, elapsed

    return choose(query, search, lex, now)


def visible(ids, lengths, limit=2048):
    shown = set()
    spend = 0
    for i in ids:
        n = min(256, lengths[i], limit - spend)
        if n == lengths[i]:
            shown.add(i)
        spend += n
    return shown, spend


def eligibility(qa, turns):
    refs = set(qa.get("evidence", []))
    if qa["category"] == 5:
        group = "adversarial"
    elif not refs:
        group = "empty"
    elif not refs.issubset(turns):
        group = "unresolved"
    elif len(refs) > 8:
        group = "over_budget"
    else:
        group = "eligible"
    return group, refs


def assess(qa, picks, lengths, ages):
    group, refs = eligibility(qa, lengths)
    old = group == "eligible" and any(ages[i] > 90 * DAY for i in refs)
    budget = visible(picks["global"], lengths)[1]
    scores = {}
    for name, ids in picks.items():
        shown, spend = visible(ids, lengths)
        strict, _ = visible(ids, lengths, budget)
        scores[name] = dict(complete=bool(refs) and refs <= shown, any=bool(refs & shown),
                            strict=bool(refs) and refs <= strict, hits=len(ids), tokens=spend)
    return group, old, scores


def evaluate(sample, enc):
    from yantrikdb import YantrikDB

    texts, ages = read_turns(sample["conversation"])
    lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
    lex = Lexical(texts)
    now = float(int(time.time()))
    created = {i: now - seconds for i, seconds in ages.items()}
    db = YantrikDB.with_default(":memory:")
    try:
        index = populate(db, texts, created)
        for n, qa in enumerate(sample["qa"]):
            picks, ms, calls, extra = rank(db, index, created, lex, qa["question"], now)
            group, old, scores = assess(qa, picks, lengths, ages)
            yield dict(history=sample["sample_id"], n=n, group=group, old=old,
                       scores=scores, ms=ms, calls=calls, extra=extra)
    finally:
        db.close()


def dataset(path, split):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SNAPSHOT:
        raise ValueError("unexpected LoCoMo snapshot")
    data = json.loads(raw)
    return data[:2] if split == "dev" else data[2:]


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=("dev", "held"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = dataset(args.source, args.split)
    encoder = tiktoken.get_encoding("cl100k_base")
    with args.output.open("x", encoding="utf8") as out:
        for sample in samples:
            for row in evaluate(sample, encoder):
                print(json.dumps(row), file=out)
            out.flush()
            print("finished", sample["sample_id"], flush=True)
