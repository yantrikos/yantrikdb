"""Offline experiment in speaker-aware evidence selection over filtered engine hits."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from nltk.stem.snowball import EnglishStemmer

from temporal_expansion import terms

STOP = set("""
about after all also and any are around before being both can could did does doing
during each else ever for from get got had has have having her here him his how
into its like many might more most much name not now one only other our out she
should some than that the their them then there these they this those through
times two under very was were what when where which who whom why will with would
you your
""".split())
stem = lru_cache(maxsize=8192)(EnglishStemmer().stem)


@dataclass(frozen=True)
class Message:
    speaker: str
    session: str
    words: frozenset
    question: bool
    tokens: int


def message(speaker, session, body, tokens):
    return Message(speaker.casefold(), session, frozenset(stem(t) for t in terms(body)),
                   body.rstrip().endswith("?"), tokens)


def clues(question, speakers):
    """Match whole names. Split remaining content across at most two lookups."""
    body = question.casefold()
    named = set()
    for name in sorted(set(s.casefold() for s in speakers), key=lambda s: (-len(s), s)):
        if name:
            body, count = re.subn(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", body)
            if count:
                named.add(name)
    words = {}
    for word in re.findall(r"[^\W_]{3,}", body):
        if word not in STOP:
            words.setdefault(stem(word), word)
    queries = tuple(" ".join(list(words.values())[i::2]) for i in range(min(2, len(words))))
    return named, frozenset(words), queries


def select(base, pool, docs, named, topic, *, speakers=True, complement=True):
    """Improve the suffix by whole-message swaps subject to the original spend."""
    initial = base[:8]
    if len(set(pool)) != len(pool) or len(pool) > 80 or pool[:len(initial)] != initial:
        raise ValueError("invalid candidate pool")
    if not topic or len(initial) < 8:
        return initial
    hits = {i: docs[i].words & topic for i in pool}
    counts = Counter(t for words in hits.values() for t in words)
    weight = {t: 1 + math.log((len(pool) + 1) / (n + 1)) for t, n in counts.items()}

    def value(words):
        return math.fsum(weight[t] for t in sorted(words))

    scores = {}
    for rank, i in enumerate(pool):
        doc = docs[i]
        score = 2.0 / (1 + rank / 8)
        if hits[i]:
            score += value(hits[i])
            if speakers and named and doc.speaker in named:
                score += 2
            if doc.question:
                score -= 1
        scores[i] = score

    chosen = initial.copy()
    cost = {i: min(256, docs[i].tokens) for i in pool}
    slack = 0
    for _ in range(5):
        best = None
        gain = 0.0
        for slot in range(3, len(chosen)):
            old = chosen[slot]
            rest = chosen[:slot] + chosen[slot + 1:]
            covered = set().union(*(hits[j] for j in rest))
            sessions = {docs[j].session for j in rest if hits[j]}

            def utility(i):
                if not complement or not hits[i]:
                    return scores[i]
                return scores[i] + value(hits[i] - covered) + (docs[i].session not in sessions)

            before = utility(old)
            for i in pool:
                if i in chosen or not hits[i] or docs[i].tokens > 256 or cost[i] > cost[old] + slack:
                    continue
                delta = utility(i) - before
                if delta > gain:
                    best, gain = (slot, i), delta
        if best is None:
            break
        slot, i = best
        slack += cost[chosen[slot]] - cost[i]
        chosen[slot] = i
    return chosen


def retrieve(db, query, limit, now, namespace):
    hits = db.recall(query=query, query_embedding=db.embed(query), top_k=limit,
                     time_window=(0.0, now), namespace=namespace,
                     skip_reinforce=True, expand_entities=False)
    ids = [h["rid"] for h in hits]
    if len(ids) > limit or len(ids) != len(set(ids)):
        raise ValueError("invalid engine results")
    if any(h["namespace"] != namespace or h["current_status"] == "superseded"
           or not 0 <= h["created_at"] <= now for h in hits):
        raise ValueError("ineligible engine hit")
    return ids


def pools(base, deep, extra):
    combined = base.copy()
    for rank in range(20):
        combined.extend(rows[rank] for rows in extra if rank < len(rows))
    return {"single": base, "depth": list(dict.fromkeys(base[:8] + deep))[:80],
            "split": list(dict.fromkeys(combined))[:80]}
