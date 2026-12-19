"""Use eligible turns as context for adjacent turns without copying stored text."""

import math
import re
from collections import Counter
from functools import lru_cache

from yantrikdb.episode import _stemmer, _topic


def positions(rows):
    slots = {}
    for i, row in enumerate(rows):
        meta = row["metadata"]
        key, n = meta.get("session_id"), meta.get("turn_index")
        if isinstance(key, str) and key and type(n) is int and n >= 0:
            slots[key, n] = i if (key, n) not in slots else None
    return slots


def paired(rows):
    slots = positions(rows)
    result = {}
    for (key, n), i in slots.items():
        j = slots.get((key, n + 1))
        if i is not None and j is not None and rows[i]["metadata"]["speaker"] != rows[j]["metadata"]["speaker"]:
            result[i, 1] = j
            result[j, -1] = i
    return result


def eligible(rows, namespace):
    return [r for r in rows if r["namespace"] == namespace and r["current_status"] == "active"
            and not r.get("superseded_by")]


def extend(db, q, vec, base, namespace):
    """Probe two exact session timestamps. Admit only original seeds' direct neighbors."""
    combined = {r["rid"]: r for r in base}
    for date in list(dict.fromkeys(r["created_at"] for r in base))[:2]:
        hits = db.recall(query=q, query_embedding=vec, namespace=namespace, top_k=40,
                         time_window=(date, date), skip_reinforce=True, expand_entities=False)
        for r in eligible(hits, namespace):
            if r["created_at"] == date:
                combined.setdefault(r["rid"], r)
    extended = list(combined.values())
    links = paired(extended)
    ids = dict.fromkeys(range(len(base)))
    for i in range(len(base)):
        for side in (-1, 1):
            if (i, side) in links:
                ids[links[i, side]] = None
    return [extended[j] for j in list(ids)[:80]]


def score_turns(q, rows, *, context=True, voice=True):
    """Return label-free scores and admission flags shared by both selectors."""
    stem = lru_cache(maxsize=2048)(_stemmer().stem)
    authors = [r["metadata"]["speaker"] for r in rows]
    speakers = [s.casefold() for s in authors]
    named, topic = _topic(q, speakers, stem)
    if not topic:
        return [], []
    body = [row["text"].removeprefix(author + ": ").lower() for row, author in zip(rows, authors)]
    words = [topic.intersection(stem(t) for t in re.findall(r"[^\W_]{2,}", t)) for t in body]
    # A larger pool should not rescale scores of original candidates.
    counts = Counter(t for hit in words[:40] for t in hit)
    weights = {t: 1 + math.log((min(40, len(rows)) + 1) / (1 + counts[t])) for t in topic}
    links = paired(rows) if context else {}
    questions = [t.rstrip().endswith("?") for t in body]
    if voice and "user" in speakers and "assistant" in speakers:
        if re.search(r"\b(i|my|me|mine)\b", q, re.I) and not named:
            named.add("user")
    scores = []
    allowed = []
    for i, hit in enumerate(words):
        score = 2 / (1 + i / 8)
        borrowed = {}
        if not named or speakers[i] in named:
            for side in (-1, 1):
                j = links.get((i, side))
                if j is None:
                    continue
                factor = 0.85 if questions[j] == (side == -1) else 0.4
                for t in words[j] - hit:
                    borrowed[t] = max(borrowed.get(t, 0), factor)
        if hit or borrowed:
            score += math.fsum(weights[t] for t in sorted(hit))
            score += math.fsum(borrowed[t] * weights[t] for t in sorted(borrowed))
            if speakers[i] in named:
                score += 2
                if voice and re.search(r"\b(i|i'm|my|we|our|me)\b", body[i]):
                    score += 1.5
            if questions[i]:
                score -= 1
        scores.append(score)
        allowed.append(bool(hit or borrowed))
    return scores, allowed


def select(q, rows, lengths, *, context=True, voice=True, topic_ranks=None):
    """Protect the first three positions and use the original eight-turn budget."""
    if len(rows) <= 8:
        return rows[:8]
    scores, allowed = score_turns(q, rows, context=context, voice=voice)
    if not scores:
        return rows[:8]
    if topic_ranks:
        for i, row in enumerate(rows):
            rank = topic_ranks.get(row["rid"])
            if allowed[i] and rank is not None:
                scores[i] += 2 / (1 + rank / 8)
    return choose_scored(rows, lengths, scores, allowed)


def choose_scored(rows, lengths, scores, allowed):
    """Share the selection constraints across scoring experiments."""
    chosen = list(range(8))
    credit = 0
    cost = [lengths[r["rid"]] for r in rows]
    for _ in range(5):
        best = None
        gain = 0
        for slot in range(3, 8):
            old = chosen[slot]
            for i, score in enumerate(scores):
                if not allowed[i] or i in chosen or cost[i] > min(256, min(cost[old], 256) + credit):
                    continue
                if score - scores[old] > gain:
                    best, gain = (slot, i), score - scores[old]
        if not best:
            break
        slot, i = best
        credit += min(256, cost[chosen[slot]]) - cost[i]
        chosen[slot] = i
    return [rows[i] for i in chosen]
