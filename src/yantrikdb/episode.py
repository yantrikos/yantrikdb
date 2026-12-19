"""Experimental, opt-in selection of English conversation turns after recall."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from functools import lru_cache

_STOP = frozenset("""
about after all also and any are around before being both can could did does doing
during each else ever for from get got had has have having her here him his how
into its like many might more most much name not now one only other our out she
should some than that the their them then there these they this those through
times two under very was were what when where which who whom why will with would
you your
""".split())


@lru_cache(maxsize=1)
def _stemmer():
    try:
        from nltk.stem.snowball import EnglishStemmer
    except ImportError as exc:
        raise ImportError("Episode selection requires the optional nltk package") from exc
    return EnglishStemmer()


def _topic(query, speakers, stem):
    body = query.casefold()
    named = set()
    for name in sorted(set(speakers), key=lambda s: (-len(s), s)):
        body, count = re.subn(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", body)
        if count:
            named.add(name)
    return named, {stem(t) for t in re.findall(r"[^\W_]{3,}", body) if t not in _STOP}


def select_episode_hits(
    query: str,
    hits: Sequence[dict],
    *,
    count_tokens: Callable[[str], int],
) -> list[dict]:
    """Choose up to eight whole turns from a single current, single-namespace recall.

    Pass up to 40 unique hits in engine rank order, with the trusted author in
    metadata["speaker"]. Use untrimmed English turns and a deterministic token
    counter for the text. This helper requires nltk but no downloaded corpora.
    The first three positions stay fixed. Original scores, provenance and
    input dictionaries remain intact. Slot order follows the original list
    with replacements in place, so scores need not decrease monotonically.

    This function neither reads nor writes a database. Obtain the input with
    skip_reinforce=True to avoid reinforcing every candidate. Never combine
    different requests or use this for historical, chronological or linked
    reads. Missing speaker labels leave the eligible order unchanged.
    """
    if len(hits) > 40:
        raise ValueError("expected at most 40 hits")
    if len({h["namespace"] for h in hits}) > 1:
        raise ValueError("expected a single namespace")
    if len({h["rid"] for h in hits}) != len(hits):
        raise ValueError("duplicate record IDs")
    rows = [h for h in hits if h["current_status"] == "active" and not h.get("superseded_by")]
    if len(rows) <= 8:
        return rows
    names = []
    for row in rows:
        meta = row.get("metadata")
        name = meta.get("speaker") if isinstance(meta, dict) else None
        if not isinstance(name, str) or not name.strip():
            return rows[:8]
        names.append(name)
    speakers = [name.strip().casefold() for name in names]
    # Cache stems only within this request. Never cache a user's message text.
    stem = lru_cache(maxsize=2048)(_stemmer().stem)
    named, topic = _topic(query, speakers, stem)
    if not topic:
        return rows[:8]

    bodies = [row["text"].removeprefix(name + ": ") for row, name in zip(rows, names)]
    matches = [topic.intersection(stem(t) for t in re.findall(r"[^\W_]{2,}", body.lower()))
               for body in bodies]
    freq = Counter(word for words in matches for word in words)
    weight = {t: 1 + math.log((len(rows) + 1) / (n + 1)) for t, n in freq.items()}
    scores = []
    for rank, words in enumerate(matches):
        score = 2.0 / (1 + rank / 8)
        if words:
            score += math.fsum(weight[t] for t in sorted(words))
            if speakers[rank] in named:
                score += 2
            if bodies[rank].rstrip().endswith("?"):
                score -= 1
        scores.append(score)

    lengths = [count_tokens(h["text"]) for h in rows]
    if any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("expected nonnegative integer token counts")
    # Cap the credit for removing a long row to the benchmark's display limit.
    # Each insertion is whole and spends no more than the freed credit.
    chosen = list(range(8))
    credit = 0
    for _ in range(5):
        best = None
        gain = 0.0
        for slot in range(3, 8):
            old = chosen[slot]
            available = min(256, lengths[old]) + credit
            for i, words in enumerate(matches):
                if not words or i in chosen or lengths[i] > min(256, available):
                    continue
                delta = scores[i] - scores[old]
                if delta > gain:
                    best, gain = (slot, i), delta
        if best is None:
            break
        slot, i = best
        credit += min(256, lengths[chosen[slot]]) - lengths[i]
        chosen[slot] = i
    return [rows[i] for i in chosen]
