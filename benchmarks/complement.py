"""Pick two visible turns. No labels, answer text, or speaker annotations enter selection."""

import math
import re
from collections import Counter

CUES = re.compile(
    r"\b(?:both|between|each|altogether|combined|total|sum|difference|compare|compared"
    r"|versus|vs|earlier|later|first|more|less|longer|shorter|cheaper|higher|lower"
    r"|before|after|how (?:many|much|long)|which (?:one|two)|what (?:two|are)|list)\b", re.I
)
STOP = frozenset("""
a an the and or for of in to with from at by about as on into out over under between
who when where which what why how is are was were did do does am be been being can
could would should will have has had i me mine my we us our you your he she they it
that this those these there here then more much many long each both total first before
after than during since also please tell remind remember know two one
""".split())


def terms(text):
    return {w for w in re.findall(r"[^\W_]+", text.casefold()) if len(w) > 1 and w not in STOP}


def choose(query, ranked, visible):
    """Keep the leader. Inspect at most the first eight existing eligible hits."""
    head = ranked[:8]
    base = head[:2]
    if len(base) < 2:
        return dict.fromkeys(("baseline", "different", "conditional", "complement"), base)
    first, second = base
    other = next((p for p in head[1:] if p[0] != first[0]), second)
    triggered = bool(CUES.search(query))
    candidate = second
    if triggered:
        docs = {p: terms(visible[p]) for p in head}
        missing = terms(query) - docs[first]
        counts = Counter(w for words in docs.values() for w in words)
        weights = {w: 1 + math.log((len(head) + 1) / (counts[w] + 1)) for w in missing}

        def gain(pos):
            return math.fsum(weights[w] for w in missing.intersection(docs[pos]))

        candidate = max(head[1:], key=gain)
    return {
        "baseline": base,
        "different": [first, other],
        "conditional": [first, other] if triggered else base,
        "complement": [first, candidate],
    }


def ordered(row, pool):
    scores = row["scores"]
    if len(pool) != len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError("invalid rank scores")
    return [pool[i] for i in sorted(range(len(scores)), key=lambda i: -scores[i])]


def select(q, row, enc):
    from confidence_score import positions

    head = ordered(row, positions(q, row))[:8]
    visible = {}
    for i, j in head:
        tokens = enc.encode_ordinary(q["haystack_sessions"][i][j]["content"])
        visible[i, j] = enc.decode(tokens[:256])
    return choose(q["question"], head, visible), visible
