"""Fixed candidate policies. Only numeric engine scores and model logits enter here."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Cutoffs:
    model95: float
    engine95: float
    model80: float
    engine80: float


def percentile(values, p, *, empty=0):
    if not values or not 0 < p <= 1 or not all(map(math.isfinite, values)):
        raise ValueError("expected nonempty finite values and a valid percentile")
    # An empty search is below every observed maximum. Keep its question in
    # the empirical distribution without inventing a score or dropping it.
    index = math.ceil(p * (len(values) + empty)) - 1 - empty
    if index < 0:
        raise ValueError("not enough observed scores")
    return sorted(values)[index]


def calibrate(negatives):
    maxima = []
    empty = 0
    for engine, model in negatives:
        if len(engine) != len(model) or not all(math.isfinite(s) for v in (engine, model) for s in v):
            raise ValueError("invalid calibration scores")
        if engine:
            maxima.append((max(engine), max(model)))
        else:
            empty += 1
    engines = [e for e, _ in maxima]
    models = [m for _, m in maxima]
    return Cutoffs(percentile(models, .95, empty=empty), percentile(engines, .95, empty=empty),
                   percentile(models, .8, empty=empty), percentile(engines, .8, empty=empty))


def substitute(scores, floor=None):
    """Swap up to two outsiders into existing slots, preserving the first hit."""
    kept = list(range(min(8, len(scores))))
    remaining = set(kept[1:])
    outsiders = sorted(range(8, len(scores)), key=lambda i: -scores[i])
    for candidate in outsiders[:2]:
        if floor is not None and scores[candidate] <= floor:
            break
        weakest = min(remaining, key=lambda i: (scores[i], -i))
        if scores[candidate] - scores[weakest] < 2:
            break
        # Each remaining incumbent is still in its original slot.
        kept[weakest] = candidate
        remaining.remove(weakest)
    return kept


def choose(engine, model, cutoffs):
    if len(engine) != len(model) or not all(math.isfinite(v) for row in (engine, model) for v in row):
        raise ValueError("incomplete or invalid score vector")
    base = list(range(min(8, len(engine))))
    order = sorted(range(len(engine)), key=lambda i: -model[i])
    reverse = {i: rank for rank, i in enumerate(order, 1)}
    fusion = sorted(range(len(engine)),
                    key=lambda i: -(1 / (61 + i) + 1 / (60 + reverse[i])))
    e, m = max(engine, default=-math.inf), max(model, default=-math.inf)
    triggers = {
        "model": m > cutoffs.model95,
        "engine": e > cutoffs.engine95,
        "both": m > cutoffs.model80 and e > cutoffs.engine80,
    }
    picks = {
        "baseline": base,
        "full": order[:8],
        "fusion": fusion[:8],
        **{name: order[:8] if active else base for name, active in triggers.items()},
        "margin": substitute(model),
        "strict_swap": substitute(model, cutoffs.model95),
    }
    return picks, triggers
