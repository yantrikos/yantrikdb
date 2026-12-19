"""Probe cross-session association without annotated links. Print aggregates only."""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from temporal_expansion import assess, dataset, populate, read_turns, terms, visible


def content(text):
    return {t for t in terms(text) if len(t) >= 4}


class Association:
    def __init__(self, texts, sessions):
        self.sessions = sessions
        self.words = {i: content(t) for i, t in texts.items()}
        freq = Counter(t for words in self.words.values() for t in words)
        self.rare = {t for t, n in freq.items() if n * 20 <= len(texts)}

    def select(self, question, pool):
        if len(pool) != len(set(pool)) or len(pool) > 40:
            raise ValueError("invalid candidate pool")
        base = pool[:8]
        picks = {"global": base, "next": base, "association": base}
        if len(pool) <= 8:
            return picks

        query = content(question)
        seed = pool[0]
        cues = (self.words[seed] & self.rare) - query
        for candidate in pool[8:]:
            if self.sessions[candidate] == self.sessions[seed]:
                continue
            words = self.words[candidate]
            if words & query and len(cues & words) >= 2:
                picks["association"] = base[:7] + [candidate]
                picks["next"] = base[:7] + [pool[8]]
                break
        return picks


def opportunity(refs, pool, lengths, sessions):
    """Use labels only after selection to diagnose retrieval and ordering limits."""
    first = pool[:8]
    shown, budget = visible(first, lengths)
    if refs <= shown:
        return "complete"
    if not refs <= set(pool):
        return "outside_pool"
    for i in pool[8:]:
        if sessions[i] != sessions[pool[0]] and refs <= visible(first[:7] + [i], lengths, budget)[0]:
            return "one_swap"
    return "other_in_pool"


def evaluate(sample, enc):
    from yantrikdb import YantrikDB

    conversation = sample["conversation"]
    texts, ages = read_turns(conversation)
    sessions = {row["dia_id"]: key for key, rows in conversation.items()
                if re.fullmatch(r"session_\d+", key) for row in rows}
    rule = Association(texts, sessions)
    lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
    now = float(int(time.time()))
    created = {i: now - age for i, age in ages.items()}
    db = YantrikDB.with_default(":memory:")
    try:
        index = populate(db, texts, created)
        for qa in sample["qa"]:
            q = qa["question"]
            hits = db.recall(query=q, query_embedding=db.embed(q), top_k=40,
                             time_window=(0.0, now), skip_reinforce=True, expand_entities=False)
            pool = [index[h["rid"]] for h in hits]
            picks = rule.select(q, pool)
            group, _, scores = assess(qa, picks, lengths, ages)
            multi = group == "eligible" and len({sessions[i] for i in qa["evidence"]}) > 1
            gap = (opportunity(set(qa["evidence"]), pool, lengths, sessions)
                   if group == "eligible" else None)
            yield group, multi, gap, picks["association"] != picks["global"], scores
    finally:
        db.close()


def summarize(samples, enc):
    groups = Counter()
    totals = {"eligible": Counter(), "multi": Counter()}
    for sample in samples:
        for group, multi, gap, changed, scores in evaluate(sample, enc):
            groups[group] += 1
            if group != "eligible":
                continue
            for key in (("eligible", "multi") if multi else ("eligible",)):
                counts = totals[key]
                counts["questions"] += 1
                counts[gap] += 1
                counts["changed"] += changed
                for name, row in scores.items():
                    for metric in ("complete", "strict", "any"):
                        base = scores["global"][metric]
                        counts[f"{name}_{metric}"] += row[metric]
                        counts[f"{name}_{metric}_win"] += row[metric] and not base
                        counts[f"{name}_{metric}_loss"] += base and not row[metric]
    return {"groups": groups, **totals}


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    samples = dataset(args.source, "dev") + dataset(args.source, "held")
    print(json.dumps(summarize(samples, tiktoken.get_encoding("cl100k_base")), indent=2))
