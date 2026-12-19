"""How often can a bounded candidate pool contain every required turn?"""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from temporal_expansion import Lexical, assess, dataset, eligibility, populate, read_turns


def adjacent(conversation):
    result = {}
    for key, rows in conversation.items():
        if re.fullmatch(r"session_\d+", key):
            ids = [row["dia_id"] for row in rows]
            for n, i in enumerate(ids):
                result[i] = (key, ids[max(0, n - 1):n] + ids[n + 1:n + 2])
    return result


def widen(base, neighbors):
    out = dict.fromkeys(base)
    for i in base:
        for j in neighbors[i][1]:
            if len(out) >= 80:
                break
            out[j] = None
    return list(out)


def evaluate(sample, enc):
    from yantrikdb import YantrikDB

    conversation = sample["conversation"]
    texts, ages = read_turns(conversation)
    neighbors = adjacent(conversation)
    lex = Lexical(texts)
    lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
    now = float(int(time.time()))
    db = YantrikDB.with_default(":memory:")
    try:
        index = populate(db, texts, {i: now - age for i, age in ages.items()})
        for qa in sample["qa"]:
            q = qa["question"]
            vector = db.embed(q)

            def search(k):
                hits = db.recall(query=q, query_embedding=vector, top_k=k,
                                 time_window=(0.0, now), skip_reinforce=True, expand_entities=False)
                ids = [index[h["rid"]] for h in hits]
                if len(ids) > k or len(ids) != len(set(ids)):
                    raise ValueError("invalid pool")
                return ids

            base = search(40)
            pools = dict(base=base, depth=search(80), nearby=widen(base, neighbors))
            # Hold the first four fixed and apply the existing lexical reranker.
            # The depth arm must include the same protected prefix even if the
            # engine's top results shift with request size.
            picks = {"global": base[:8]}
            for name, candidates in pools.items():
                ordered = list(dict.fromkeys(base[:4] + candidates))[:80]
                picks[name] = lex.select(q, ordered, base)
            group, refs = eligibility(qa, texts)
            if group == "eligible":
                multi = len({neighbors[i][0] for i in refs}) > 1
                _, _, scores = assess(qa, picks, lengths, ages)
                yield multi, {k: refs <= set(v) for k, v in pools.items()}, pools, scores
    finally:
        db.close()


def summarize(samples, enc):
    totals = {"eligible": Counter(), "multi": Counter()}
    for sample in samples:
        for multi, covered, pools, scores in evaluate(sample, enc):
            for key in (("eligible", "multi") if multi else ("eligible",)):
                counts = totals[key]
                counts["questions"] += 1
                for name, pool in pools.items():
                    counts[name] += covered[name]
                    counts[name + "_size"] += len(pool)
                for name, row in scores.items():
                    for metric in ("complete", "strict", "any"):
                        counts[f"{name}_{metric}"] += row[metric]
                        for ref in ("global", "depth"):
                            if name == "nearby":
                                counts[f"{metric}_win_vs_{ref}"] += row[metric] and not scores[ref][metric]
                                counts[f"{metric}_loss_vs_{ref}"] += scores[ref][metric] and not row[metric]
                counts["nearby_win"] += covered["nearby"] and not covered["depth"]
                counts["nearby_loss"] += covered["depth"] and not covered["nearby"]
    return totals


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    samples = dataset(args.source, "dev") + dataset(args.source, "held")
    print(json.dumps(summarize(samples, tiktoken.get_encoding("cl100k_base")), indent=2))
