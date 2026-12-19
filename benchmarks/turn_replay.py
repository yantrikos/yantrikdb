"""Compare automatic exchange pairing to the previous episode selector."""

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb import YantrikDB
from yantrikdb.episode import select_episode_hits

from temporal_expansion import assess, dataset, populate, read_turns
from turn_pairs import eligible, extend, select


def histories(samples):
    for sample in samples:
        conv = sample["conversation"]
        texts, ages = read_turns(conv)
        meta = {r["dia_id"]: dict(session_id=k, turn_index=n, speaker=r["speaker"])
                for k, turns in conv.items() if re.fullmatch(r"session_\d+", k)
                for n, r in enumerate(turns)}
        yield texts, ages, meta, sample["qa"]


def evaluate(history, enc, make_db=None):
    texts, ages, meta, questions = history
    now = float(int(time.time()))
    db = make_db() if make_db else YantrikDB.with_default(":memory:")
    try:
        index = populate(db, texts, {i: now - a for i, a in ages.items()}, metadata=meta)
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        cost = {rid: lengths[i] for rid, i in index.items()}
        for qa in questions:
            q = qa["question"]
            t0 = time.perf_counter()
            vec = db.embed(q)
            hits = db.recall(query=q, query_embedding=vec, top_k=40, time_window=(0., now),
                             namespace="default", expand_entities=False, skip_reinforce=True)
            rows = eligible(hits, "default")
            t1 = time.perf_counter()
            extra = extend(db, q, vec, rows, "default")
            t2 = time.perf_counter()
            baseline = select_episode_hits(q, rows, count_tokens=lambda t: len(enc.encode_ordinary(t)))
            if baseline != select(q, rows, cost, context=False, voice=False):
                raise ValueError("base selector mismatch")
            picks = {"global": rows[:8], "prior": baseline}
            for key, pool in (("base", rows), ("wider", extra)):
                picks[key + "_voice"] = select(q, pool, cost, context=False)
                picks[key + "_pair"] = select(q, pool, cost, voice=False)
                picks[key + "_both"] = select(q, pool, cost)
            picks = {key: [index[r["rid"]] for r in v] for key, v in picks.items()}
            for ids in picks.values():
                first = picks["global"]
                if (ids[:3] != first[:3] or len(set(ids)) != len(ids) or len(ids) != len(first)
                        or sum(lengths[i] for i in ids) > sum(lengths[i] for i in first)):
                    raise ValueError("invalid output")
            group, old, scores = assess(qa, picks, lengths, ages)
            if group != "eligible":
                continue
            refs = set(qa["evidence"])
            sessions = {meta[i]["session_id"] for i in refs}
            for name, row in scores.items():
                row["sessions"] = sessions <= {meta[i]["session_id"] for i in picks[name]}
                candidates = extra if name.startswith("wider") else rows
                row["pool"] = refs <= {index[r["rid"]] for r in candidates}
            yield scores, len(sessions) > 1, old, t1 - t0, t2 - t1
    finally:
        db.close()


def summarize(data, enc, make_db=None):
    totals = defaultdict(lambda: defaultdict(Counter))
    timing = []
    runs = []
    for history in data:
        counts = Counter()
        for scores, multi, old, base_ms, extra_ms in evaluate(history, enc, make_db):
            timing.append((base_ms, extra_ms))
            counts["questions"] += 1
            for name, row in scores.items():
                counts[name] += row["complete"]
                for key in ["all"] + (["multi"] if multi else []) + (["older"] if old else []):
                    out = totals[key][name]
                    out["n"] += 1
                    for metric in ("complete", "any", "sessions", "tokens", "pool"):
                        out[metric] += row[metric]
                    for control in ("prior", "base_voice", "base_both"):
                        before = scores[control]["complete"]
                        out["won_" + control] += row["complete"] and not before
                        out["lost_" + control] += before and not row["complete"]
        runs.append(counts)
    return dict(totals=totals, histories=runs,
                median_ms=[round(statistics.median(t) * 1000, 2) for t in zip(*timing)])


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held"])
    args = parser.parse_args()
    print(json.dumps(summarize(histories(dataset(args.source, args.split)),
                               tiktoken.get_encoding("cl100k_base")), indent=2))
