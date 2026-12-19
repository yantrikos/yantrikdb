"""Replay the opt-in selector with real hit metadata and no external speaker roster."""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from yantrikdb import YantrikDB
from yantrikdb.episode import select_episode_hits

from associative_pool import adjacent
from episode_select import clues, message, select
from temporal_expansion import assess, dataset, populate, read_turns


def verify(samples, enc):
    totals = {"eligible": Counter(), "multi": Counter()}
    times = []
    for sample in samples:
        conversation = sample["conversation"]
        texts, ages = read_turns(conversation)
        sessions = adjacent(conversation)
        speakers = {row["dia_id"]: row["speaker"] for key in {s[0] for s in sessions.values()}
                    for row in conversation[key]}

        def count(text):
            return len(enc.encode_ordinary(text))

        lengths = {i: count(t) for i, t in texts.items()}
        messages = {i: message(speakers[i], sessions[i][0], t.removeprefix(speakers[i] + ": "),
                               lengths[i]) for i, t in texts.items()}
        db = YantrikDB.with_default(":memory:")
        now = float(int(time.time()))
        try:
            index = populate(db, texts, {i: now - a for i, a in ages.items()},
                             metadata={i: {"speaker": name} for i, name in speakers.items()})
            for qa in sample["qa"]:
                q = qa["question"]
                start = time.perf_counter()
                hits = db.recall(query=q, query_embedding=db.embed(q), top_k=40,
                                 time_window=(0., now), namespace="default", skip_reinforce=True,
                                 expand_entities=False)
                mid = time.perf_counter()
                selected = select_episode_hits(q, hits, count_tokens=count)
                end = time.perf_counter()
                pool = [index[h["rid"]] for h in hits]
                result = [index[h["rid"]] for h in selected]
                names, topic, _ = clues(q, {m.speaker for m in messages.values()})
                expected = select(pool, pool, messages, names, topic, complement=False)
                if any(h["metadata"]["speaker"] != speakers[index[h["rid"]]] for h in hits):
                    raise ValueError("speaker metadata failed to round-trip")
                picks = {"global": pool[:8], "episode": result}
                group, _, stats = assess(qa, picks, lengths, ages)
                if (result[:3] != pool[:3] or len(result) != len(set(result))
                        or len(result) != len(pool[:8]) or not set(result) <= set(pool)
                        or sum(lengths[i] for i in result) > sum(lengths[i] for i in pool[:8])):
                    raise ValueError("selection broke a budget or candidate invariant")
                if group != "eligible":
                    continue
                times.append((mid - start, end - start, end - mid))
                multi = len({sessions[i][0] for i in qa["evidence"]}) > 1
                for key in (("eligible", "multi") if multi else ("eligible",)):
                    c = totals[key]
                    c["n"] += 1
                    c["different_from_reference"] += result != expected
                    for metric in ("complete", "any", "tokens"):
                        for policy, row in stats.items():
                            c[policy + "_" + metric] += row[metric]
                    a, b = stats["global"]["complete"], stats["episode"]["complete"]
                    c["won"] += b and not a
                    c["lost"] += a and not b
        finally:
            db.close()
    return dict(totals=totals, median_ms=[round(statistics.median(t) * 1000, 3) for t in zip(*times)])


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held"])
    args = parser.parse_args()
    print(json.dumps(verify(dataset(args.source, args.split), tiktoken.get_encoding("cl100k_base")),
                     indent=2))
