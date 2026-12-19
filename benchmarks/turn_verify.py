"""Compare the opt-in Python API to the frozen prototype on the same engine responses."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from yantrikdb import YantrikDB
from yantrikdb.episode import recall_episode, session_records

from temporal_expansion import assess, dataset, populate
from turn_pairs import extend, select
from turn_replay import histories
from turn_transfer import history, read


class Trace:
    """Read each search once. Replay identical inputs for direct policy comparisons."""

    def __init__(self, db):
        self.db = db
        self.by_window = {}

    def embed(self, text):
        return self.db.embed(text)

    def recall(self, **kw):
        window = kw["time_window"]
        if window not in self.by_window:
            self.by_window[window] = self.db.recall(**kw)
        return self.by_window[window]


def verify(data, enc):
    counts = Counter()
    for texts, ages, meta, questions in data:
        db = YantrikDB.with_default(":memory:")
        now = float(int(time.time()))
        try:
            prepared = {}
            for i, m in meta.items():
                name = m["speaker"]
                body = texts[i].removeprefix(name + ": ")
                if not body.strip():
                    counts["empty_turns_skipped"] += 1
                    continue
                item, = session_records(m["session_id"], [(name, body)], namespace="default",
                                        created_at=now - ages[i], start_index=m["turn_index"])
                if item["text"] != texts[i] or item["metadata"] != m:
                    raise ValueError("session metadata mismatch")
                prepared[i] = item["metadata"]
            if set(prepared) != set(texts):
                counts["affected_histories"] += 1
                if any(i not in prepared for q in questions for i in q.get("evidence", [])):
                    raise ValueError("skipped a reference")
                texts = {i: t for i, t in texts.items() if i in prepared}
            index = populate(db, texts, {i: now - a for i, a in ages.items()}, metadata=prepared)
            lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
            cost = {rid: lengths[i] for rid, i in index.items()}
            for qa in questions:
                trace = Trace(db)
                q = qa["question"]
                args = dict(namespace="default", time_window=(0., now),
                            count_tokens=lambda t: len(enc.encode_ordinary(t)))
                wide = recall_episode(trace, q, search_session_times=True, **args)
                base = trace.by_window[(0., now)]
                single = recall_episode(trace, q, **args)
                voice = recall_episode(trace, q, use_context=False, search_session_times=True, **args)
                expanded = extend(trace, q, trace.embed(q), base, "default")
                if len(trace.by_window) > 3:
                    raise ValueError("excess calls")
                picks = {"global": [index[h["rid"]] for h in base[:8]]}
                for key, actual, pool in (("wider_both", wide, expanded), ("base_both", single, base),
                                          ("wider_voice", voice, expanded)):
                    expected = select(q, pool, cost, context=key != "wider_voice")
                    if actual != expected:
                        raise ValueError(f"{key} differed from the reference")
                    picks[key] = [index[h["rid"]] for h in actual]
                group, _, scores = assess(qa, picks, lengths, ages)
                counts["checked"] += 1
                if group == "eligible":
                    counts["eligible"] += 1
                    for key, row in scores.items():
                        counts[key] += row["complete"]
        finally:
            db.close()
    return counts


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard")
    part = slice(args.index, None, args.shards)
    if args.split in ("dev", "held"):
        data = histories(dataset(args.source, args.split)[part])
    else:
        data = map(history, read(args.source, args.split == "remainder")[part])
    print(json.dumps(verify(data, tiktoken.get_encoding("cl100k_base"))))
