"""Post-hoc checks for model-dependent text spend. Keep only aggregate counts."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from yantrikdb import YantrikDB
from yantrikdb.episode import _pack_turns

from model_episode import factory
from temporal_expansion import dataset, eligibility, populate, visible
from turn_pairs import eligible, extend, select
from turn_replay import histories


def replay(samples, enc, open_model):
    groups = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions in histories(samples):
        now = float(int(time.time()))
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        tokens_by_text = {text: lengths[i] for i, text in texts.items()}

        def packed(ids, cap):
            rows = [{"rid": i, "text": texts[i]} for i in ids]
            return {r["rid"] for r in _pack_turns(rows, tokens_by_text.__getitem__, cap)}

        dbs = []
        try:
            for create in (lambda: YantrikDB.with_default(":memory:"), open_model):
                db = create()
                dbs.append(db)
            indices = [populate(db, texts, {i: now - a for i, a in ages.items()}, metadata=meta)
                       for db in dbs]
            for qa in questions:
                q = qa["question"]
                pools = []
                for db, ids in zip(dbs, indices):
                    vec = db.embed(q)
                    base = db.recall(query=q, query_embedding=vec, top_k=40, time_window=(0., now),
                                     namespace="default", expand_entities=False, skip_reinforce=True)
                    rows = extend(db, q, vec, eligible(base, "default"), "default")
                    pools.append([dict(r, rid=ids[r["rid"]]) for r in rows])
                small, large = pools
                # Preserve the first eight of the 256-dim search. Append new IDs
                # in their original order from the 64-dim search, up to 80.
                merged = {r["rid"]: r for r in large}
                for r in small:
                    merged.setdefault(r["rid"], r)
                picks = [[r["rid"] for r in select(q, pool, lengths)]
                         for pool in (small, large, list(merged.values())[:80])]
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                multi = len({meta[i]["session_id"] for i in refs}) > 1
                limits = {"full": 2048, "prior": visible(picks[0], lengths)[1],
                          "fixed": 240, "minimum": min(visible(p, lengths)[1] for p in picks[:2])}
                for key in (("all", "multi") if multi else ("all",)):
                    for mode, cap in limits.items():
                        c = groups[key][mode]
                        c["n"] += 1
                        shown = [visible(ids, lengths, cap)[0] for ids in picks]
                        for name, ids, seen in zip(("small", "large", "union"), picks, shown):
                            whole = packed(ids, cap)
                            c[name + "_whole"] += refs <= whole
                            c[name + "_whole_any"] += bool(refs & whole)
                            c[name + "_whole_gain"] += refs <= whole and not refs <= seen
                            c[name + "_whole_loss"] += refs <= seen and not refs <= whole
                            c[name] += refs <= seen
                            c[name + "_any"] += bool(refs & seen)
                            c[name + "_gain"] += refs <= seen and not refs <= shown[0]
                            c[name + "_loss"] += refs <= shown[0] and not refs <= seen
        finally:
            for db in dbs:
                db.close()
    return groups


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard")
    samples = dataset(args.source, "held")[args.index::args.shards]
    print(json.dumps(replay(samples, tiktoken.get_encoding("cl100k_base"),
                            factory(args.cache, "base"))))
