"""Check that retrying an import preserves IDs, active count and ranked answers."""

import argparse
import json
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from yantrikdb.episode import recall_episode, record_session

from model_episode import factory
from temporal_expansion import dataset, eligibility, visible
from turn_replay import histories
from turn_transfer import history, read


def prepare(db, texts, ages, meta, now):
    vectors = {i: db.embed(text) for i, text in texts.items()}
    identifiers = {}
    retryable = []

    def write(indices):
        start = meta[indices[0]]
        turns = []
        for j, i in enumerate(indices):
            assert meta[i]["turn_index"] == start["turn_index"] + j
            author = meta[i]["speaker"]
            turns.append((author, texts[i].removeprefix(author + ": ")))
        return record_session(db, start["session_id"], turns, namespace="default",
                              created_at=now - ages[indices[0]], start_index=start["turn_index"],
                              embeddings=[vectors[i] for i in indices])

    def group(i):
        m = meta[i]
        if not texts[i].removeprefix(m["speaker"] + ": ").strip():
            return None
        return m["session_id"], ages[i]

    for key, items in groupby(texts, key=group):
        ids = list(items)
        if key is None:
            # Retain blank source messages as distractors. The transcript
            # helper refuses them, so never attempt to retry those writes.
            for i in ids:
                identifiers[i] = db.record(texts[i], metadata=meta[i], created_at=now - ages[i],
                                           embedding=vectors[i])
        else:
            for n in range(0, len(ids), 100):
                chunk = ids[n:n + 100]
                identifiers.update(zip(chunk, write(chunk), strict=True))
            retryable.extend(ids)
    if len(set(identifiers.values())) != len(texts):
        raise ValueError("lost a turn during import")

    def retry():
        count = 0
        targets = set(list(texts)[::5])
        for i in retryable:
            if i in targets:
                if write([i]) != [identifiers[i]]:
                    raise ValueError("retry changed a record ID")
                count += 1
        return count

    return {rid: i for i, rid in identifiers.items()}, retry, len(texts) - len(retryable)


def evaluate(data, make_db, enc):
    totals = defaultdict(Counter)
    for texts, ages, meta, questions in data:
        db = make_db()
        try:
            now = float(int(time.time()))
            index, retry, blank = prepare(db, texts, ages, meta, now)
            lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
            costs = {texts[i]: n for i, n in lengths.items()}
            cases = [(qa["question"], refs) for qa in questions
                     for group, refs in [eligibility(qa, texts)] if group == "eligible"]

            def select(q):
                hits = recall_episode(db, q, namespace="default", count_tokens=costs.__getitem__,
                                      search_session_times=True, time_window=(0., now))
                return [index[r["rid"]] for r in hits]

            old = [select(q) for q, _ in cases]
            attempts = retry()
            if db.stats()["active_memories"] != len(texts):
                raise ValueError("active memory count changed")
            totals["store"].update(turns=len(texts), retries=attempts, blank=blank)
            for (q, refs), prior in zip(cases, old, strict=True):
                after = select(q)
                if prior != after:
                    raise ValueError("ordered hits changed on retry")
                shown, _ = visible(after, lengths)
                multi = len({meta[i]["session_id"] for i in refs}) > 1
                for group in (("all", "multi") if multi else ("all",)):
                    totals[group].update(n=1, complete=int(refs <= shown), any=int(bool(refs & shown)))
        finally:
            db.close()
    return totals


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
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
    print(json.dumps(evaluate(data, factory(args.cache, "base"),
                              tiktoken.get_encoding("cl100k_base"))))
