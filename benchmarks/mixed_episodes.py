"""Compare caller-visible episode selection after dropping every tenth author label."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from yantrikdb.episode import _expand_turns, _neighbors, _select, recall_episode

from model_episode import factory
from session_depth import expand
from temporal_expansion import assess, dataset, eligibility, populate
from turn_replay import histories
from turn_transfer import history, read
from turn_verify import Trace


def evaluate(data, make_db, enc, *, clean=False, compare_probes=False):
    totals = {"all": Counter(), "multi": Counter()}
    for texts, ages, original, questions in data:
        # Leave ordering, bodies and session positions intact. Do not infer an
        # author from the text when trusted metadata is unavailable.
        meta = {i: dict(m) for i, m in original.items()}
        if not clean:
            for i in list(texts)[::10]:
                meta[i].pop("speaker")
        lengths = {i: len(enc.encode_ordinary(t)) for i, t in texts.items()}
        cost = {t: lengths[i] for i, t in texts.items()}
        now = float(int(time.time()))
        db = make_db()
        try:
            index = populate(db, texts, {i: now - age for i, age in ages.items()}, metadata=meta)
            for qa in questions:
                q = qa["question"]
                traced = Trace(db)
                mixed = recall_episode(traced, q, namespace="default", time_window=(0., now),
                                       count_tokens=cost.__getitem__, search_session_times=True)
                base = traced.by_window[(0., now)]
                if len(base) != 40:
                    raise ValueError("expected a full pool")
                # Replay any baseline-only probes on the same stable fixture.
                def fetch(window):
                    if window not in traced.by_window:
                        return traced.recall(query=q, query_embedding=db.embed(q), time_window=window,
                                             namespace="default", top_k=40, skip_reinforce=True,
                                             expand_entities=False)
                    return traced.by_window[window]

                if compare_probes:
                    # Original scheduling let notes with session positions take
                    # either probe. These fixtures have unique positions.
                    stamps = list(dict.fromkeys(r["created_at"] for r in base))[:2]
                    rows = expand(base, stamps, fetch)
                    links = _neighbors(rows)
                else:
                    rows, links = _expand_turns(base, fetch)
                prior = _select(rows, q, cost.__getitem__, voice=True, links=links,
                                preserve_unlabelled=compare_probes)
                if clean and prior != mixed:
                    raise ValueError("fully labelled selection changed")
                for j, item in enumerate(mixed):
                    if (not item["metadata"].get("speaker") or
                            not base[j]["metadata"].get("speaker")) and base[j] != item:
                        raise ValueError("an unlabelled note moved")
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                picks = {key: [index[r["rid"]] for r in hits]
                         for key, hits in (("global", base[:8]), ("prior", prior), ("mixed", mixed))}
                if (len(set(picks["mixed"])) != 8 or picks["global"][:3] != picks["mixed"][:3]
                        or sum(lengths[i] for i in picks["mixed"]) > sum(lengths[i] for i in picks["global"])):
                    raise ValueError("invalid selection")
                _, _, scores = assess(qa, picks, lengths, ages)
                multi = len({meta[i]["session_id"] for i in refs}) > 1
                for key in (("all", "multi") if multi else ("all",)):
                    c = totals[key]
                    c["n"] += 1
                    for metric in ("complete", "any"):
                        a, b = scores["prior"][metric], scores["mixed"][metric]
                        c["prior_" + metric] += a
                        c["mixed_" + metric] += b
                        c[metric + "_won"] += b and not a
                        c[metric + "_lost"] += a and not b
        finally:
            db.close()
    return totals


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--compare-probes", action="store_true")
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
                              tiktoken.get_encoding("cl100k_base"), clean=args.clean,
                              compare_probes=args.compare_probes)))
