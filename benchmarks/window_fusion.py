"""Evaluate a recent-only stop against a merged recent and global search."""

import argparse
import hashlib
import json
import re
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from window_histories import answer, corpus, fingerprint

ARMS = ("global", "repeat", "depth", "fusion", "gate")
HASHES = {
    "dev": "65316194d13fd409d10af5895a2db2a6b210901c61775a95f5c22b4304e68dc6",
    "held": "39baaf35231dead526c9ea1798d2e880e8aad16b3f4aef9e5efe18f4bfc2135e",
}
WEEK = 7 * 86400


def terms(s):
    return set(re.findall(r"[^\W_]{2,}", s.casefold()))


def score(query_terms, hit):
    coverage = len(query_terms & terms(hit["text"])) / max(1, len(query_terms))
    return 0.65 * hit["scores"]["similarity"] + 0.35 * coverage


def choose(arm, search, query, cutoff):
    if arm in ("global", "repeat"):
        return search(None, 8), 1, None
    tokens = terms(query)
    pool = {}
    best = None
    if arm == "depth":
        calls = 1
        main = search(None, 16)
        recent = []
    else:
        recent = search(WEEK, 8)
        best = max((score(tokens, h) for h in recent), default=-1.0)
        stop = arm == "gate" and best >= cutoff and bool(recent)
        main = [] if stop else search(None, 8)
        calls = 1 if stop else 2
    for h in main + recent:
        pool.setdefault(h["rid"], h)
    ranked = sorted(pool.values(), key=lambda h: score(tokens, h), reverse=True)
    return ranked[:8], calls, best


def tune(rows):
    # Dev Gate always returns just the recent pool. Evaluate counterfactual
    # stops against Fusion, using both reader and evidence correctness.
    for k in range(30, 101, 5):
        stops = [r for r in rows if r["best"] >= k / 100]
        if stops and all(
            not r["fusion"][m] or r["gate"][m]
            for r in stops
            for m in ("exact", "complete")
        ):
            return k / 100
    return 2.0


def vectors(dim):
    from yantrikdb import YantrikDB

    if dim == 384:
        from yantrikdb_mcp.embedder import OnnxEmbedder

        model = OnnxEmbedder()
        return lambda texts: [
            v
            for i in range(0, len(texts), 32)
            for v in model.embed_batch(texts[i : i + 32])
        ]
    if dim == 64:
        model = YantrikDB.with_default(":memory:")
    else:
        model = YantrikDB(":memory:", embedding_dim=dim)
        model.set_embedder_named("potion-base-8M")
    return lambda texts: [model.embed(t) for t in texts]


def trial(sample, dim, embed, cutoff, root):
    from yantrikdb import YantrikDB

    rows, queries = sample["rows"], sample["queries"]
    now = int(time.time())
    documents = embed([t for age, t in rows])
    questions = embed([q["question"] for q in queries])
    items = [
        {"created_at": now - age * 86400, "text": t, "embedding": v}
        for (age, t), v in zip(rows, documents, strict=True)
    ]
    if any(len(v) != dim for v in documents + questions):
        raise ValueError("wrong vector dimension")
    path = root / "seed.db"
    db = YantrikDB(str(path), embedding_dim=dim)
    try:
        ids = db.record_batch(items)
        if len(set(ids)) != len(rows) or db.stats()["active_memories"] != len(rows):
            raise ValueError("record count mismatch")
    finally:
        db.close()
    index = {rid: i for i, rid in enumerate(ids)}
    dbs = {}
    try:
        if (
            Path(str(path) + "-wal").exists()
            and Path(str(path) + "-wal").stat().st_size
        ):
            raise ValueError("uncheckpointed database")
        for arm in ARMS:
            clone = shutil.copyfile(path, root / f"{arm}.db")
            dbs[arm] = YantrikDB(str(clone), embedding_dim=dim)
            if dbs[arm].stats()["active_memories"] != len(rows):
                raise ValueError("snapshot mismatch")
        out = []
        for qi, (q, vector) in enumerate(zip(queries, questions, strict=True)):
            row = {"seed": sample["seed"], "q": qi, "group": q["group"]}
            timing = {arm: [] for arm in ARMS}
            for rep in range(5):
                offset = (qi + rep) % len(ARMS)
                for arm in ARMS[offset:] + ARMS[:offset]:

                    def search(seconds, k, arm=arm, q=q, vector=vector):
                        bounds = (now - seconds if seconds else 0.0, now)
                        hits = dbs[arm].recall(
                            query=q["question"],
                            query_embedding=vector,
                            top_k=k,
                            time_window=bounds,
                            expand_entities=False,
                            skip_reinforce=True,
                        )
                        if any(not bounds[0] <= h["created_at"] <= now for h in hits):
                            raise ValueError("invalid creation time")
                        return hits

                    start = time.perf_counter()
                    hits, calls, best = choose(arm, search, q["question"], cutoff)
                    timing[arm].append((time.perf_counter() - start) * 1000)
                    if rep:
                        continue
                    picked = [index[h["rid"]] for h in hits]
                    if len(set(picked)) != len(picked) or len(picked) > 8:
                        raise ValueError("invalid output")
                    if arm == "gate":
                        row["best"] = best
                    observed = answer(
                        rows, picked, {k: q[k] for k in ("projects", "field", "first")}
                    )
                    row[arm] = {
                        "ids": picked,
                        "exact": observed == q["values"],
                        "complete": set(q["gold"]) <= set(picked),
                        "calls": calls,
                    }
            for arm in ARMS:
                row[arm]["ms"] = statistics.median(timing[arm])
            out.append(row)
        return out
    finally:
        for copy in dbs.values():
            copy.close()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    import yantrikdb._yantrikdb_rust as native

    import window_histories

    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=HASHES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = corpus(args.split)
    if fingerprint(data) != HASHES[args.split]:
        raise ValueError("history fingerprint mismatch")
    metadata = {
        "split": args.split,
        "corpus": HASHES[args.split],
        "engine": sha(native.__file__),
        "runner": sha(__file__),
        "histories": sha(window_histories.__file__),
    }
    if args.split == "held":
        cutoffs = json.loads(
            Path(__file__).with_name("window_cutoffs.json").read_text()
        )
    else:
        cutoffs = {}
    with args.output.open("x", encoding="utf-8") as stream:
        for dim in (64, 256, 384):
            embed = vectors(dim)
            if dim == 384:
                import yantrikdb_mcp.embedder as backend

                metadata["onnx_adapter"] = sha(backend.__file__)
            cutoff = cutoffs[str(dim)] if args.split == "held" else -2.0
            records = []
            for sample in data:
                with tempfile.TemporaryDirectory() as tmp:
                    records.extend(trial(sample, dim, embed, cutoff, Path(tmp)))
            if args.split == "dev":
                cutoffs[str(dim)] = tune(records)
            print(
                json.dumps(dict(metadata, dim=dim, cutoff=cutoff, records=records)),
                file=stream,
                flush=True,
            )
            print(dim, len(records), cutoffs[str(dim)], flush=True)


if __name__ == "__main__":
    run()
