"""Separate recent replacements and public longer-history transfer checks."""

import argparse
import hashlib
import json
import shutil
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path

from window_fusion import ARMS, choose, sha, trial, vectors
from window_histories import PARSERS, fingerprint, history

LME = "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f"
CELL = ("knowledge-update", "multi-session")


def recent():
    data = [history(seed, True) for seed in range(1200, 1212)]
    for sample in data:
        rows = sample["rows"]
        targets = {
            (p, q["field"])
            for q in sample["queries"]
            for p in q["projects"]
            if q["group"] != "state"
        }
        for project, field in sorted(targets):
            positions = [
                i
                for i, (_, t) in enumerate(rows)
                for pattern in PARSERS
                if (m := pattern.fullmatch(t))
                and (m["project"], m["field"]) == (project, field)
            ]
            _, middle, latest = positions
            for i, days in [(middle, 6), (latest, 1)]:
                rows[i] = days + rows[i][0] % 1, rows[i][1]
    return data


def read_array(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != LME:
            raise ValueError("wrong public file")
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as f:
        buf = f.read(1 << 23).lstrip()
        if not buf.startswith("["):
            raise ValueError("expected array")
        buf = buf[1:]
        while True:
            buf = buf.lstrip(" \r\n\t,")
            if buf.startswith("]"):
                return
            try:
                item, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                more = f.read(1 << 23)
                if not more:
                    raise
                buf += more
            else:
                yield item
                buf = buf[end:]


def stamp(value):
    return datetime.strptime(value, "%Y/%m/%d (%a) %H:%M")


def public(path):
    counts = dict.fromkeys(CELL, 0)
    for item in read_array(path):
        kind, key = item["question_type"], item["question_id"]
        if kind not in counts or counts[kind] == 6 or "_abs" in key:
            continue
        rows, gold = [], {}
        ref = stamp(item["question_date"])
        future = False
        for sid, when, turns in zip(
            item["haystack_session_ids"],
            item["haystack_dates"],
            item["haystack_sessions"],
            strict=True,
        ):
            age = (ref - stamp(when)).total_seconds()
            for turn in turns:
                if age < 0:
                    future |= bool(turn.get("has_answer"))
                    continue
                if turn.get("has_answer"):
                    gold[len(rows)] = sid
                rows.append((age, turn["content"]))
        if (
            future
            or not 1 <= len(gold) <= 8
            or set(gold.values()) != set(item["answer_session_ids"])
        ):
            continue
        counts[kind] += 1
        yield {
            "seed": key,
            "group": kind,
            "rows": rows,
            "question": item["question"],
            "gold": gold,
        }
        if sum(counts.values()) == 12:
            return
    raise ValueError("insufficient public histories")


def public_trial(sample, root, embed):
    from yantrikdb import Backpressure, YantrikDB

    rows, query = sample["rows"], sample["question"]
    now = int(time.time())
    path = root / "source.db"
    db = YantrikDB(str(path), embedding_dim=64)
    ids = []
    try:
        vector = embed([query])[0]
        if len(vector) != 64:
            raise ValueError("unexpected dimension")
        for start in range(0, len(rows), 100):
            batch = [
                {"created_at": now - age, "text": text, "embedding": embed([text])[0]}
                for age, text in rows[start : start + 100]
            ]
            deadline = time.monotonic() + 45
            while True:
                try:
                    ids.extend(db.record_batch(batch))
                    break
                except Backpressure:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.05)
    finally:
        db.close()
    if len(set(ids)) != len(rows):
        raise ValueError("incomplete ingest")
    index = {rid: i for i, rid in enumerate(ids)}
    result = {"seed": sample["seed"], "group": sample["group"], "n": len(rows)}
    dbs = {}
    try:
        wal = Path(str(path) + "-wal")
        if wal.exists() and wal.stat().st_size:
            raise ValueError("uncheckpointed database")
        for arm in ARMS:
            clone = shutil.copyfile(path, root / f"{arm}.db")
            dbs[arm] = YantrikDB(str(clone), embedding_dim=64)
            if dbs[arm].stats()["active_memories"] != len(rows):
                raise ValueError("incomplete snapshot")
        times = {k: [] for k in ARMS}
        for rep in range(5):
            for arm in ARMS[rep:] + ARMS[:rep]:

                def search(seconds, k, arm=arm):
                    bounds = (now - seconds if seconds else 0.0, now)
                    hits = dbs[arm].recall(
                        query=query,
                        query_embedding=vector,
                        top_k=k,
                        time_window=bounds,
                        expand_entities=False,
                        skip_reinforce=True,
                    )
                    if any(not bounds[0] <= h["created_at"] <= now for h in hits):
                        raise ValueError("time leakage")
                    return hits

                begin = time.perf_counter()
                hits, calls, _ = choose(arm, search, query, 2.0)
                times[arm].append((time.perf_counter() - begin) * 1000)
                if rep:
                    continue
                picked = [index[h["rid"]] for h in hits]
                gold = sample["gold"]
                result[arm] = {
                    "ids": picked,
                    "calls": calls,
                    "complete": set(gold) <= set(picked),
                    "sessions": {gold[i] for i in picked if i in gold}
                    == set(gold.values()),
                }
        for arm in ARMS:
            result[arm]["ms"] = statistics.median(times[arm])
        return result
    finally:
        for clone_db in dbs.values():
            clone_db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("public_file", type=Path)
    parser.add_argument("--run", choices=["public", "recent"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected")
    args = parser.parse_args()
    if not args.run:
        print("recent", fingerprint(recent()))
        print("public", fingerprint(list(public(args.public_file))))
        return
    import yantrikdb._yantrikdb_rust as native

    import window_fusion
    import window_histories

    samples = recent() if args.run == "recent" else list(public(args.public_file))
    if fingerprint(samples) != args.expected:
        raise ValueError("wrong slice")
    metadata = {
        "engine": sha(native.__file__),
        "policy": sha(window_fusion.__file__),
        "generator": sha(window_histories.__file__),
        "runner": sha(__file__),
        "split": args.run,
        "corpus": args.expected,
    }
    cutoffs = json.loads(Path(__file__).with_name("window_cutoffs.json").read_text())
    with args.output.open("x", encoding="utf8") as f:
        for dim in (64,) if args.run == "public" else (64, 256, 384):
            embed = vectors(dim)
            if dim == 384:
                import yantrikdb_mcp.embedder as backend

                metadata["onnx_adapter"] = sha(backend.__file__)
            for sample in samples:
                with tempfile.TemporaryDirectory() as tmp:
                    records = (
                        [public_trial(sample, Path(tmp), embed)]
                        if args.run == "public"
                        else trial(sample, dim, embed, cutoffs[str(dim)], Path(tmp))
                    )
                print(
                    json.dumps(dict(metadata, dim=dim, records=records)),
                    file=f,
                    flush=True,
                )
                print(dim, sample["seed"], flush=True)


if __name__ == "__main__":
    main()
