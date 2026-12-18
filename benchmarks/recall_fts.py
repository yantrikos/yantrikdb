"""Public LongMemEval-S parity and latency check for #449.

Use the baseline binding for build and the first run. Switch Python environments
for the candidate run. Use a new scratch directory, never a live database.

    python benchmarks/recall_fts.py build longmemeval_s_cleaned.json dir
    python benchmarks/recall_fts.py run dir baseline.json
    python benchmarks/recall_fts.py run dir candidate.json
    python benchmarks/recall_fts.py compare baseline.json candidate.json
"""

import hashlib
import json
import shutil
import statistics
import struct
import sys
import time
from pathlib import Path


def engine(path):
    from yantrikdb import _yantrikdb_rust as binding

    binary = Path(binding.__file__)
    print(
        "Binding", binary, hashlib.sha256(binary.read_bytes()).hexdigest(), flush=True
    )
    YantrikDB = binding.YantrikDB

    db = YantrikDB(str(path), embedding_dim=64)
    model = YantrikDB.with_default(":memory:")
    return db, model


def build(source, directory):
    directory.mkdir()
    db, model = engine(directory / "fixture.db")
    # Preserve one set of rids across binaries. Record times in the future
    # clamp age to zero so separate processes can compare scores bit for bit.
    seen = set()
    batch = []
    for question in json.loads(source.read_text(encoding="utf-8")):
        for session in question["haystack_sessions"]:
            for turn in session:
                text = turn["content"].strip()
                if not text or text in seen:
                    continue
                i = len(seen)
                seen.add(text)
                ns = "large" if i < 76000 else "medium" if i < 105000 else "small"
                # Insert public fixture rows via the engine's SQL proxy. This
                # exercises its real FTS triggers without replaying the
                # entire write pipeline. Reopen before making any queries.
                batch.extend(
                    (
                        f"lme-{i:06}",
                        text,
                        struct.pack("<64f", *model.embed(text)).hex(),
                        ns,
                        0.75 if ns == "small" and i % 10 == 0 else 0.5,
                    )
                )
                if len(batch) == 500:
                    row = "(?, ?, unhex(?), ?, ?, 4102444800, 4102444800, 4102444800)"
                    db._conn.execute(
                        "INSERT INTO memories (rid,text,embedding,namespace,importance,"
                        "created_at,updated_at,last_access) VALUES "
                        + ",".join([row] * 100),
                        tuple(batch),
                    )
                    batch.clear()
                if len(seen) % 5000 == 0:
                    print("ingested", len(seen), flush=True)
                if len(seen) == 110000:
                    db.close()
                    model.close()
                    return
    raise ValueError("insufficient distinct public turns")


def run(directory, output):
    from tempfile import TemporaryDirectory

    # Repeated words, ASCII case variants, common and rare terms.
    words = (
        "planning travel family weekend trip flights budget hotels activities "
        "recommendations restaurants museums friends schedule airport city "
        "explore visit tickets train guide holiday children booking hiking"
    ).split()
    words = (words + [word.upper() for word in words]) * 4
    cells = {}
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "run.db"
        shutil.copyfile(directory / "fixture.db", path)
        db, model = engine(path)
        try:
            assert db.stats()["active_memories"] == 110000
            for ns in ("large", "small", "empty"):
                for size in (5, 30, 200):
                    query = " ".join(words[:size])
                    times, results = [], []
                    for _ in range(5):
                        start = time.perf_counter()
                        hits = db.recall(
                            query=query,
                            query_embedding=model.embed(query),
                            top_k=10,
                            namespace=ns,
                            skip_reinforce=True,
                        )
                        times.append((time.perf_counter() - start) * 1000)
                        assert len(hits) == (0 if ns == "empty" else 10)
                        results.append(
                            [
                                [h["rid"], h["score"].hex(), h["why_retrieved"]]
                                for h in hits
                            ]
                        )
                    label = f"{ns}-{size}"
                    print(label, statistics.median(times), "ms", flush=True)
                    cells[label] = dict(ms=times, results=results)
        finally:
            db.close()
            model.close()
    output.write_text(json.dumps(cells), encoding="utf-8")


def compare(before, after):
    a, b = [json.loads(p.read_text(encoding="utf-8")) for p in (before, after)]
    assert len(a) == 9 and a.keys() == b.keys()
    total = 0
    for label, cell in a.items():
        other = b[label]
        same = sum(
            x == y for x, y in zip(cell["results"], other["results"], strict=True)
        )
        total += same
        print(
            label,
            same,
            "/5",
            *(round(statistics.median(c["ms"]), 2) for c in (cell, other)),
        )
    print(total, "/45 identical")
    if total != 45:
        raise SystemExit(1)


if __name__ == "__main__":
    {"build": build, "run": run, "compare": compare}[sys.argv[1]](
        *map(Path, sys.argv[2:])
    )
