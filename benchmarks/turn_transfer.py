"""Transfer the frozen turn-pair policies to full LongMemEval S histories."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from turn_replay import summarize

SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def read(path, remainder=False):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected LongMemEval S snapshot")
    counts = Counter()
    samples, rest = [], []
    for sample in json.loads(raw):
        kind = sample["question_type"]
        if sample["question_id"].endswith("_abs"):
            continue
        if counts[kind] >= 10:
            rest.append(sample)
            continue
        counts[kind] += 1
        samples.append(sample)
    if len(samples) != 60 or len(counts) != 6:
        raise ValueError("incomplete transfer sample")
    if len(rest) != 410:
        raise ValueError("unexpected number of transfer questions")
    return rest if remainder else samples


def date(value):
    return datetime.strptime(value[:10] + " " + value[-5:], "%Y/%m/%d %H:%M")


def history(sample):
    texts, ages, meta = {}, {}, {}
    refs = []
    days = [date(t) for t in sample["haystack_dates"]]
    latest = max(days)
    for k, (session, day) in enumerate(zip(sample["haystack_sessions"], days, strict=True)):
        for n, row in enumerate(session):
            i = len(texts)
            speaker = row["role"]
            texts[i] = speaker + ": " + row["content"]
            ages[i] = (latest - day).total_seconds()
            meta[i] = dict(speaker=speaker, session_id=str(k), turn_index=n)
            if row.get("has_answer") is True:
                refs.append(i)
    return texts, ages, meta, [dict(question=sample["question"], category=1, evidence=refs)]


def run(samples, enc):
    source = [history(s) for s in samples]
    result = summarize(source, enc)
    by_type = {}
    for sample, row in zip(samples, result.pop("histories"), strict=True):
        by_type.setdefault(sample["question_type"], Counter()).update(row)
    result["types"] = by_type
    result["sessions"] = sum(len(s["haystack_sessions"]) for s in samples)
    result["turns"] = sum(len(h[0]) for h in source)
    result["long_refs"] = sum(any(len(enc.encode_ordinary(texts[i])) > 256 for i in q[0]["evidence"])
                              for texts, _, _, q in source)
    result["evidence_count"] = Counter(len(h[3][0]["evidence"]) for h in source)
    return result


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--remainder", action="store_true")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard index")
    samples = read(args.source, args.remainder)[args.index::args.shards]
    print(json.dumps(run(samples, tiktoken.get_encoding("cl100k_base")), indent=2))
