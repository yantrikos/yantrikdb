"""Exploratory reply pairing on frozen positions. Uses no support labels."""

import hashlib
import json
import re
import sys
from pathlib import Path

import tiktoken

from widen_score import report

HISTORY = re.compile(r"\b(before|original(?:ly)?|previous(?:ly)?|used to|earlier|former(?:ly)?)\b", re.I)


def pair(query, sessions, candidates, picks, enc, *, guard):
    """Keep seven positions. Only the eighth can yield to a direct response."""
    if len(picks) != 8 or (guard and HISTORY.search(query)):
        return picks
    i, j = picks[0]
    reply = (i, j + 1)
    if reply in picks or reply not in candidates or j + 1 >= len(sessions[i]):
        return picks
    lead, answer = sessions[i][j:j + 2]
    if lead.get("role") != "assistant" or answer.get("role") != "user":
        return picks
    text = answer["content"].strip()
    if not lead["content"].rstrip().endswith("?") or not text or "?" in text:
        return picks
    if len(enc.encode_ordinary(text)) > 64:
        return picks
    return picks[:7] + [reply]


def run(path, ranks, selected, output):
    enc = tiktoken.get_encoding("cl100k_base")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    data = json.loads(path.read_text(encoding="utf8"))
    with (
        ranks.open(encoding="utf8") as r,
        selected.open(encoding="utf8") as s,
        output.open("x", encoding="utf8") as out,
    ):
        for q, a, b in zip(data, r, s, strict=True):
            row, saved = json.loads(a), json.loads(b)
            if (row["sha256"] != digest or saved["sha256"] != digest
                    or row["id"] != q["question_id"] or saved["id"] != q["question_id"]):
                raise ValueError("mismatched input")
            pool = {(i, j) for i, j, _ in row["hits"]}
            top = list(map(tuple, saved["picks"]["rerank40"]))
            if not pool.issuperset(top):
                raise ValueError("reranked position missing from engine pool")
            arms = {"baseline": top}
            for guard, name in [(False, "pair"), (True, "guarded")]:
                arms[name] = pair(q["question"], q["haystack_sessions"], pool, top, enc, guard=guard)
            print(json.dumps(dict(id=row["id"], sha256=digest, picks=arms, ms=saved["ms"])), file=out)


if __name__ == "__main__":
    path, ranks, selected, output, metrics = map(Path, sys.argv[1:])
    run(path, ranks, selected, output)
    report(path, output, metrics)
