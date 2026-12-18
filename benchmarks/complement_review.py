"""Review two-turn evidence on the previously locked partial examples."""

import argparse
import json
from collections import Counter
from pathlib import Path

import tiktoken

from answer_sufficiency import LABELS, blind, opaque, sample, serialize, verified_labels, winner
from complement import select
from confidence_policy import calibrate
from confidence_score import development, load, read_cache, vectors


def worksheet(args):
    digest, data = load(args.data)
    pos, neg, red = [read_cache(p, digest) for p in (args.intact, args.negative, args.redacted)]
    cuts = calibrate([vectors(row) for key, row in neg.items() if development(key)])
    cases = {q["question_id"]: q for q in data}
    keys = sample(neg, red, cuts)
    enc = tiktoken.get_encoding("cl100k_base")
    singles, indices = blind([(cases[k], winner(pos[k]), winner(red[k])) for k in keys], enc)
    previous = Path(__file__).with_name("sufficiency_labels.txt")
    labels = verified_labels(singles, previous.read_text(encoding="utf-8-sig"))
    items, pairs = {}, []
    for key, (n, _) in zip(keys, indices, strict=True):
        if labels[n] != "partial":
            continue
        q = cases[key]
        picks, text = select(q, pos[key], enc)
        pair = []
        for method in ("baseline", "complement"):
            first, second = picks[method]
            if text[first] != singles[n]["text"]:
                raise ValueError("first message differs from audit")
            i, j = second
            token = opaque(json.dumps(["pair-review", key, first, second]))
            items[token] = dict(
                first=singles[n],
                second=dict(text=text[second], date=q["haystack_dates"][i],
                            role=q["haystack_sessions"][i][j]["role"]),
            )
            pair.append(token)
        pairs.append(pair)
    numbers = {token: n for n, token in enumerate(sorted(items), 1)}
    return ({numbers[k]: items[k] for k in numbers},
            [(numbers[a], numbers[b]) for a, b in pairs])


def score(sheet, pairs, annotations):
    header, _, body = annotations.partition("\n")
    if header != "worksheet-sha256 " + opaque(serialize(sheet)):
        raise ValueError("review items changed")
    rows = body.splitlines()
    if len(sheet) != len(rows):
        raise ValueError("expected one judgment per pair")
    labels = {}
    for n, line in enumerate(rows, 1):
        value, detail = line.split()
        if value not in LABELS or detail not in ("useful", "repeat", "conflict", "unrelated"):
            raise ValueError("unknown review judgment")
        labels[n] = (value, detail)
    for side, method in enumerate(("baseline", "complement")):
        outcomes = [labels[p[side]] for p in pairs]
        print(method, dict(Counter(v for v, d in outcomes)), dict(Counter(d for v, d in outcomes)))
    delta = [(labels[b][0] == "full") - (labels[a][0] == "full") for a, b in pairs]
    print("gained", delta.count(1), "lost", delta.count(-1), "identical", sum(a == b for a, b in pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "intact", "negative", "redacted"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worksheet", type=Path)
    mode.add_argument("--labels", type=Path)
    args = parser.parse_args()
    sheet, pairs = worksheet(args)
    if args.worksheet:
        with args.worksheet.open("x", encoding="utf8") as out:
            out.write(serialize(sheet))
        print(len(sheet), "items", opaque(serialize(sheet)))
    else:
        score(sheet, pairs, args.labels.read_text(encoding="utf-8-sig"))
