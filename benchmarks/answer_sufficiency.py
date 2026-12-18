"""Build a condition-blind local worksheet or score locked annotations."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import tiktoken

from confidence_policy import calibrate
from confidence_score import bootstrap, development, load, positions, read_cache, vectors
from confidence_stress import actions, validate_redaction

LABELS = ("full", "partial", "conflict", "absent", "unclear")


def opaque(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def sample(negative, redacted, cuts):
    if set(redacted) != {key for key in negative if not development(key)}:
        raise ValueError("unpaired confirmation histories")
    changed = [
        key for key, row in redacted.items()
        if actions(row, cuts)["model"] and not actions(negative[key], cuts)["model"]
    ]
    if len(changed) != 106:
        raise ValueError("stress cohort changed")
    return sorted(changed, key=lambda key: opaque("sufficiency-v1/" + key))[:32]


def winner(row):
    index = max(range(len(row["scores"])), key=row["scores"].__getitem__)
    return tuple(row["hits"][index][:2])


def blind(cases, enc):
    items = {}
    pairs = []
    for q, intact, redacted in cases:
        keys = []
        for i, j in (intact, redacted):
            key = opaque(json.dumps([q["question_id"], i, j]))
            keys.append(key)
            t = q["haystack_sessions"][i][j]
            tokens = enc.encode_ordinary(t["content"])
            items[key] = dict(
                question=q["question"], asked=q["question_date"], reference=q["answer"],
                date=q["haystack_dates"][i], role=t["role"], clipped=len(tokens) > 256,
                text=enc.decode(tokens[:256]),
            )
        pairs.append(keys)
    numbers = {key: n for n, key in enumerate(sorted(items), 1)}
    sheet = {numbers[k]: items[k] for k in numbers}
    return sheet, [(numbers[a], numbers[b]) for a, b in pairs]


def prepare(args):
    digest, data = load(args.data)
    qs = {q["question_id"]: q for q in data}
    pos, neg, red = [read_cache(path, digest) for path in (args.intact, args.negative, args.redacted)]
    cuts = calibrate([vectors(row) for key, row in neg.items() if development(key)])
    cases = []
    for key in sample(neg, red, cuts):
        q = qs[key]
        positions(q, pos[key])
        positions(q, neg[key], negative=True)
        validate_redaction(q, red[key])
        cases.append((q, winner(pos[key]), winner(red[key])))
    return blind(cases, tiktoken.get_encoding("cl100k_base"))


def serialize(sheet):
    return "".join(json.dumps(dict(n=n, **item)) + "\n" for n, item in sheet.items())


def verified_labels(sheet, text):
    header, _, body = text.partition("\n")
    if header != "worksheet-sha256 " + opaque(serialize(sheet)):
        raise ValueError("review items changed, collect fresh labels")
    labels = dict(enumerate(body.split(), 1))
    if set(labels) != set(sheet) or not set(labels.values()) <= set(LABELS):
        raise ValueError("expected one valid label per unique review item")
    return labels


def literal(item):
    def normalize(s):
        return " ".join(str(s).casefold().split())
    ref = normalize(item["reference"])
    return bool(ref) and ref in normalize(item["text"])


def report(sheet, pairs, labels):
    for side, name in enumerate(("intact", "marked removed")):
        ids = [p[side] for p in pairs]
        matches = [n for n in ids if literal(sheet[n])]
        print(name, dict(Counter(labels[n] for n in ids)))
        print("literal", len(matches), dict(Counter(labels[n] for n in matches)))
        print("clipped", sum(sheet[n]["clipped"] for n in ids))
    changes = [(labels[b] == "full") - (labels[a] == "full") for a, b in pairs]
    print("same position", sum(a == b for a, b in pairs))
    print("removed vs intact gains", changes.count(1), "losses", changes.count(-1),
          "95% bootstrap difference pp", bootstrap(changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "intact", "negative", "redacted"):
        parser.add_argument(arg, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worksheet", type=Path)
    mode.add_argument("--labels", type=Path)
    args = parser.parse_args()
    sheet, pairs = prepare(args)
    if args.worksheet:
        with args.worksheet.open("x", encoding="utf8") as out:
            out.write(serialize(sheet))
        print(len(sheet), "unique items")
    else:
        labels = verified_labels(sheet, args.labels.read_text(encoding="utf-8-sig"))
        report(sheet, pairs, labels)
