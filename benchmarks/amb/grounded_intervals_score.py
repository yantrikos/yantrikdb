"""Local read-only replay. Never send prompt text or reader outputs to a service."""

import argparse
import gzip
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path

from grounded_intervals import Memory, quantity, resolve, split_question, user_memories
from interval_review import (
    AUDIT_SHA, READER_SHA, check_reader, cross_check, delivered_dates, mentions, parse, pinned,
)

GOLD_SHA = "f58e001b3aeb0f13c894aa0ca6896a8181addbec4c140cc982cd0de9c0f0c465"


def request(directory, digest):
    body = json.loads((directory / (digest + ".json")).read_bytes())
    delivered_dates(body, digest)
    prompt = body["messages"][0]["content"]
    prefix, section = prompt.split("\nRETRIEVED MEMORIES:\n")
    if prefix.count("\nQUESTION: ") != 1:
        raise ValueError("ambiguous question")
    query = prefix.split("\nQUESTION: ")[1].strip()
    return query, user_memories(section.split("\nANSWER:\n")[0])


def reference(text):
    key = parse(text)
    if not key.pair:
        return "no_clear_pair", None
    if key.compare(key.pair) != "elapsed":
        return "no_exact_duration", None
    return "eligible", key.pair


def check_sources(interval, memories):
    for c in (interval.left, interval.right):
        matches = [m for m in memories if m.number == c.memory and m.turn == c.turn
                   and m.offset <= c.start < c.end <= m.offset + len(m.text)]
        if len(matches) != 1:
            raise ValueError("citation outside its source turn")
        m = matches[0]
        if list(mentions(m.text[c.start - m.offset:c.end - m.offset])) != [c.day]:
            raise ValueError("citation does not match its memory")


def remove_endpoint(query, memories, day):
    blocked = {m.number for m in memories if day in set(mentions(m.text))}
    stripped = [m for m in memories if m.number not in blocked]
    return resolve(query, stripped, default_year=2024)


def conflicting_copy(memories, citation):
    """Post-hoc stress test. Repeat a source turn with the cited date one day later."""
    source = next(m for m in memories if m.number == citation.memory and m.turn == citation.turn
                  and m.offset <= citation.start < citation.end <= m.offset + len(m.text))
    start = citation.start - source.offset
    end = citation.end - source.offset
    number = max(m.number for m in memories) + 1
    turn = max(m.turn for m in memories) + 1
    changed = (citation.day + timedelta(days=1)).isoformat()
    text = source.text[:start] + changed + source.text[end:]
    text = text.replace(f"[Turn {source.turn}]", f"[Turn {turn}]", 1)
    return memories + [Memory(number, turn, text)]


def measure(before, after, selected, pair):
    full = lambda a: a.pair == pair and a.compare(pair) == "elapsed"
    old, new = parse(before), parse(after)
    gain = full(new) and not full(old)
    loss = full(old) and not full(new)
    bare = quantity(before) is not None
    return dict(
        before=full(old), after=full(new), gained=gain, lost=loss,
        before_duration=old.compare(pair) == "elapsed", after_duration=new.compare(pair) == "elapsed",
        wrong_added=after != before and new.pair != pair,
        unguarded_right=bare and selected == pair,
        unguarded_wrong=bare and selected is not None and selected != pair,
    )


def replay(records, directory, answers, gold, reviewed):
    rows = []
    for r in records:
        qid, arm, draw = r["query_id"], r["arm"], int(r["draw"])
        if arm != "B" or (qid, arm, draw) not in answers:
            continue
        query, memories = request(directory, r["body_sha256"])
        selected = resolve(query, memories, default_year=2024)
        if selected:
            check_sources(selected, memories)
        before = answers[qid, arm, draw]
        after = selected.complete(before) if selected else before
        row = dict(qid=qid, draw=draw, reviewed=qid in reviewed,
                   split=bool(split_question(query)), selected=bool(selected),
                   bare=quantity(before) is not None, added=after != before)
        explicit = resolve(query, memories)
        row["explicit_added"] = explicit is not None and explicit.complete(before) != before
        row["explicit_changed"] = row["explicit_added"] and explicit.complete(before) != after
        if row["added"]:
            row["assumed_year"] = selected.left.assumed_year or selected.right.assumed_year
            controls = [remove_endpoint(query, memories, d) for d in selected.dates]
            row["alternative"] = sum(bool(hit) for hit in controls)
            row["replacement"] = sum(bool(hit) and hit.complete(before) != before for hit in controls)
            conflicts = [resolve(query, conflicting_copy(memories, c), default_year=2024)
                         for c in (selected.left, selected.right)]
            row["conflict_added"] = sum(bool(hit) and hit.complete(before) != before
                                        for hit in conflicts)
            both = conflicting_copy(conflicting_copy(memories, selected.left), selected.right)
            tied = resolve(query, both, default_year=2024)
            row["same_gap_added"] = bool(tied) and tied.complete(before) != before
            isolated = resolve(query, both[-2:], default_year=2024)
            row["shifted_only_added"] = bool(isolated) and isolated.complete(before) != before
        if query.strip() != gold[qid]["query"].strip():
            raise ValueError("saved prompt and reference questions differ")
        row["group"], target = reference(" ".join(gold[qid]["gold_answers"]))
        for name, pair in (("key", target), ("manual", reviewed.get(qid))):
            if pair:
                row[name] = measure(before, after, selected.dates if selected else None, pair)
        rows.append(row)
    return rows


def summary(rows):
    def stats(group, key=None):
        subset = [r for r in group if key is None or key in r]
        fields = ("split", "selected", "bare", "added", "assumed_year", "alternative", "replacement",
                  "explicit_added", "explicit_changed", "conflict_added", "same_gap_added",
                  "shifted_only_added")
        values = [r[key] if key else {f: r.get(f, 0) for f in fields} for r in subset]
        counts = Counter()
        for v in values:
            counts.update(v)
        event = "gained" if key else "added"
        counts["questions"] = len({r["qid"] for r in subset})
        counts["draws"] = len(subset)
        counts["questions_" + event] = len({r["qid"] for r, v in zip(subset, values) if v[event]})
        return dict(counts)

    return {
        "reference_questions": Counter(r["group"] for r in rows if r["draw"] == 0),
        "all": stats(rows),
        "key": stats(rows, "key"),
        "reviewed_key": stats([r for r in rows if r["reviewed"]], "key"),
        "remaining_key": stats([r for r in rows if not r["reviewed"]], "key"),
        "manual": stats(rows, "manual"),
        "outside_key": stats([r for r in rows if "key" not in r]),
        "neither_reference": stats([r for r in rows if "manual" not in r and "key" not in r]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reader", "audit", "queries", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in pinned(args.reader, READER_SHA).splitlines()]
    answers = check_reader(records)
    cases = json.loads(pinned(args.audit, AUDIT_SHA))["cases"]
    pairs = cross_check(cases, answers)
    gold = {q["id"]: q for q in json.loads(gzip.decompress(pinned(args.queries, GOLD_SHA)))}
    rows = replay(records, args.reader.parent / "bodies", answers, gold, pairs)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(rows, out, indent=2)
    print(json.dumps(summary(rows), indent=2))
