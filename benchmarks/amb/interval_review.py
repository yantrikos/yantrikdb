"""Offline calendar diagnostic for the pinned BEAM confirmation. Never changes scores."""

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

READER_SHA = "bff239357e4191c6f625a3ca66554c28531916d0cc4303ff14e806d73f5473c2"
AUDIT_SHA = "b1823bd8c547cf70c1671883bd922d134614f26338923270d780a9673460cf3f"
MONTHS = "January February March April May June July August September October November December".split()
MONTH_ID = {m[:3].lower(): i for i, m in enumerate(MONTHS, 1)}
MONTH_PATTERN = "|".join(m[:3] + "(?:" + m[3:] + ")?" if len(m) > 3 else m for m in MONTHS)
DATE = re.compile(
    rf"\b(?:(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})|"
    rf"(?P<month>{MONTH_PATTERN})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
    r"(?P<range>\s*[-–]\s*\d{1,2})?(?:,?\s+(?P<year>\d{4}))?)\b", re.I,
)
DURATION = re.compile(r"(?<![\w.+/-])(\d+(?:\.\d+)?)\s+(days?|weeks?)\b", re.I)
CALENDAR_UNITS = re.compile(r"\b\d+(?:\.\d+)?\s+(?:months?|years?)\b", re.I)
RANGE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:[-–]|to|or)\s*\d+(?:\.\d+)?\s+(?:days?|weeks?)\b", re.I)


def mentions(text):
    """Yield recognized dates, reserving None for invalid or ambiguous mentions."""
    for match in DATE.finditer(text):
        try:
            if match["iso"]:
                yield date.fromisoformat(match["iso"])
            elif match["range"]:
                yield None
            else:
                month = MONTH_ID[match["month"][:3].lower()]
                yield date(int(match["year"] or 2024), month, int(match["day"]))
        except ValueError:
            yield None


@dataclass(frozen=True)
class Answer:
    dates: frozenset
    quantities: frozenset
    weeks_only: bool
    inclusive: bool
    ambiguous: bool

    @property
    def pair(self):
        if len(self.dates) == 2 and None not in self.dates:
            return tuple(sorted(self.dates))
        return None

    def compare(self, pair):
        if self.ambiguous or len(self.quantities) > 1:
            return "ambiguous_quantity"
        if not self.quantities:
            return "no_quantity"
        if not pair:
            return "no_pair"
        elapsed = (pair[1] - pair[0]).days
        days = next(iter(self.quantities))
        if days == elapsed:
            return "elapsed"
        if days == elapsed + 1:
            return "inclusive" if self.inclusive else "one_more"
        if self.weeks_only and days == (elapsed // 7) * 7:
            return "whole_weeks"
        return "different"


def parse(text):
    units = DURATION.findall(text)
    quantities = frozenset(Decimal(n) * (7 if u.lower().startswith("week") else 1)
                           for n, u in units)
    return Answer(frozenset(mentions(text)), quantities,
                  bool(units) and all(u.lower().startswith("week") for _, u in units),
                  bool(re.search(r"\binclusive(?:ly)?\b", text, re.I)),
                  bool(RANGE.search(text) or (units and CALENDAR_UNITS.search(text))))


def named_dates(case):
    return {d for doc in case["named_evidence_documents"] for d in mentions(doc["text"]) if d}


def reviewed_pair(case):
    """Dates are supplied by a prior reviewer. Never infer them from answer text."""
    review = case["manual_operand_review"]
    if review["availability"] != "both_explicit_in_body":
        return None
    pair = tuple(sorted(date.fromisoformat(review[k]) for k in ("start_date", "end_date")))
    if (pair[1] - pair[0]).days != review["elapsed_days"]:
        raise ValueError("reviewed elapsed days disagree with the dates")
    found = named_dates(case)
    if not set(pair) <= found:
        raise ValueError("reviewed dates not located in evidence text")
    return pair


def endpoints(answer, pair):
    if not pair:
        return "unavailable"
    if not answer.dates:
        return "absent"
    if None in answer.dates or len(answer.dates) > 2:
        return "ambiguous"
    if len(answer.dates) == 1:
        return "one"
    return "same" if answer.pair == pair else "different"


def check_reader(rows):
    answers = {}
    for row in rows:
        qid = row["query_id"]
        if "_temporal_reasoning_" not in qid:
            continue
        key = qid, row["arm"], int(row["draw"])
        if key in answers or row["status"] != "ok" or not (row["answer"] or "").strip():
            raise ValueError("duplicate or missing temporal answer")
        answers[key] = row["answer"]
    expected = {(f"{n}_temporal_reasoning_{q}", arm, draw)
                for n in range(1, 21) for q in (0, 1) for arm in "AB" for draw in range(3)}
    if set(answers) != expected:
        raise ValueError("incomplete temporal cohort")
    return answers


def cross_check(cases, answers):
    if len(cases) != 14 or len({c["query_id"] for c in cases}) != 14:
        raise ValueError("expected 14 distinct reviewed questions")
    pairs = {}
    for case in cases:
        qid = case["query_id"]
        saved = case["answers_B"]
        if sorted(int(r["draw"]) for r in saved) != [0, 1, 2]:
            raise ValueError("reviewed draws incomplete")
        for row in saved:
            if row["answer"] != answers[qid, "B", int(row["draw"])]:
                raise ValueError("audit and reader answer differ")
        pairs[qid] = reviewed_pair(case)
    return pairs


def summarize(answers, pairs):
    result = {}
    for arm in "AB":
        internal, source, joint = Counter(), Counter(), Counter()
        by_query = {}
        for (qid, policy, _), text in answers.items():
            if policy != arm:
                continue
            answer = parse(text)
            own = answer.compare(answer.pair)
            internal[own] += 1
            if qid not in pairs:
                continue
            pair = pairs[qid]
            relation = endpoints(answer, pair)
            duration = answer.compare(pair) if pair else "unavailable"
            source[f"{relation}/{duration}"] += 1
            joint[f"{relation}/{own}"] += 1
            by_query.setdefault(qid, []).append((relation, duration))
        result[arm] = {
            "all_draws_vs_own_dates": internal,
            "reviewed_dates_vs_source_duration": source,
            "reviewed_dates_vs_own_duration": joint,
            "all_three_elapsed_without_dates": sum(
                rows == [("absent", "elapsed")] * 3 for rows in by_query.values()),
        }
    return result


def delivered_dates(body, digest):
    # This ledger keys bodies by the digest of sorted UTF-8 JSON.
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(canonical).hexdigest() != digest:
        raise ValueError("request body digest mismatch")
    messages = body["messages"]
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError("unexpected request structure")
    prompt = messages[0]["content"]
    start = "\nRETRIEVED MEMORIES:\n"
    end = "\nANSWER:\n"
    if prompt.count(start) != 1 or prompt.count(end) != 1:
        raise ValueError("missing or ambiguous memory delimiters")
    section = prompt.split(start)[1].partition(end)
    if not section[1] or not section[0].startswith("## Memory 1\n"):
        raise ValueError("malformed memory section")
    return frozenset(mentions(section[0])) - {None}


def check_delivery(records, directory, answers, pairs, cases):
    """Post-hoc check of dates anywhere in the delivered text, independent of named evidence."""
    counts = {arm: Counter() for arm in "AB"}
    named = {case["query_id"]: named_dates(case) for case in cases}
    affected = {arm: set() for arm in counts}
    for record in records:
        qid, arm = record["query_id"], record["arm"]
        key = qid, arm, int(record["draw"])
        if key not in answers:
            continue
        digest = record["body_sha256"]
        body = json.loads((directory / (digest + ".json")).read_bytes())
        seen = delivered_dates(body, digest)
        answer = parse(answers[key])
        if answer.pair:
            match = "both_present" if answer.dates <= seen else "at_least_one_absent"
            counts[arm][match] += 1
            if pairs.get(qid) and answer.pair != pairs[qid]:
                counts[arm]["different_pair_" + match] += 1
                if not answer.dates <= named[qid]:
                    counts[arm]["different_pair_outside_named"] += 1
                    affected[arm].add(qid)
    for arm in counts:
        counts[arm]["questions_with_alternate_date_outside_named"] = len(affected[arm])
    return counts


def pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("wrong snapshot")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--bodies", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in pinned(args.reader, READER_SHA).splitlines()]
    saved_answers = check_reader(records)
    reviewed = json.loads(pinned(args.audit, AUDIT_SHA))["cases"]
    pairs = cross_check(reviewed, saved_answers)
    report = summarize(saved_answers, pairs)
    if args.bodies:
        report["delivered"] = check_delivery(records, args.bodies, saved_answers, pairs, reviewed)
    print(json.dumps(report, sort_keys=True, indent=2))
