"""Experimental interval evidence from labelled messages in a saved BEAM prompt."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from interval_review import DATE, mentions

SKIP = frozenset("""
a an the my our me i this that their his her in on over after before for from to of at by
when was had been have has it is are were am and or with do did does until between through
how many much long ago there then time date day week year month project task about will would
would could should what during get go into as up can you your please we they if so also
""".split())
TOKEN = re.compile(r"[a-z]+|\d+(?:,\d{3})*", re.I)
BARE = re.compile(r"\s*(\d+(?:\.\d+)?)\s+(days?|weeks?)\.?\s*", re.I)
TURN = re.compile(r"(?m)^\[Turn \d+\]")
USER = re.compile(r"^\[Turn (\d+)\] User:\s*")
UNSURE = re.compile(
    r"\b(?:maybe|possibly|tentative(?:ly)?|instead|either|cancelled|canceled|"
    r"postponed|rescheduled|no longer|not sure|might|if)\b", re.I,
)


@dataclass(frozen=True)
class Memory:
    number: int
    turn: int
    text: str
    offset: int = 0


@dataclass(frozen=True)
class Citation:
    day: date
    memory: int
    turn: int
    start: int
    end: int
    assumed_year: bool


@dataclass(frozen=True)
class Interval:
    left: Citation
    right: Citation

    @property
    def days(self):
        return abs((self.right.day - self.left.day).days)

    @property
    def dates(self):
        return tuple(sorted((self.left.day, self.right.day)))

    def complete(self, answer):
        if quantity(answer) != self.days:
            return answer
        first, last = self.dates
        return f"{answer} ({first.isoformat()} to {last.isoformat()})"


def quantity(answer):
    match = BARE.fullmatch(answer)
    if not match:
        return None
    return Decimal(match[1]) * (7 if match[2].lower().startswith("week") else 1)


def user_memories(section):
    """A continuation without a speaker label cannot establish user provenance."""
    chunks = re.split(r"(?m)^## Memory (\d+)\n", section)
    seen = set()
    memories = []
    for number, text in zip(chunks[1::2], chunks[2::2], strict=True):
        if int(number) in seen:
            raise ValueError("duplicate memory number")
        seen.add(int(number))
        # A single retrieved block may contain several speakers. Terminate
        # attribution at each marker, including unknown continuations.
        starts = [m.start() for m in TURN.finditer(text)] + [len(text)]
        for start, end in zip(starts, starts[1:]):
            part = text[start:end]
            match = USER.match(part)
            if match:
                memories.append(Memory(int(number), int(match[1]), part, start))
    return memories


def split_question(question):
    q = question.strip().rstrip("?")
    if re.search(r"\b(?:inclusive\w*|business days?|weekdays?|working days?)\b", q, re.I):
        return None
    if not re.search(r"\b(?:days?|weeks?)\b", q, re.I):
        return None
    between = re.search(r"\bbetween\s+(.+)$", q, re.I)
    if between:
        body = between[1]
        parts = re.split(r"\s+and\s+when\s+", body, flags=re.I)
        if len(parts) == 1:
            parts = re.split(r"\s+and\s+", body, flags=re.I)
        if len(parts) == 2:
            return parts[0], parts[1], False
    after = re.search(r"\bafter\s+(.+?)\s+did\s+(?:I\s+)?(.+)$", q, re.I)
    if after:
        return after[1], after[2], True
    return None


def stem(word):
    word = word.lower().replace(",", "")
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
        if word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def words(text):
    return {stem(m[0]) for m in TOKEN.finditer(DATE.sub(" ", text))
            if m[0].lower() not in SKIP and stem(m[0]) not in SKIP}


def candidates(memory, default_year):
    text = memory.text
    # A message with conflicting alternatives must not supply a lone
    # plausible date simply because the other date was hard to parse.
    for sentence in re.finditer(r"[^!?\n]+(?:[!?]|$)", text, re.M):
        for clause in re.finditer(r"[^.;]+", sentence[0]):
            fragment = clause[0]
            dates = list(DATE.finditer(fragment))
            if len(dates) != 1 or UNSURE.search(fragment):
                continue
            m = dates[0]
            implied = not (m["iso"] or m["year"])
            if implied and default_year is None:
                continue
            literal = m[0] + (f", {default_year}" if implied else "")
            day = next(mentions(literal), None)
            if not day:
                continue
            offset = memory.offset + sentence.start() + clause.start()
            source = Citation(day, memory.number, memory.turn, offset + m.start(),
                              offset + m.end(), implied)
            before = fragment[:m.start()].split()[-16:]
            after = fragment[m.end():].split()[:16]
            near = words(" ".join(before + after))
            yield source, near, words(" ".join(before[-6:] + after[:6]))


def choose_event(description, options, weights):
    query = words(description)
    if not query:
        return None
    total = sum(weights.get(t, 1.0) for t in sorted(query))
    by_day = {}
    for cite, near, close in options:
        overlap = query & near
        if len(overlap) < 2:
            continue
        score = sum(weights[t] * (1 if t in close else 0.8) for t in sorted(overlap)) / total
        if score > by_day.get(cite.day, (0, None))[0]:
            by_day[cite.day] = score, cite
    ranked = sorted(by_day.values(), key=lambda x: -x[0])
    if not ranked or ranked[0][0] < 0.5:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.12:
        return None
    return ranked[0][1]


def resolve(question, memories, *, default_year=None):
    """Select both dates before reading an answer, reference pair or rubric."""
    parts = split_question(question)
    if not parts:
        return None
    left, right, directional = parts
    options = [option for m in memories for option in candidates(m, default_year)]
    counts = Counter(t for _, near, _ in options for t in near)
    weights = {t: 1 + math.log((1 + len(options)) / (1 + n)) for t, n in counts.items()}
    a = choose_event(left, options, weights)
    b = choose_event(right, options, weights)
    if not a or not b or a.day == b.day or (directional and a.day > b.day):
        return None
    return Interval(a, b)
