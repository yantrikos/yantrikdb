"""Frozen synthetic project histories. No external data or model calls."""

import hashlib
import json
import random
import re

FIELDS = ("coordinator", "supplier", "venue", "auditor")
VALUES = (
    [
        "Inez",
        "Priya",
        "Joy",
        "Curtis",
        "Felix",
        "Larry",
        "Grace",
        "Fabio",
        "Morgan",
        "Clare",
    ],
    [
        "Cobalt",
        "Unity",
        "Concept",
        "Sequoia",
        "Equinox",
        "Skyline",
        "Regent",
        "Octagon",
        "Ivory",
        "Lime",
    ],
    [
        "Oslo",
        "Lima",
        "London",
        "Denver",
        "Galway",
        "Paris",
        "Brisbane",
        "Ottawa",
        "Turin",
        "Prague",
    ],
    ["Robin", "Anya", "Noor", "Ben", "Rosa", "Zara", "Min", "Carl", "June", "Ravi"],
)
STYLE = (
    "For {project}, our {field} is {value}.",
    "{project} update. {value} will serve as {field}.",
    "{value} confirmed as {field} for {project}.",
)
PARSERS = [
    re.compile(
        re.escape(t)
        .replace(r"\{project\}", r"(?P<project>\w+ \w+)")
        .replace(r"\{field\}", r"(?P<field>\w+)")
        .replace(r"\{value\}", r"(?P<value>\w+)")
    )
    for t in STYLE
]


def history(seed, held):
    rng = random.Random(seed)
    left, right = (
        ("Granite Orchid Prairie Maple", "Point House Forest Bridge")
        if held
        else ("Aurora Coral Redwood Eagle", "Ridge Harbor Hills Garden")
    )
    projects = [f"{a} {b}" for a in left.split() for b in right.split()]
    rng.shuffle(projects)
    rows = []
    facts = {}
    stable = rng.randrange(len(FIELDS))
    for p in projects:
        for f, field in enumerate(FIELDS):
            ages = (
                [rng.choice([2, 6, 22, 65, 121])]
                if f == stable
                else [
                    rng.randint(110, 180),
                    rng.randint(25, 90),
                    rng.choice([1, 4, 6, 9, 20]),
                ]
            )
            values = rng.sample(VALUES[f], len(ages))
            # A return to the initial value can give a correct answer
            # without providing the requested version's evidence.
            if len(values) == 3 and rng.random() < 0.25:
                values[-1] = values[0]
            facts[p, field] = []
            for age, value in zip(ages, values, strict=True):
                text = rng.choice(STYLE).format(project=p, field=field, value=value)
                facts[p, field].append((len(rows), value))
                rows.append((age + len(rows) / 1024, text))
            # Queries often share words with recent planning messages.
            rows.append(
                (rng.randint(1, 6), f"Discuss the {p} {field} at the next review.")
            )
    queries = []
    for i in range(2):
        p, other = projects[i], projects[i + 2]
        same, field = FIELDS[stable], FIELDS[(stable + i + 1) % len(FIELDS)]
        for group, question, projects_asked, attr, first in [
            ("state", f"Which {same} does {p} use now?", [p], same, False),
            ("change", f"What is the current {field} for {p}?", [p], field, False),
            ("history", f"What was the original {field} for {p}?", [p], field, True),
            (
                "multi",
                f"Give the latest {field} for {p} and {other}.",
                [p, other],
                field,
                False,
            ),
        ]:
            answers = [facts[name, attr][0 if first else -1] for name in projects_asked]
            queries.append(
                {
                    "group": group,
                    "question": question,
                    "projects": projects_asked,
                    "field": attr,
                    "first": first,
                    "gold": [a[0] for a in answers],
                    "values": [a[1] for a in answers],
                }
            )
    return {"seed": seed, "rows": rows, "queries": queries}


def corpus(split):
    if split not in ("dev", "held"):
        raise ValueError(split)
    return [
        history(i, split == "held")
        for i in (range(600, 606) if split == "dev" else range(900, 924))
    ]


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def answer(rows, ids, question):
    """Read only selected text and timestamps. No access to the labels or fact map."""
    found = {}
    for idx in ids:
        age, text = rows[idx]
        for pattern in PARSERS:
            match = pattern.fullmatch(text)
            if match and match["field"] == question["field"]:
                found.setdefault(match["project"], []).append((age, match["value"]))
    select = max if question["first"] else min
    return [select(found[p])[1] if p in found else None for p in question["projects"]]


if __name__ == "__main__":
    for name in ("dev", "held"):
        print(name, fingerprint(corpus(name)))
