"""Generate fixed, independent synthetic conversations for the retrieval controls."""

import datetime as dt
import json
import sys
from pathlib import Path

TOPICS = [
    "book club meetup",
    "hiking group briefing",
    "coffee tasting",
    "chess tournament",
    "neighborhood fundraiser",
    "choir rehearsal",
    "photography workshop",
    "robotics demonstration",
    "school reunion",
    "volunteer orientation",
    "team retrospective",
    "film screening",
]

PLACES = [
    "The library upstairs",
    "The east courtyard",
    "Room 204",
    "The glass atrium",
    "The lakeside cabin",
    "The red barn",
    "The community hall",
    "The old mill",
    "The west garden",
    "The museum cafe",
    "The back patio",
    "The station lobby",
]


def probe(i, kind):
    topic = TOPICS[i]
    sessions, dates, ids = [], [], []

    def add(day, *turns):
        ids.append(f"session-{len(ids)}")
        dates.append(dt.date(2026, 6, day).strftime("%Y/%m/%d (%a) 10:00"))
        sessions.append(
            [
                {"role": "assistant" if j % 2 == 0 else "user", "content": text}
                for j, text in enumerate(turns)
            ]
        )
        return len(sessions) - 1

    for j, detail in enumerate(
        [
            "check the seating plan",
            "review the invitation",
            "confirm the date",
            "update the venue shortlist",
            "ask about parking",
            "check the room capacity",
            "confirm the head count",
            "ask about the venue price",
            "request the floor plan",
            "finish the location survey",
        ]
    ):
        add(j + 1, f"Did we {detail} for the {topic}?", "Yes, that part is done.")
    old = add(
        12,
        f"Where did we decide to hold the {topic} in May?",
        f"{PLACES[i]}. Please book it.",
    )
    dates[old] = "2026/05/12 (Tue) 10:00"
    missing = kind == "missing"
    decision = add(
        16,
        f"Where did we decide to hold the {topic} in June?",
        "We have not chosen yet." if missing else f"{PLACES[(i + 3) % 12]}. Book it.",
    )
    for day in (17, 18, 19):
        add(day, f"Any changes to the {topic} venue requirements?", "No changes.")
    target, lure = decision, old
    question = f"Where did we decide to hold the {topic} in June?"
    if kind in ("revision", "history"):
        revised = add(
            20,
            f"The June {topic} venue fell through. Where should we move it?",
            f"{PLACES[(i + 7) % 12]} instead. I just confirmed the booking.",
        )
        if kind == "revision":
            question = f"Where is the June {topic} being held after the change?"
            target, lure = revised, decision
        else:
            question = f"Where was the June {topic} going to be before we moved it?"
            lure = revised
    if not missing:
        sessions[target][1]["has_answer"] = True
    return dict(
        question_id=f"probe-{i}-{kind}",
        question_type=kind,
        question=question,
        question_date="2026/06/21 (Sun) 11:00",
        haystack_sessions=sessions,
        haystack_session_ids=ids,
        haystack_dates=dates,
        answer_session_ids=[] if missing else [ids[target]],
        lure=[lure, 1],
    )


if __name__ == "__main__":
    rows = [
        probe(i, kind)
        for i in range(len(TOPICS))
        for kind in ("adjacent", "revision", "history", "missing")
    ]
    Path(sys.argv[1]).write_text(json.dumps(rows), encoding="utf8")
