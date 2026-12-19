"""Equal-budget, synthetic record-link replay. Run each binding in its own process."""

import json
import sys
from collections import Counter
from pathlib import Path

from yantrikdb import YantrikDB

CUES = (
    "blue badge", "copper kettle", "orchid ribbon", "glass fox", "mosaic ticket",
    "rainbow pin", "willow basket", "silver acorn", "coral bookmark", "velvet bell",
    "yellow suitcase", "painted lantern",
)


def fixture(db, index, updates):
    def note(text, session, domain="plans", namespace="team"):
        return db.record(text, domain=domain, namespace=namespace, importance=0.4,
                         metadata={"session_id": f"chat-{session}"})

    seed = note(f"Look for the {CUES[index]} at registration.", 1, "clues")
    event = note("The occasion is the spring fundraiser.", 2)
    person = note("Mira will be coordinating the volunteers.", 3)
    plans = [note(f"The venue is now room {i + 1}.", 4 + i) for i in range(updates + 1)]
    other = note("The venue is the rooftop.", 9, namespace="other")
    for target in (event, person, plans[0], other):
        db.link(seed, target, "supports")
    for current, previous in zip(plans[1:], plans):
        db.link(current, previous, "supersedes")
    return {seed, event, person, plans[-1]}, set(plans[:-1]), other, plans[-1]


def measure(rows, needed, obsolete, other, current):
    found = {r["rid"] for r in rows}
    if len(found) != len(rows) or len(rows) > 4:
        raise ValueError("invalid result count")
    return dict(
        complete=found == needed, current=current in found, stale=bool(found & obsolete),
        stale_active=any(r["rid"] in obsolete and r["current_status"] == "active" for r in rows),
        unrelated=bool(found - needed - obsolete - {other}), foreign=other in found,
    )


def run_case(index, updates):
    db = YantrikDB.with_default(":memory:")
    try:
        targets = fixture(db, index, updates)
        cue = CUES[index]
        query_vector = db.embed(cue)
        for mode in ("isolated", "scoped", "busy"):
            if mode == "busy":
                db.record_batch([
                    dict(text=f"Inventory log {n}: shelving count checked for warehouse zone {n}.",
                         namespace="team", domain="inventory", importance=0.4)
                    for n in range(80)
                ])
            kwargs = dict(query=cue, query_embedding=query_vector, namespace="team",
                          top_k=4, skip_reinforce=True,
                          domain="clues" if mode == "scoped" else None)
            for hops in (0, 1, 3):
                hits = (db.recall(**kwargs) if not hops
                        else db.recall_with_links(expand_links=hops, **kwargs))
                yield dict(cue=index, updates=updates, mode=mode, hops=hops,
                           metrics=measure(hits, *targets))
    finally:
        db.close()


if __name__ == "__main__":
    totals = {}
    with Path(sys.argv[1]).open("x", encoding="utf8") as out:
        for i in range(len(CUES)):
            for changes in range(3):
                for sample in run_case(i, changes):
                    key = sample["mode"], sample["hops"]
                    totals.setdefault(key, Counter()).update(sample["metrics"])
                    print(json.dumps(sample), file=out)
    for key, counts in totals.items():
        print(*key, dict(counts))
