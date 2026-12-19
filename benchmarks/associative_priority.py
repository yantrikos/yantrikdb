"""Exploratory reordering within an identical pool, with and without a misleading link."""

from collections import Counter

from associative_recall import CUES, YantrikDB, fixture, measure


def neighbors(db, seed, namespace):
    """One explicit support hop and at most two selected replacements."""
    result = set()
    for link in db.linked_records(seed, direction="outbound", link_type="supports"):
        rid = link["rid"]
        for _ in range(3):
            record = db.get(rid)
            if not record or record["namespace"] != namespace:
                break
            successors = db.linked_records(rid, direction="inbound", link_type="supersedes")
            if not successors:
                result.add(rid)
                break
            if len(successors) != 1:
                break
            rid = successors[0]["rid"]
    return result


def compare(db, query):
    # Both arms see the same engine hits. No record can enter through the graph alone.
    hits = db.recall_with_links(query=query, top_k=54, expand_links=3,
                                namespace="team", skip_reinforce=True)
    if not hits:
        return {"score": [], "priority": [], "guarded": [], "history": []}
    chosen = neighbors(db, hits[0]["rid"], "team")
    ranked = hits[:1] + sorted(hits[1:], key=lambda row: row["rid"] not in chosen)
    guarded = hits[:4] if len(chosen) > 3 else ranked[:4]

    # Exploratory only. Losing a replacement does not prove the old plan
    # is true. Fall back to the unboosted order without those predecessors.
    broken = {rid for rid in chosen if any(
        link["status"] == "broken_source_forgotten" and link["link_type"] == "supersedes"
        for link in db.broken_links(rid, direction="inbound")
    )}
    missing = any(link["link_type"] == "supports" and link["status"] == "broken_target_forgotten"
                  for link in db.broken_links(hits[0]["rid"], direction="outbound"))
    history = [r for r in hits if r["rid"] not in broken][:4] if broken or missing else guarded
    return {"score": hits[:4], "priority": ranked[:4], "guarded": guarded, "history": history}


def main():
    totals = {}
    for i, cue in enumerate(CUES):
        for updates in range(3):
            db = YantrikDB.with_default(":memory:")
            try:
                targets = fixture(db, i, updates)
                noise = db.record_batch([
                    dict(text=f"Inventory log {n}: shelving count checked for warehouse zone {n}.",
                         namespace="team", domain="inventory", importance=0.4)
                    for n in range(80)
                ])
                for mode in ("clean", "misleading", "missing"):
                    if mode == "misleading":
                        seed = next(rid for rid in targets[0] if db.get(rid)["domain"] == "clues")
                        db.link(seed, noise[i], "supports")
                    if mode == "missing":
                        db.forget(targets[-1])
                    for name, rows in compare(db, cue).items():
                        if mode == "missing" and any(r["rid"] == targets[-1] for r in rows):
                            raise ValueError("forgotten record appeared")
                        stats = measure(rows, *targets)
                        stats["noise_link"] = any(r["rid"] == noise[i] for r in rows)
                        totals.setdefault((mode, name), Counter()).update(stats)
            finally:
                db.close()
    for key, stats in totals.items():
        print(*key, dict(stats))


if __name__ == "__main__":
    main()
