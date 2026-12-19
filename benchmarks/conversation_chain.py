"""Compare one associative follow-up with topic-only and no-read controls."""

import argparse
import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from yantrikdb.episode import _neighbors, _select, _stemmer

from coverage_replay import calendar_window, dated_histories
from inferred_day import candidates
from model_episode import factory
from temporal_expansion import dataset, eligibility, populate
from topic_probe import cue
from turn_pairs import eligible, score_turns
from turn_transfer import read

METHODS = ("existing", "topic", "expand", "remaining")


def prompts(question, rows, anchor):
    """Extract repeated anchor details or the portion of the topic still unmatched."""
    speakers = {r["metadata"]["speaker"] for r in rows}
    topic = cue(question, speakers)
    if not topic:
        return {}
    stem = lru_cache(maxsize=2048)(_stemmer().stem)

    def words(row):
        body = row["text"].removeprefix(row["metadata"]["speaker"] + ": ")
        result = {}
        for word in cue(body, speakers).split():
            result.setdefault(stem(word.casefold()), word)
        return result

    terms = [(stem(w.casefold()), w) for w in topic.split()]
    asked = {key for key, _ in terms}
    detail = words(rows[anchor])
    freq = Counter(key for row in rows[:40] for key in words(row))
    extra = [key for key in detail if key not in asked and freq[key] >= 2]
    extra.sort(key=freq.get)
    expanded = " ".join([topic] + [detail[k] for k in extra[:3]])
    remaining = " ".join(word for key, word in terms if key not in detail)
    return dict(topic=topic, expand=expanded, remaining=remaining or topic)


def fill(prefix, ordered, lengths, slots, limit):
    """Append whole messages in priority order, without changing earlier choices."""
    result = list(prefix)
    space = limit - sum(lengths[i] for i in prefix)
    for i in ordered:
        if len(result) >= slots:
            break
        if i not in result and 0 < lengths[i] <= space:
            result.append(i)
            space -= lengths[i]
    return result


def follow_up(q, rows, chosen, anchor, hits, scores, allowed, lengths):
    session = rows[anchor]["metadata"]["session_id"]
    seen = {r["rid"] for r in rows}
    extra, bonus = [], []
    for rank, hit in enumerate(hits):
        if hit["rid"] in seen or hit["metadata"]["session_id"] == session:
            continue
        seen.add(hit["rid"])
        extra.append(hit)
        bonus.append(2. / (1. + rank / 8))
    ranked = [(scores[i], r["rid"]) for i, r in enumerate(rows)
              if allowed[i] and r["metadata"]["session_id"] != session]
    if extra:
        # Only the extra turns can borrow cues from the newly retrieved material.
        new_scores, new_allowed = score_turns(q, rows + extra)
        ranked.extend((new_scores[j] + bonus[j - len(rows)], row["rid"])
                      for j, row in enumerate(extra, len(rows)) if new_allowed[j])
    order = [rid for _, rid in sorted(ranked, key=lambda pair: -pair[0])]
    picked = fill(chosen, order, lengths, 8, 304)
    page = fill(chosen, order, lengths, len(chosen) + 4, 256 + sum(lengths[i] for i in chosen))
    return seen, picked, page


def compare(q, rows, costs, lengths, fetch):
    scores, allowed = score_turns(q, rows)
    visible = _select(rows, q, costs.__getitem__, voice=True, links=_neighbors(rows),
                      adaptive_limits=(240, 304))
    chosen = [r["rid"] for r in visible]
    pool = {r["rid"] for r in rows}
    anchors = [i for i, ok in enumerate(allowed) if ok and rows[i]["rid"] in chosen]
    anchor = max(anchors, key=scores.__getitem__) if anchors else None
    queries = prompts(q, rows, anchor) if anchor is not None else {}
    out = {"adaptive": (pool, chosen, chosen, False, False)}
    for name in METHODS:
        prompt = queries.get(name)
        if anchor is None:
            out[name] = out["adaptive"]
            continue
        hits = fetch(prompt) if prompt else []
        result = follow_up(q, rows, chosen, anchor, hits, scores, allowed, lengths)
        out[name] = (*result, bool(prompt), bool(prompt and prompt != queries["topic"]))
    return out, rows[anchor]["rid"] if anchor is not None else None


def record(totals, out, anchor, refs, days, lengths):
    pool, before, *_ = out["adaptive"]
    groups = ["all"]
    if len({days[i] for i in refs}) > 1:
        groups.append("days")
    for method, (available, pick, page, called, changed) in out.items():
        size = sum(lengths[i] for i in pick)
        if (pick[:len(before)] != before or len(pick) > 8 or size > 304
                or len(set(pick)) != len(pick) or not pool <= available):
            raise ValueError("selection violates prefix or budget")
        missing = refs - pool
        distant = {i for i in missing if anchor is not None and days[i] != days[anchor]}
        shown = set(pick)
        added = shown - set(before)
        for group in groups:
            c = totals[group][method]
            c.update(n=1, pool=refs <= available, complete=refs <= shown, any=bool(refs & shown),
                     page=refs <= set(page), calls=called, changed=changed,
                     open_calls=called and len(before) < 8 and sum(lengths[i] for i in before) < 304,
                     extra_tokens=sum(lengths[i] for i in added), appended=len(added),
                     cited=len(added & refs), new_complete=bool(missing) and refs <= shown,
                     new_page=bool(missing) and refs <= set(page), new_hits=len(missing & available),
                     distant_pool=len(distant & available), distant_shown=len(distant & shown))
            for name in ("existing", "topic"):
                other = set(out[name][1])
                c[name + "_gain"] += refs <= shown and not refs <= other
                c[name + "_loss"] += refs <= other and not refs <= shown


def evaluate(data, make_db, enc):
    totals = defaultdict(lambda: defaultdict(Counter))
    for texts, ages, meta, questions, clock in data:
        costs = {t: len(enc.encode_ordinary(t)) for t in texts.values()}
        lengths = {i: costs[t] for i, t in texts.items()}
        now = float(int(time.time()))
        created = {i: now - age for i, age in ages.items()}
        days = {i: calendar_window(stamp, now, clock) for i, stamp in created.items()}
        db = make_db()
        try:
            index = populate(db, texts, created, metadata=meta)
            for qa in questions:
                group, refs = eligibility(qa, texts)
                if group != "eligible":
                    continue
                q = qa["question"]
                _, rows, _, _, calls = candidates(db, q, now, index, costs)
                if calls > 3:
                    raise ValueError("unexpected baseline reads")

                @lru_cache(maxsize=3)
                def fetch(prompt):
                    hits = db.recall(query=prompt, query_embedding=db.embed(prompt), namespace="default",
                                     top_k=40, skip_reinforce=True, expand_entities=False,
                                     time_window=(0., now))
                    if any(not 0 <= r["created_at"] <= now for r in hits):
                        raise ValueError("outside time window")
                    return [dict(r, rid=index[r["rid"]]) for r in eligible(hits, "default")]

                out, anchor = compare(q, rows, costs, lengths, fetch)
                record(totals, out, anchor, refs, days, lengths)
        finally:
            db.close()
    return totals


if __name__ == "__main__":
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", choices=["dev", "held", "transfer", "remainder"])
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        parser.error("invalid shard")
    locomo = args.split in ("dev", "held")
    samples = dataset(args.source, args.split) if locomo else read(args.source, args.split == "remainder")
    data = dated_histories(samples[args.index::args.shards], locomo)
    print(json.dumps(evaluate(data, factory(args.cache, "base"), tiktoken.get_encoding("cl100k_base"))))
