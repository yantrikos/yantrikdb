"""Experimental, opt-in selection of English conversation turns after recall."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from functools import lru_cache

_STOP = frozenset("""
about after all also and any are around before being both can could did does doing
during each else ever for from get got had has have having her here him his how
into its like many might more most much name not now one only other our out she
should some than that the their them then there these they this those through
times two under very was were what when where which who whom why will with would
you your
""".split())


@lru_cache(maxsize=1)
def _stemmer():
    try:
        from nltk.stem.snowball import EnglishStemmer
    except ImportError as exc:
        raise ImportError("Episode selection requires the optional nltk package") from exc
    return EnglishStemmer()


def _topic(query, speakers, stem):
    body = query.casefold()
    named = set()
    for name in sorted(set(speakers), key=lambda s: (-len(s), s)):
        body, count = re.subn(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", body)
        if count:
            named.add(name)
    return named, {stem(t) for t in re.findall(r"[^\W_]{3,}", body) if t not in _STOP}


def session_records(
    session_id: str,
    turns: Sequence[tuple[str, str]],
    *,
    namespace: str,
    created_at: float,
    start_index: int = 0,
) -> list[dict]:
    """Prepare one timestamped conversation for record_batch, without writing.

    Use an immutable session ID unique within the namespace. For chunked
    imports continue the original zero-based positions with start_index.
    Supply a real session timestamp shared by the turns. Keep distinct turn
    timestamps when known by setting them on individual items before storage.
    """
    if not all(isinstance(s, str) and s.strip() for s in (session_id, namespace)):
        raise ValueError("session_id and namespace must be nonempty strings")
    if type(start_index) is not int or start_index < 0 or not math.isfinite(created_at):
        raise ValueError("invalid start index or timestamp")
    items = []
    for n, (author, body) in enumerate(turns, start_index):
        if not all(isinstance(s, str) and s.strip() for s in (author, body)):
            raise ValueError("expected a speaker and nonempty turn text")
        items.append(dict(text=f"{author}: {body}", namespace=namespace, created_at=created_at,
                          metadata=dict(session_id=session_id, turn_index=n, speaker=author)))
    return items


def record_session(
    db,
    session_id: str,
    turns: Sequence[tuple[str, str]],
    *,
    namespace: str,
    created_at: float,
    start_index: int = 0,
    embeddings: Sequence[Sequence[float]] | None = None,
) -> list[str]:
    """Import immutable turns with durable per-position retry keys.

    Reuse the same writer, namespace, session ID, original positions and
    timestamp on retry. A changed payload conflicts. Retrying a forgotten
    turn returns its old ID without restoring it. This does not deduplicate
    earlier unkeyed writes. Use a new session ID for a different transcript.

    Without embeddings, use a native embedder and one keyed record per turn.
    These writes are not atomic. Retry the same chunk after interruption.
    With explicit vectors, use record_batch and preserve the exact vectors
    on retry. Keep the same embedding mode for a given position.
    """
    import hashlib

    items = session_records(session_id, turns, namespace=namespace, created_at=created_at,
                            start_index=start_index)
    if embeddings is not None and len(embeddings) != len(items):
        raise ValueError("expected one embedding per turn")
    if not items:
        return []
    # Claims can outlive the text. Exclude the payload and raw session ID.
    # The engine scopes these keys to the origin actor and namespace.
    prefix = "episode:v1:" + hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    for i, item in enumerate(items):
        item["idempotency_key"] = f"{prefix}:{start_index + i}"
        if embeddings is not None:
            item["embedding"] = embeddings[i]
    if embeddings is not None:
        return db.record_batch(items)
    return [db.record(**item) for item in items]


def _speaker(row):
    meta = row.get("metadata")
    name = meta.get("speaker") if isinstance(meta, dict) else None
    return name if isinstance(name, str) and name.strip() else ""


def _position(row):
    meta = row.get("metadata")
    if isinstance(meta, dict):
        key, n = meta.get("session_id"), meta.get("turn_index")
        if isinstance(key, str) and key.strip() and type(n) is int and n >= 0:
            return key, n
    return None


def _neighbors(rows):
    slots = {}
    for i, row in enumerate(rows):
        key = _position(row)
        if key is not None:
            slots[key] = i if key not in slots else None
    result = {}
    for (session, n), i in slots.items():
        j = slots.get((session, n + 1))
        if i is None or j is None:
            continue
        a, b = (_speaker(rows[k]).strip().casefold() for k in (i, j))
        if a and b and a != b:
            result[i, 1] = j
            result[j, -1] = i
    return result


def _expand_turns(base, search):
    combined = {r["rid"]: r for r in base}
    # Only a labelled seed can have an edge in _neighbors. Keep the first
    # occurrence of each timestamp if any positioned seed there can use it.
    times = {}
    for row in base:
        if _position(row) is not None:
            stamp = row["created_at"]
            times[stamp] = times.get(stamp, False) or bool(_speaker(row))
    for stamp in [t for t, useful in times.items() if useful][:2]:
        for row in search((stamp, stamp)):
            combined.setdefault(row["rid"], row)
    rows = list(combined.values())
    links = _neighbors(rows)
    keep = dict.fromkeys(range(len(base)))
    for i in range(len(base)):
        for side in (-1, 1):
            j = links.get((i, side))
            if j is not None:
                keep[j] = None
    # Preserve ambiguity detected across all searches. Recomputing links
    # after truncation could make a duplicated position look unique.
    retained = {j: n for n, j in enumerate(list(keep)[:80])}
    edges = {(retained[i], side): retained[j] for (i, side), j in links.items()
             if i in retained and j in retained}
    return [rows[j] for j in retained], edges


def recall_episode(
    db,
    query: str,
    *,
    namespace: str,
    count_tokens: Callable[[str], int],
    use_context: bool = True,
    search_session_times: bool = False,
    extended: bool = False,
    adaptive: bool = False,
    max_text_tokens: int | None = None,
    keep_text_tokens: int | None = None,
    time_window: tuple[float, float] | None = None,
    domain: str | None = None,
    source: str | None = None,
    memory_type: str | None = None,
    certainty_min: float | None = None,
    event_after: float | None = None,
    event_before: float | None = None,
) -> list[dict]:
    """Opt-in English conversation recall. Return up to eight current hits by default.

    Use trusted speaker, session_id and turn_index metadata. Only adjacent
    turns by different speakers can supply context. Set use_context=False
    to use speaker cues alone. Literal user/assistant roles assume that
    first-person questions come from the user. Results without speaker
    labels keep their original positions and cannot supply context.

    With search_session_times, search up to two timestamps from labelled
    turns with session positions for immediate neighbors. This is useful
    for transcripts dated per session. Searches share filters and disable
    reinforcement. Multiple reads are not a transaction. Use a stable store
    for multi-read comparisons.

    With extended=True, append up to four more labelled messages from the
    same pool, with up to 512 extra text tokens and 256 per extra message.
    Alternate between conversational relevance and engine order for the
    requested speaker. Leave the original selection in place.

    With adaptive=True, keep the ordinary selection at keep_text_tokens
    (default 240, clamped to the total limit) and fill empty slots with
    strong topic matches up to max_text_tokens (default 304). This may
    include candidates outside the original eight. Explicit keep_text_tokens
    requires an explicit total cap. Combining adaptive and extended keeps
    the adaptive result first, then adds up to four more topic matches
    in score order within the same total cap, at most 256 tokens each.
    This combination does not use extended's separate 512-token allowance.

    max_text_tokens optionally bounds the sum of message text tokens. Skip
    a selected turn if it will not fit and try later turns, without clipping.
    The limit covers both sets of turns. Metadata and wrappers are extra.
    Set keep_text_tokens to a previous, smaller cap to pack that selection
    first, then append skipped turns that fit the new cap. This preserves
    the ordinary smaller-cap result for the same ordered candidates.
    """
    if type(adaptive) is not bool:
        raise ValueError("adaptive must be a boolean")
    if type(extended) is not bool:
        raise ValueError("extended must be a boolean")
    if not isinstance(namespace, str) or not namespace.strip():
        raise ValueError("supply one namespace")
    if max_text_tokens is not None and (type(max_text_tokens) is not int or max_text_tokens < 1):
        raise ValueError("max_text_tokens must be a positive integer")
    if keep_text_tokens is not None and (
            type(keep_text_tokens) is not int or max_text_tokens is None
            or not 1 <= keep_text_tokens <= max_text_tokens):
        raise ValueError("keep_text_tokens requires max_text_tokens and must be between 1 and that cap")
    vector = db.embed(query)

    def search(window):
        hits = db.recall(query=query, query_embedding=vector, top_k=40, namespace=namespace,
                         time_window=window, domain=domain, source=source, memory_type=memory_type,
                         certainty_min=certainty_min, event_after=event_after, event_before=event_before,
                         expand_entities=False, skip_reinforce=True)
        if len(hits) > 40 or len({r["rid"] for r in hits}) != len(hits):
            raise ValueError("invalid candidate pool")
        if any(r["namespace"] != namespace or
               (window is not None and not window[0] <= r["created_at"] <= window[1])
               for r in hits):
            raise ValueError("recall returned a hit outside the requested scope")
        return [r for r in hits if r["current_status"] == "active" and not r.get("superseded_by")]

    rows = search(time_window)
    exact_time = time_window is not None and time_window[0] == time_window[1]
    # There is no room for additional turns if every flexible position
    # is an unlabelled note. Exact-time requests already ran the probe.
    if (search_session_times and not exact_time and len(rows) == 40
            and any(_speaker(row) for row in rows[3:8])):
        rows, links = _expand_turns(rows, search)
    else:
        links = _neighbors(rows) if use_context else {}
    if adaptive:
        ceiling = max_text_tokens if max_text_tokens is not None else 304
        base = keep_text_tokens if keep_text_tokens is not None else min(240, ceiling)
        return _select(rows, query, count_tokens, voice=True, links=links if use_context else {},
                       adaptive_limits=(base, ceiling), extended=extended)
    selected = _select(rows, query, count_tokens, voice=True, links=links if use_context else {},
                       extended=extended)
    if max_text_tokens is None:
        return selected
    return _pack_turns(selected, count_tokens, max_text_tokens, keep=keep_text_tokens)


def _pack_turns(rows, count_tokens, remaining, *, keep=None):
    # Reuse the same candidates and counts for both passes. Repacking from
    # scratch at the larger limit could evict a shorter, later message.
    extra = 0 if keep is None else remaining - keep
    remaining -= extra
    packed, skipped = [], []
    for row in rows:
        n = count_tokens(row["text"])
        if type(n) is not int or n < 0:
            raise ValueError("expected nonnegative integer token counts")
        if n <= remaining:
            packed.append(row)
            remaining -= n
        elif extra:
            skipped.append((row, n))
    remaining += extra
    for row, n in skipped:
        if n <= remaining:
            packed.append(row)
            remaining -= n
    return packed


def select_episode_hits(
    query: str,
    hits: Sequence[dict],
    *,
    count_tokens: Callable[[str], int],
) -> list[dict]:
    """Choose up to eight whole turns from a single current, single-namespace recall.

    Pass up to 40 unique hits in engine rank order, with the trusted author in
    metadata["speaker"]. Use untrimmed English turns and a deterministic token
    counter for the text. This helper requires nltk but no downloaded corpora.
    The first three positions stay fixed. Original scores, provenance and
    input dictionaries remain intact. Slot order follows the original list
    with replacements in place, so scores need not decrease monotonically.

    This function neither reads nor writes a database. Obtain the input with
    skip_reinforce=True to avoid reinforcing every candidate. Never combine
    different requests or use this for historical, chronological or linked
    reads. Missing speaker labels leave the eligible order unchanged.
    """
    if len(hits) > 40:
        raise ValueError("expected at most 40 hits")
    if len({h["namespace"] for h in hits}) > 1:
        raise ValueError("expected a single namespace")
    if len({h["rid"] for h in hits}) != len(hits):
        raise ValueError("duplicate record IDs")
    rows = [h for h in hits if h["current_status"] == "active" and not h.get("superseded_by")]
    return _select(rows, query, count_tokens, voice=False, links={}, preserve_unlabelled=False)


def _extra_turns(chosen, scores, allowed, speakers, named, lengths, limit=512):
    """Alternate scored and speaker-specific pool hits without replacing a turn."""
    ranked = sorted((i for i, ok in enumerate(allowed) if ok and speakers[i]),
                    key=lambda i: -scores[i])
    speaker_order = [i for i, author in enumerate(speakers) if author and (not named or author in named)]
    taken = set(chosen)
    extra = []
    for primary, fallback in ((ranked, speaker_order), (speaker_order, ranked)) * 2:
        # The budget only shrinks. Never remove an earlier choice to fit a later one.
        candidate = next((i for order in (primary, fallback) for i in order
                          if i not in taken and 0 < lengths[i] <= min(256, limit)), None)
        if candidate is None:
            break
        extra.append(candidate)
        taken.add(candidate)
        limit -= lengths[candidate]
    return extra


def _adaptive_turns(chosen, scores, allowed, lengths, base, ceiling, *, extended=False):
    """Pack the ordinary prefix first. Score against the entire eligible pool."""
    result = []
    used = 0
    for i in chosen:
        if used + lengths[i] <= base:
            result.append(i)
            used += lengths[i]
    if len(result) == 8 and not extended:
        return result
    ranked = sorted((i for i, ok in enumerate(allowed) if ok), key=lambda i: -scores[i])
    if not ranked or scores[ranked[0]] <= 0:
        return result
    threshold = 0.8 * scores[ranked[0]]
    for i in ranked:
        if len(result) == 8 or scores[i] < threshold:
            break
        if i not in result and 0 < lengths[i] <= ceiling - used:
            result.append(i)
            used += lengths[i]
    if extended:
        # Keep the complete adaptive prefix even when fewer than eight fit.
        stop = len(result) + 4
        for i in ranked:
            if len(result) == stop or used == ceiling:
                break
            if i not in result and 0 < lengths[i] <= min(256, ceiling - used):
                result.append(i)
                used += lengths[i]
    return result


def _select(rows, query, count_tokens, *, voice, links, preserve_unlabelled=True, extended=False,
            adaptive_limits=None):
    def fallback():
        if adaptive_limits is None:
            return rows[:8]
        return _pack_turns(rows[:8], count_tokens, adaptive_limits[0])

    if len(rows) <= 8 and adaptive_limits is None:
        return rows
    names = [_speaker(row) for row in rows]
    if not all(names) and not preserve_unlabelled:
        return fallback()
    # A mixed namespace may also contain notes. Do not infer authorship
    # from their text, move them or promote them as part of an exchange.
    can_swap = any(names[3:8]) and any(names[8:])
    if not can_swap and (adaptive_limits is None or not any(names)):
        return fallback()
    speakers = [name.strip().casefold() for name in names]
    # Cache stems only within this request. Never cache a user's message text.
    stem = lru_cache(maxsize=2048)(_stemmer().stem)
    named, topic = _topic(query, filter(None, speakers), stem)
    if not topic:
        return fallback()

    bodies = [row["text"].removeprefix(name + ": ") if name else ""
              for row, name in zip(rows, names)]
    matches = [topic.intersection(stem(t) for t in re.findall(r"[^\W_]{2,}", body.lower()))
               for body in bodies]
    # Adding a neighbor must not rescale original terms.
    freq = Counter(word for words in matches[:40] for word in words)
    weight = {t: 1 + math.log((min(len(rows), 40) + 1) / (freq[t] + 1)) for t in topic}
    if voice and not named and "user" in speakers and "assistant" in speakers:
        if re.search(r"\b(i|my|me|mine)\b", query, re.I):
            named.add("user")
    questions = [s.rstrip().endswith("?") for s in bodies]
    scores, allowed = [], []
    for rank, words in enumerate(matches):
        borrowed = {}
        if not named or speakers[rank] in named:
            for side in (-1, 1):
                j = links.get((rank, side))
                if j is None:
                    continue
                # A preceding question or following statement is stronger
                # context than the opposite direction. Count each cue once.
                factor = 0.85 if questions[j] == (side == -1) else 0.4
                for t in matches[j] - words:
                    borrowed[t] = max(borrowed.get(t, 0), factor)
        score = 2.0 / (1 + rank / 8)
        allowed.append(bool(words or borrowed))
        if allowed[-1]:
            score += math.fsum(weight[t] for t in sorted(words))
            score += math.fsum(borrowed[t] * weight[t] for t in sorted(borrowed))
            if speakers[rank] in named:
                score += 2
                if voice and re.search(r"\b(i|i'm|my|we|our|me)\b", bodies[rank].lower()):
                    score += 1.5
            if questions[rank]:
                score -= 1
        scores.append(score)
    lengths = [count_tokens(h["text"]) for h in rows]
    if any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("expected nonnegative integer token counts")
    # Cap the credit for removing a long row to the benchmark's display limit.
    # Each insertion is whole and spends no more than the freed credit.
    chosen = list(range(min(8, len(rows))))
    credit = 0
    for _ in range(5 if can_swap else 0):
        best = None
        gain = 0.0
        for slot in range(3, 8):
            old = chosen[slot]
            if not names[old]:
                continue
            available = min(256, lengths[old]) + credit
            for i, can_add in enumerate(allowed):
                if not can_add or i in chosen or lengths[i] > min(256, available):
                    continue
                delta = scores[i] - scores[old]
                if delta > gain:
                    best, gain = (slot, i), delta
        if best is None:
            break
        slot, i = best
        credit += min(256, lengths[chosen[slot]]) - lengths[i]
        chosen[slot] = i
    if adaptive_limits is not None:
        chosen = _adaptive_turns(chosen, scores, allowed, lengths, *adaptive_limits, extended=extended)
    elif extended:
        chosen.extend(_extra_turns(chosen, scores, allowed, speakers, named, lengths))
    return [rows[i] for i in chosen]
