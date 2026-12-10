"""A record written through the Python wrapper must be chunked AT WRITE TIME.

The regression this guards (#276): with an embedder held on the Python side, the
wrapper routed to `record_with_idempotency(..., chunks: &[])`. The engine then
never minted windows — the tail of a long record sat in no vector until somebody
ran `rechunk_long_records()`. The suite stayed green the whole time, because every
existing chunk test wrote through `record_text()`, the path without a Python
embedder.

What is asserted here:
  1. a long write, through `record()` or `record_text()`, leaves chunk vectors
     in the store, with no backfill called;
  2. a query built from the record's TAIL ranks it FIRST through the vector lane
     alone, ahead of distractors that share a little of the tail's vocabulary.
     Without window vectors the record's only vector is its head, which shares
     nothing with the tail, so a distractor wins and the test fails;
  3. writing the same text again adds windows for the new record and does not
     duplicate or overwrite the first record's windows.

The long text stays under the 16-window cap, so none of this depends on how the
cap lays windows out (#277).
"""

import hashlib

import pytest

from yantrikdb import YantrikDB

DIM = 96
WINDOW_LIMIT = 200


class TruncatingHashEmbedder:
    """Deterministic bag-of-words vectors, truncated like a real model.

    Truncation matters: `detect_embedder_window()` finds the window by watching
    where the vector stops changing as the text grows. An embedder that reads the
    whole string would report "no truncation" and the engine would never chunk.
    """

    def encode(self, text):
        text = text[:WINDOW_LIMIT]
        vec = [0.0] * DIM
        for word in text.split():
            h = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16)
            vec[h % DIM] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


@pytest.fixture
def db(tmp_path):
    store = YantrikDB(str(tmp_path / "chunks.db"), DIM)
    store.set_embedder(TruncatingHashEmbedder(), allow_unverified_embedder=True)
    return store


HEAD_SENTENCE = "landschaftsprotokoll wege bewaldung kamm wanderung abschnitt "
TAIL_WORDS = ["quastenflosser", "zirbelkiefer", "klangschale", "nebelhorn", "amethystvogel"]
TAIL = " ".join(TAIL_WORDS)
# ~1.5k chars of head: past the head window, inside 16 windows of the probed
# window (<= 200 chars), so the geometry is the contiguous, uncapped one.
HEAD = HEAD_SENTENCE * 25

# Each distractor shares ONE tail word and nothing with the head. Its cosine to
# the tail query is about 1/sqrt(5 * 4) = 0.22: more than a head-only vector
# scores (0), less than a window that carries the tail.
DISTRACTORS = [
    f"{word} grauwacke feldspat moorbirke" for word in TAIL_WORDS
]


def long_text():
    # The tail twice, so the window holding it is mostly tail.
    return f"{HEAD}{TAIL} {TAIL}"


def chunk_vectors(store):
    stats = store.stats()
    return stats["chunk_vectors"] if isinstance(stats, dict) else stats.chunk_vectors


def rids(hits):
    results = hits["results"] if isinstance(hits, dict) else hits
    return [str(h.get("rid")) for h in results]


@pytest.mark.parametrize("method", ["record", "record_text"])
def test_long_write_mints_chunks_and_ranks_first_on_its_tail(db, method):
    window = db.detect_embedder_window()
    assert window, "the probe must find the truncating window"
    assert window <= WINDOW_LIMIT, f"unexpected window {window}"

    text = long_text()
    assert len(text) > 2 * window, "the text must overflow the window by more than one"
    assert len(text) < window + 15 * int(window * 0.8), "the text must stay under the cap"

    for d in DISTRACTORS:
        db.record(d)
    assert chunk_vectors(db) == 0
    rid = getattr(db, method)(text)

    # 1. windows exist straight after the write — no rechunk_long_records() call
    assert chunk_vectors(db) > 0, "the write path minted no window vectors (#276)"

    # 2. the TAIL ranks the record first through the vector lane alone
    emb = TruncatingHashEmbedder().encode(TAIL)
    ranked = rids(db.recall(query_embedding=emb, top_k=len(DISTRACTORS) + 1))
    assert ranked[0] == rid, (
        f"a tail-only query must rank the long record first; got position "
        f"{ranked.index(rid) if rid in ranked else 'absent'} of {len(ranked)}"
    )


def test_second_write_adds_its_own_windows_without_duplicates(db):
    db.detect_embedder_window()
    text = long_text()

    first = db.record(text)
    after_first = chunk_vectors(db)
    assert after_first > 0

    second = db.record(text)
    assert second != first
    # a second record carries its own window set: the count grows, nothing is lost
    assert chunk_vectors(db) == after_first * 2


def test_an_explicit_embedding_is_written_without_windows(db):
    # The caller's vector is the payload; the wrapper cannot know which text
    # windows it would correspond to, so it adds none (the backfill can).
    db.detect_embedder_window()
    db.record(long_text(), embedding=TruncatingHashEmbedder().encode(long_text()))
    assert chunk_vectors(db) == 0
