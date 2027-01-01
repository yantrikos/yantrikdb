"""Persisted embedder-window identity across reopens and attach swaps (#317/#406).

Review on #410:
  * a reopened store whose window came from the file reports it as persisted;
  * the persisted flag clears when the window is reset (swap to an embedder
    that declares nothing);
  * an empty or whitespace-only ``fingerprint`` is "not declared": it falls
    through to ``digest``, and two models that both carry ``fingerprint = ""``
    never share one window.
"""

from __future__ import annotations

import hashlib
import warnings

from yantrikdb import YantrikDB

DIM = 32
WINDOW_LIMIT = 200


class TruncatingEmbedder:
    """Deterministic truncating embedder; attributes declare the identity."""

    def __init__(self, **attrs):
        for key, value in attrs.items():
            setattr(self, key, value)

    def encode(self, text):
        text = text[:WINDOW_LIMIT]
        vec = [0.0] * DIM
        for word in text.split():
            h = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16)
            vec[h % DIM] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


def _open(path, embedder):
    db = YantrikDB(str(path), DIM)
    db.set_embedder(embedder, allow_unverified_embedder=True)
    return db


def _detect(db):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        window = db.detect_embedder_window()
    return window, [str(w.message) for w in caught]


def test_reopen_with_same_declared_identity_reports_the_window_as_persisted(tmp_path):
    path = tmp_path / "declared.db"
    db = _open(path, TruncatingEmbedder(fingerprint="py/model-a"))
    window, warned = _detect(db)
    assert window is not None
    assert not warned
    assert db.stats()["embedder_window_persisted"] is True
    db.close()

    reopened = _open(path, TruncatingEmbedder(fingerprint="py/model-a"))
    stats = reopened.stats()
    assert stats["embedder_window_chars"] == window
    assert stats["embedder_window_persisted"] is True, (
        "a window adopted from the file must report as persisted"
    )
    reopened.close()


def test_switching_to_an_embedder_declaring_nothing_clears_the_window_and_flag(tmp_path):
    path = tmp_path / "swap.db"
    db = _open(path, TruncatingEmbedder(fingerprint="py/model-a"))
    window, _ = _detect(db)
    assert window is not None
    assert db.stats()["embedder_window_persisted"] is True

    db.set_embedder(TruncatingEmbedder(), allow_unverified_embedder=True)
    stats = db.stats()
    assert stats["embedder_window_chars"] is None
    assert stats["embedder_window_persisted"] is False
    db.close()


def test_blank_or_whitespace_fingerprint_falls_through_to_digest(tmp_path):
    path = tmp_path / "digest.db"
    db = _open(path, TruncatingEmbedder(fingerprint="   ", digest="py/model-d"))
    window, warned = _detect(db)
    assert window is not None
    assert not warned, f"declared digest should persist: {warned}"
    assert db.stats()["embedder_window_persisted"] is True
    db.close()

    reopened = _open(path, TruncatingEmbedder(digest="py/model-d"))
    stats = reopened.stats()
    assert stats["embedder_window_chars"] == window
    assert stats["embedder_window_persisted"] is True
    reopened.close()


def test_blank_fingerprint_alone_is_not_declared_and_inherits_nothing(tmp_path):
    path = tmp_path / "blank.db"
    db = _open(path, TruncatingEmbedder(fingerprint=""))
    window, _ = _detect(db)
    assert window is not None
    stats = db.stats()
    assert stats["embedder_window_persisted"] is False, (
        "an empty fingerprint must not key a persisted window"
    )
    db.close()

    reopened = _open(path, TruncatingEmbedder(fingerprint="  "))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reopened.detect_embedder_window()
    assert any("declares no `fingerprint` or `digest`" in str(w.message) for w in caught)
    stats = reopened.stats()
    assert stats["embedder_window_persisted"] is False
    reopened.close()
