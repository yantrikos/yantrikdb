"""#307: Python recall exposes rank_score alongside score."""
import math

from yantrikdb import YantrikDB

DIM = 8


def _vec(seed: float) -> list[float]:
    raw = [math.sin(seed * (i + 1) * 1.7) + math.cos(seed * (i + 2) * 0.3) for i in range(DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def test_recall_response_contains_rank_score(tmp_path):
    db = YantrikDB(str(tmp_path / "rank.db"), DIM)
    try:
        db.record("alpha fact", embedding=_vec(1.0))
        db.record("beta fact", embedding=_vec(2.0))
        hits = db.recall(query_embedding=_vec(1.0), top_k=5)
        assert hits and all("rank_score" in h for h in hits)
        # With a pool below the MMR gate, rank_score equals score.
        assert all(h["rank_score"] == h["score"] for h in hits)
    finally:
        db.close()
