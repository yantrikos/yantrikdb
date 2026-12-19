"""Checks for the opt-in, read-only English turn selector."""

import copy
import random

import pytest

from yantrikdb.episode import select_episode_hits


def turn(i, text="Packing supplies", speaker="Sam"):
    return dict(rid=str(i), text=text, namespace="team", current_status="active",
                score=1 / (i + 1), why_retrieved=["topic"], metadata={"speaker": speaker})


def test_filters_stale_before_fallback():
    rows = [turn(i) for i in range(12)]
    rows[1]["current_status"] = "superseded"
    rows[3]["superseded_by"] = "10"
    rows[6]["metadata"] = None
    result = select_episode_hits("What did Sam paint?", rows, count_tokens=len)
    assert result == [rows[i] for i in (0, 2, 4, 5, 6, 7, 8, 9)]
    assert select_episode_hits("question", [], count_tokens=len) == []


def test_rejects_mixed_duplicate_or_oversized_input():
    rows = [turn(i) for i in range(41)]
    for invalid in (rows, rows[:3] + rows[:1], [rows[0], dict(rows[1], namespace="private")]):
        with pytest.raises(ValueError):
            select_episode_hits("What did Sam paint?", invalid, count_tokens=len)


def test_named_author_no_mutation_and_no_overdraft():
    pytest.importorskip("nltk")
    rows = [turn(i) for i in range(8)]
    rows.extend([turn(8, "I painted", "Maya"), turn(9, "Maya: " + "painting " * 40, "Maya")])
    original = copy.deepcopy(rows)
    q = "What did Maya paint?"
    result = select_episode_hits(q, rows, count_tokens=len)
    assert result[:3] == original[:3]
    assert len(result) == 8
    assert rows[8] in result and rows[9] not in result
    assert rows == original
    with pytest.raises(ValueError):
        select_episode_hits(q, rows, count_tokens=lambda _: -1)


def test_randomized_budget_and_provenance():
    pytest.importorskip("nltk")
    rng = random.Random(42)
    for _ in range(100):
        rows = [turn(i, rng.choice(["mural", "paint", "packing"]) * rng.randint(1, 55),
                     rng.choice(["Maya", "Sam"])) for i in range(rng.randint(8, 40))]
        result = select_episode_hits("Did Maya paint a mural?", rows, count_tokens=len)
        assert result[:3] == rows[:3]
        assert len(result) == len({r["rid"] for r in result}) == 8
        assert all(r is rows[int(r["rid"])] for r in result)
        for cap in (256, 10000):
            assert sum(min(len(r["text"]), cap) for r in result) <= sum(
                min(len(r["text"]), cap) for r in rows[:8]
            )
