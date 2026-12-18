"""Run with python -m unittest discover -s benchmarks -p test_conversation_evidence.py."""

import random
import unittest

from conversation_budget import allocate
from conversation_evidence import choices, evaluate
from conversation_probes import probe
from conversation_followup_score import options


class TestConversationEvidence(unittest.TestCase):
    def test_neighbors_stay_in_session_and_keep_anchors(self):
        sessions = [[{"content": "x"}] * 3 for _ in range(8)]
        dates = [f"2026/01/{i+1:02}" for i in range(8)]
        hits = [(i, 1, 1.0) for i in range(8)]
        arms = choices(sessions, dates, hits)
        self.assertEqual(arms["global"], arms["score"])
        self.assertEqual(arms["nearby"][:4], arms["global"][:4])
        self.assertEqual(arms["nearby"][4:], [(i, 2) for i in range(4)])
        self.assertEqual(arms["wrong_day"][4:], [(i, 2) for i in range(4, 8)])
        ends = [(i, 2, 1.0) for i in range(8)]
        result = choices(sessions, [dates[0]] * 8, ends)
        self.assertEqual(result["nearby"][4:], [(i, 1) for i in range(4)])
        self.assertEqual(result["wrong_day"], result["global"])

    def test_duplicate_positions_removed_and_no_label_leakage(self):
        q = probe(0, "adjacent")
        sessions = q["haystack_sessions"]
        dates = q["haystack_dates"]
        hits = [(i, j, 0.1) for i in range(5) for j in (0, 1)]
        before = choices(sessions, dates, hits)
        for session in sessions:
            for turn in session:
                turn["has_answer"] = True
        self.assertEqual(choices(sessions, dates, hits), before)
        self.assertEqual(len(set(before["nearby"])), 8)

    def test_clipped_mark_and_missing_answer(self):
        class Encoder:
            def encode_ordinary(self, text):
                return text

        for kind in ("adjacent", "missing"):
            q = probe(0, kind)
            row = dict(id=q["question_id"], ms=0, hits=[[11, 1, 1.0], [10, 1, 0.9]])
            q["haystack_sessions"][11][1]["content"] = "x" * 257
            result = evaluate(q, row, Encoder())["results"]["global"]
            self.assertEqual(result["reached"], int(kind == "adjacent"))
            self.assertEqual(result["visible"], 0)
            self.assertFalse(result["complete"])
            self.assertTrue(result["lure_only"])

    def test_scoped_followup_preserves_all_eight_hits(self):
        row = {
            "hits": [(i, 0, 1.0) for i in range(13)],
            "local": {"hits": [(0, 0), (0, 1), (0, 2)]},
            "global": {"hits": [(i, 0) for i in range(12)]},
        }
        arms = options(row)
        self.assertEqual(arms["global"], arms["cached"])
        for slots in arms.values():
            self.assertEqual(slots[:8], arms["initial"])
            self.assertEqual(len(slots), len(set(slots)))
        self.assertEqual(arms["local"][8:], [(0, 1), (0, 2)])
        self.assertEqual(arms["local_fill"][10:], [(8, 0), (9, 0)])
        row["local"]["hits"].append((1, 1))
        with self.assertRaises(AssertionError):
            options(row)

    def test_budget_is_conserved_and_no_hit_loses_text(self):
        rng = random.Random(71)
        for _ in range(500):
            lengths = [rng.randrange(800) for _ in range(rng.randrange(9))]
            limit = rng.randrange(2049)
            base = allocate(lengths, "fixed", limit)
            for policy in ("rank", "fair"):
                allocation = allocate(lengths, policy, limit)
                self.assertEqual(sum(allocation), min(sum(lengths), limit))
                for b, a, n in zip(base, allocation, lengths, strict=True):
                    self.assertLessEqual(b, a)
                    self.assertLessEqual(a, n)


if __name__ == "__main__":
    unittest.main()
