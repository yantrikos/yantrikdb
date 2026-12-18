"""Offline tests for confidence policy, negative controls and scoring."""

import math
import unittest

from confidence_logits import documents
from confidence_negatives import withheld
from confidence_policy import Cutoffs, calibrate, choose, percentile, substitute
from confidence_score import positions
from confidence_stress import validate_redaction


class PolicyTests(unittest.TestCase):
    def test_nearest_rank_with_ties(self):
        self.assertEqual(percentile(list(range(1, 21)), .95), 19)
        self.assertEqual(calibrate([([.1, .2], [1, 2])] * 20), Cutoffs(2, .2, 2, .2))
        with self.assertRaises(ValueError):
            percentile([], .95)

    def test_empty_search_contributes_no_score_and_never_triggers(self):
        cuts = calibrate([([], [])] + [([v], [v]) for v in range(1, 5)])
        self.assertEqual(cuts, Cutoffs(4, 4, 3, 3))
        _, triggers = choose([], [], cuts)
        self.assertFalse(any(triggers.values()))
        with self.assertRaises(ValueError):
            calibrate([([], [])])

    def test_fail_closed_on_misaligned_scores(self):
        cut = Cutoffs(5, 5, 4, 4)
        for model in ([], [math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                choose([1], model, cut)

    def test_protected_leader_and_two_swaps_maximum(self):
        scores = [-20, 1, 1, 1, 0, 0, 0, 0, 3, 6, 5]
        self.assertEqual(substitute(scores), [0, 1, 2, 3, 4, 5, 10, 9])
        self.assertEqual(substitute(scores, 5), [0, 1, 2, 3, 4, 5, 6, 9])
        self.assertEqual(substitute(scores, 6), list(range(8)))

    def test_gate_is_strict_and_swap_margin_is_inclusive(self):
        scores = [0] * 8 + [2]
        picks, flags = choose([1] * 9, scores, Cutoffs(2, 1, 1, 1))
        self.assertEqual(set(flags.values()), {False})
        self.assertEqual(picks["model"], picks["baseline"])
        self.assertEqual(picks["strict_swap"], picks["baseline"])
        self.assertEqual(picks["margin"][-1], 8)
        self.assertEqual(substitute([0] * 8 + [1.999]), list(range(8)))

    def test_short_or_equal_results_retain_order(self):
        for n in (0, 1, 7, 8, 40):
            picks, _ = choose([0] * n, [0] * n, Cutoffs(-1, -1, -1, -1))
            for order in picks.values():
                self.assertEqual(order, list(range(min(8, n))))


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.q = {
            "question_id": "example", "question": "query",
            "question_date": "2026/06/04 (Thu) 00:00",
            "haystack_dates": ["2026/06/01 (Mon) 00:00"] * 3,
            "haystack_session_ids": ["a", "b", "a"],
            "haystack_sessions": [[{"content": "one", "has_answer": True}],
                                  [{"content": str(i)} for i in range(8)],
                                  [{"content": "duplicate"}]],
            "answer_session_ids": ["a"],
        }

    def test_withhold_every_occurrence_and_strip_labels(self):
        item = withheld(self.q)
        self.assertEqual(list(map(len, item["haystack_sessions"])), [0, 8, 0])
        self.assertNotIn("answer_session_ids", item)
        self.assertEqual(len(self.q["haystack_sessions"][0]), 1)

    def test_marked_only_keeps_indices_and_neighboring_context(self):
        self.q["haystack_sessions"][0].append({"content": "more"})
        item = withheld(self.q, marked_only=True)
        self.assertEqual(item["haystack_sessions"][0], [{"content": ""}, {"content": "more"}])
        self.assertEqual(item["haystack_sessions"][2], [{"content": "duplicate"}])
        validate_redaction(self.q, {"hits": [(0, 1, .5)]})
        with self.assertRaisesRegex(ValueError, "leaked"):
            validate_redaction(self.q, {"hits": [(0, 0, .5)]})

    def test_abstention_and_mismatch_excluded(self):
        self.assertIsNone(withheld(dict(self.q, question_id="example_abs")))
        self.assertIsNone(withheld(dict(self.q, answer_session_ids=["b"])))

    def test_reject_leaked_or_future_position(self):
        hits = [(1, j, 0.) for j in range(8)]
        self.assertEqual(len(positions(self.q, {"hits": hits}, True)), 8)
        with self.assertRaisesRegex(ValueError, "support"):
            positions(self.q, {"hits": hits + [(2, 0, 0.)]}, True)
        self.q["haystack_dates"][1] = "2026/06/05 (Fri) 00:00"
        with self.assertRaisesRegex(ValueError, "future"):
            documents(self.q, hits)
        with self.assertRaisesRegex(ValueError, "future"):
            positions(self.q, {"hits": hits}, True)
