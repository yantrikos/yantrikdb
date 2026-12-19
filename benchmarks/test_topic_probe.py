import unittest
from collections import Counter, defaultdict
from unittest.mock import patch

from topic_probe import cue, merge, record_refill
from turn_pairs import select


class TopicProbeTests(unittest.TestCase):
    def test_strip_only_whole_names_and_keep_order(self):
        query = "What did Jo and Sam Lee say about Jordan's bicycle?"
        self.assertEqual(cue(query, ["Jo", "Sam Lee"]), "say Jordan bicycle")
        self.assertEqual(cue(query, ["Jo", "Sam Lee"], keep_names=True),
                         "Jo Sam Lee say Jordan bicycle")

    def test_no_topic_no_probe(self):
        for keep in (True, False):
            self.assertFalse(cue("When did Sam?", ["Sam"], keep_names=keep))

    @patch("turn_pairs.score_turns")
    def test_rank_bonus_cannot_admit_an_unrelated_message(self, score):
        rows = [dict(rid=i) for i in range(10)]
        score.return_value = ([1.] * 10, [True] * 9 + [False])
        result = select("q", rows, dict.fromkeys(range(10), 5), topic_ranks={9: 0, 8: 2})
        self.assertEqual(result[:3], rows[:3])
        self.assertIn(rows[8], result)
        self.assertNotIn(rows[9], result)

    @patch("topic_probe.score_turns")
    def test_refill_uses_available_space_after_all_selected_turns(self, score):
        rows = [dict(rid=i, text=str(i)) for i in range(10)]
        score.return_value = (list(range(10)), [True] * 9 + [False])
        lengths = dict.fromkeys(range(10), 10)
        lengths[0] = 160
        totals = defaultdict(lambda: defaultdict(Counter))
        record_refill(totals, "q", rows, rows[:8], lengths,
                      {str(i): n for i, n in lengths.items()}, {1, 8}, True)
        self.assertEqual(totals["all"][120]["added"], 1)
        self.assertEqual(totals["multi"][120]["after"], 1)
        self.assertEqual(totals["all"][240]["added"], 0)

    def test_merge_preserves_initial_rows_and_limits_pool(self):
        base = [dict(rid=i) for i in range(52)]
        hits = [dict(rid=i, score=5) for i in range(44, 84)]
        result = merge(base, hits)
        self.assertEqual(result[:52], base)
        self.assertEqual([r["rid"] for r in result], list(range(80)))
