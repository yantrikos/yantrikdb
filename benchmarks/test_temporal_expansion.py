import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from temporal_expansion import (
    CUTS, DAY, POLICIES, Lexical, assess, band_pool, choose, dataset, read_turns, visible, windows,
)
from temporal_expansion_score import adjusted_p, validate


class TemporalExpansionTests(unittest.TestCase):
    def test_inclusive_boundaries_belong_to_exactly_one_band(self):
        now = 1_800_000_000.0
        bands = list(windows(now))
        for n, days in enumerate(CUTS):
            edge = now - days * DAY
            for date, want in [(edge, n), (math.nextafter(edge, -math.inf), n + 1)]:
                self.assertEqual([j for j, (a, b) in enumerate(bands) if a <= date <= b], [want])
        self.assertEqual(bands[0][1], now)
        self.assertEqual(bands[-1][0], 0)

    def test_band_limits_deduplication_and_backfill(self):
        base = list(range(40))
        pools = [base[:4] + list(range(40, 60)), [1, 40, 60], [], []]
        combined = band_pool(base, pools)
        self.assertEqual(combined, base[:4] + list(range(40, 49)) + [60] + base[4:30])
        self.assertEqual(band_pool([1, 2], [[], [], [], []]), [1, 2])

    def test_first_full_stops_at_30_days_without_exposing_future_hits(self):
        now = DAY * 200
        base = list(range(40))

        def search(bounds, k):
            if k == 13:
                return [], 0
            if bounds[0] == 0:
                return base, 4
            if bounds[0] == now - 7 * DAY:
                return [1], 1
            self.assertEqual(bounds, (now - 30 * DAY, now))
            return base[2:10], 2

        lex = Lexical({i: "topic" for i in base})
        picks, times, calls, extra = choose("topic", search, lex, now)
        self.assertEqual((calls, times[1], extra), (2, 3, 0))
        self.assertEqual(picks["first_full"], base[2:10])
        self.assertEqual(picks["bands"], base[:8])

    def test_empty_history_falls_back_to_global(self):
        picks, times, calls, _ = choose("topic", lambda bounds, k: ([], 1), Lexical({}), DAY * 200)
        self.assertEqual((calls, times[1]), (4, 4))
        self.assertTrue(all(v == [] for v in picks.values()))

    def test_protection_and_ties_including_unseen_positions(self):
        texts = {i: "topic" for i in range(9)}
        texts[7] = "rare"
        lex = Lexical(texts)
        base = list(range(6))
        self.assertEqual(lex.select("rare", [0, 1, 2, 3, 8, 6, 5, 7, 4], base),
                         [0, 1, 2, 3, 7, 4, 5, 8])

    def test_no_partial_credit_for_truncation(self):
        self.assertEqual(visible([0, 1, 2], {0: 257, 1: 4, 2: 3}, 262), ({1}, 262))
        picks = {k: [1, 2] for k in POLICIES}
        picks["global"] = [1]
        group, old, scores = assess(dict(category=2, evidence=[1, 2]), picks,
                                    {1: 4, 2: 5}, {1: DAY, 2: 91 * DAY})
        self.assertEqual((group, old), ("eligible", True))
        self.assertTrue(scores["bands"]["complete"])
        self.assertFalse(scores["bands"]["strict"])
        self.assertFalse(scores["global"]["complete"])

    def test_adversarial_and_malformed_labels_are_separate(self):
        for category, refs, expected in [(5, [0], "adversarial"), (3, [], "empty"),
                                         (1, [10], "unresolved"), (1, list(range(9)), "over_budget")]:
            group, old, _ = assess(dict(category=category, evidence=refs), {"global": []},
                                   dict.fromkeys(range(9), 4), {})
            self.assertEqual((group, old), (expected, False))

    def test_duplicate_message_ids_rejected(self):
        row = dict(dia_id="id", speaker="A", text="test")
        with self.assertRaises(ValueError):
            read_turns(dict(session_1_date_time="1:00 pm on 1 May, 2023", session_1=[row, row]))

    def test_cluster_sign_test_counts_both_tails_and_three_comparisons(self):
        self.assertEqual(adjusted_p([1] * 8), 6 / 256)
        self.assertEqual(adjusted_p([1, -1] * 4), 1)

    def test_reject_wrong_input_or_missing_outputs(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text("[]", encoding="utf8")
            with self.assertRaises(ValueError):
                dataset(path, "dev")
        with self.assertRaises(ValueError):
            validate([], [dict(sample_id="x", qa=[{}])])


if __name__ == "__main__":
    unittest.main()
