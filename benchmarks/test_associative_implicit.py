import unittest

from associative_implicit import Association, opportunity
from associative_pool import adjacent, widen


class AssociationTests(unittest.TestCase):
    def setUp(self):
        texts = dict.fromkeys(range(60), "ordinary notes")
        texts[0] = "orchid copper"
        texts[8] = texts[9] = "orchid copper tickets"
        self.sessions = {i: int(i >= 9) for i in texts}
        self.rule = Association(texts, self.sessions)
        self.pool = list(range(12))

    def test_protect_seven_and_skip_same_session(self):
        picks = self.rule.select("tickets", self.pool)
        self.assertEqual(picks["global"], self.pool[:8])
        self.assertEqual(picks["next"], self.pool[:7] + [8])
        self.assertEqual(picks["association"], self.pool[:7] + [9])

    def test_query_terms_cannot_count_as_associations(self):
        for q in ("orchid tickets", "venue"):
            picks = self.rule.select(q, self.pool)
            self.assertEqual(picks["association"], picks["global"])

    def test_short_and_duplicate_pools(self):
        for n in range(9):
            self.assertEqual(self.rule.select("tickets", self.pool[:n])["association"], self.pool[:n])
        with self.assertRaises(ValueError):
            self.rule.select("tickets", self.pool + [9])

    def test_neighbors_stay_in_session_and_respect_capacity(self):
        lookup = adjacent({f"session_{i}": [{"dia_id": i * 3 + j} for j in range(3)]
                           for i in range(40)})
        self.assertEqual(widen([2, 0], lookup), [2, 0, 1])
        seeds = list(range(1, 120, 3))
        pool = widen(seeds, lookup)
        self.assertEqual(pool[:40], seeds)
        self.assertEqual(len(set(pool)), 80)
        self.assertEqual(pool[-2:], [57, 59])

    def test_opportunity_respects_budget_and_sessions(self):
        lengths = dict.fromkeys(self.pool, 3)

        def gap(*refs):
            return opportunity(set(refs), self.pool, lengths, self.sessions)

        self.assertEqual(gap(1, 7), "complete")
        self.assertEqual(gap(1, 8), "other_in_pool")
        self.assertEqual(gap(1, 9), "one_swap")
        self.assertEqual(gap(7, 9), "other_in_pool")
        self.assertEqual(gap(1, 12), "outside_pool")
        lengths[9] += 1
        self.assertEqual(gap(1, 9), "other_in_pool")


if __name__ == "__main__":
    unittest.main()
