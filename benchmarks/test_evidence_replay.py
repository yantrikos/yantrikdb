import unittest

from evidence_replay import _replace_copies, _same_turn, exchange


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(rid=i, text=f"Jo: Item {i}", created_at=1., namespace="test",
                          metadata=dict(session_id="a", turn_index=i, speaker="Jo"))
                     for i in range(10)]

    def test_distinct_sources_and_repeated_statements(self):
        row = self.rows[0]
        copy = dict(row, rid=99)
        self.assertTrue(_same_turn(copy, row))
        for key, value in (("text", "New"), ("source", "archive"), ("created_at", 2.),
                           ("metadata", {}), ("metadata", dict(row["metadata"], turn_index=1))):
            self.assertFalse(_same_turn(dict(copy, **{key: value}), row))

    def test_extra_copy_can_only_yield_to_a_fitting_distinct_hit(self):
        rows = self.rows
        rows[5] = dict(rows[0], rid=5)
        out = _replace_copies(rows, rows[:8], list(range(10)), [True] * 10, [5] * 9 + [6])
        self.assertEqual(out[5], rows[8])
        self.assertEqual(out[:5], rows[:5])
        self.assertEqual(out[6:], rows[6:8])

    def test_overlap_only_penalizes_the_same_author(self):
        rows = self.rows
        costs = dict.fromkeys(range(10), 5)
        terms = [set() for _ in rows]
        terms[0] = terms[5] = {"a", "b"}
        authors = ["Jo"] * 10
        chosen = rows[:8]
        args = rows, chosen, costs, [1.] * 10, [True] * 10, terms, authors
        self.assertEqual(exchange(*args)[5], rows[8])
        authors[5] = "Sam"
        self.assertEqual(exchange(*args), chosen)
