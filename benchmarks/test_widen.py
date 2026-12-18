"""Regression checks for session scope, protected positions and evidence accounting."""

import unittest

from widen_rank import inputs
from widen_reply import pair
from widen_score import assess, evaluate
from widen_select import pools, select


class WidenTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "hits": [[i, 0, 1.0] for i in range(16)],
            "scoped": [[[0, 0], [0, 1], [0, 2]], [[1, 0], [1, 1], [1, 2]]],
        }

    def test_round_robin_and_protected_slots(self):
        pool, fresh = pools(self.row)
        self.assertEqual(fresh, [(0, 1), (1, 1), (0, 2), (1, 2)])
        scores = {p: 0 for p in pool + fresh}
        scores[0, 2] = scores[15, 0] = 1
        arms = select(pool, fresh, scores)
        self.assertEqual(arms["scoped"], pool[:6] + [(0, 2), (6, 0)])
        self.assertEqual(arms["matched"], pool[:8])
        self.assertEqual(arms["deeper"], pool[:6] + [(15, 0), (6, 0)])

    def test_repeated_session_and_short_pool(self):
        row = {"hits": [[0, i, 1.] for i in range(3)], "scoped": [[[0, 0]]]}
        pool, fresh = pools(row)
        self.assertEqual(fresh, [])
        self.assertTrue(all(p == pool for p in select(pool, fresh, dict.fromkeys(pool, 0)).values()))

    def test_refuse_unexpected_session_or_duplicate(self):
        self.row["scoped"][0].append([1, 1])
        with self.assertRaises(ValueError):
            pools(self.row)
        self.row["hits"].append(self.row["hits"][0])
        with self.assertRaises(ValueError):
            pools(self.row)

    def test_clipping_cannot_count_as_full_evidence(self):
        positions = [(0, 0), (1, 0)]
        lengths = dict(zip(positions, [2, 3]))
        args = (positions, lengths, set(positions), ["a", "b"], {"a", "b"})
        self.assertEqual(assess(*args, 4), (False, True, 4))
        self.assertEqual(assess(*args, 5), (True, True, 5))
        lengths[1, 0] = 257
        self.assertEqual(assess(*args, 2048), (False, True, 258))

    def test_no_support_labels_at_search_and_no_future_hits_at_scoring(self):
        q = dict(
            question_id="one", question="query", question_type="test",
            haystack_dates=["2026/06/02 (Tue) 09:00"],
            question_date="2026/06/01 (Mon) 09:00",
            haystack_sessions=[[{"content": "text", "has_answer": True}]],
            haystack_session_ids=["a"], answer_session_ids=["a"],
        )
        record, = inputs([q])
        self.assertNotIn("answer_session_ids", record)
        self.assertEqual(record["haystack_sessions"], [[{"content": "text"}]])
        with self.assertRaisesRegex(ValueError, "future"):
            evaluate(q, {"picks": {"baseline": [[0, 0]]}}, None)


class ReplyTests(unittest.TestCase):
    class Encoder:
        def encode_ordinary(self, text):
            return text.split()

    def setUp(self):
        self.turns = [[{"role": "assistant", "content": "Which room?"},
                       {"role": "user", "content": "Room 204."}]]
        self.head = [(i, 0) for i in range(8)]
        self.candidates = set(self.head + [(0, 1)])

    def pick(self, query="Where is the meeting?", guard=True):
        return pair(query, self.turns, self.candidates, self.head, self.Encoder(), guard=guard)

    def test_adjacent_answer_and_history_veto(self):
        self.assertEqual(self.pick(), self.head[:7] + [(0, 1)])
        self.assertEqual(self.pick("Where was it before the move?"), self.head)
        self.assertEqual(self.pick("Where was it before the move?", False)[-1], (0, 1))

    def test_no_reintroduction_or_duplication(self):
        self.candidates.remove((0, 1))
        self.assertEqual(self.pick(), self.head)
        self.candidates.add((0, 1))
        self.head[5] = (0, 1)
        self.assertEqual(self.pick(), self.head)

    def test_declines_question_long_message_or_wrong_role(self):
        for role, text in [("assistant", "Room 204."), ("user", "Room 204?"),
                           ("user", "word " * 65)]:
            self.turns[0][1] = dict(role=role, content=text)
            self.assertEqual(self.pick(), self.head)
