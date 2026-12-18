"""Regression checks for bounded second-turn selection and paired evidence."""

import unittest

from answer_sufficiency import opaque, serialize
from complement import choose, ordered
from complement_prefix import promote
from complement_review import score


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.head = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (2, 0)]
        self.q = "How many days between the workshop and the launch?"
        self.text = dict.fromkeys(self.head, "The workshop took place in June.")
        self.text[0, 3] = "The launch was in July."

    def test_methods_consider_only_their_designated_signal(self):
        result = choose(self.q, self.head, self.text)
        self.assertEqual(result["baseline"], self.head[:2])
        self.assertEqual(result["conditional"], [(0, 0), (1, 0)])
        self.assertEqual(result["complement"], [(0, 0), (0, 3)])

    def test_filtered_question_keeps_original(self):
        result = choose("Where is the launch?", self.head, self.text)
        self.assertEqual(result["different"][1], (1, 0))
        for arm in ("conditional", "complement"):
            self.assertEqual(result[arm], result["baseline"])

    def test_no_missing_word_and_score_ties_preserve_rank(self):
        self.text[0, 1] = self.text[0, 3]
        self.assertEqual(choose(self.q, self.head, self.text)["complement"], self.head[:2])
        self.assertEqual(ordered({"scores": [1.] * len(self.head)}, self.head), self.head)
        for scores in ([], [float("nan")] * len(self.head)):
            with self.assertRaises(ValueError):
                ordered({"scores": scores}, self.head)

    def test_no_new_positions_in_short_or_empty_search(self):
        for n in (0, 1, 2):
            for hits in choose(self.q, self.head[:n], self.text).values():
                self.assertEqual(hits, self.head[:n])

    def test_no_use_of_ninth_or_unknown_session(self):
        base = [(0, i) for i in range(8)] + [(1, 0)]
        self.assertEqual(promote(self.q, base), base)
        self.assertEqual(choose(self.q, base, dict.fromkeys(base, ""))["different"], base[:2])
        unknown = [self.head[0], (None, 0)] + self.head[2:]
        self.assertEqual(promote(self.q, unknown, slot=4), unknown)
        self.assertEqual(promote(self.q, [(None, 1)] + self.head), [(None, 1)] + self.head)

    def test_first_three_and_full_set_preserved(self):
        head = self.head
        for i in range(1, len(head)):
            sample = [(0 if j != i else 1, j) for j in range(len(head))]
            early = promote(self.q, sample)
            late = promote(self.q, sample, slot=4)
            self.assertEqual(early[:2], choose(self.q, sample, dict.fromkeys(sample, ""))["conditional"])
            self.assertEqual(late[:3], sample[:3])
            self.assertEqual(set(late), set(sample))
            for k in range(4, len(head) + 1):
                self.assertEqual(set(early[:k]), set(late[:k]))
        self.assertEqual(promote(self.q, head, slot=4), head[:3] + [head[4], head[3], head[5]])
        with self.assertRaises(ValueError):
            promote(self.q, head, slot=1)

    def test_review_rejects_stale_or_invalid_judgments(self):
        sheet = {1: {"text": "a"}}
        header = "worksheet-sha256 " + opaque(serialize(sheet)) + "\n"
        for text in ("wrong\nfull useful", header, header + "full unknown"):
            with self.assertRaises(ValueError):
                score(sheet, [(1, 1)], text)
