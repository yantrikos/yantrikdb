import unittest

from window_fusion import HASHES, WEEK, choose, tune
from window_fusion_score import TAGS, paired
from window_histories import answer, corpus, fingerprint
from window_transfer import recent


def hit(i, score):
    return {"rid": i, "text": "match", "scores": {"similarity": score}}


class TestFusion(unittest.TestCase):
    def test_weak_full_week_expands_and_deduplicates(self):
        calls = []

        def search(bounds, k):
            calls.append((bounds, k))
            return (
                [hit(i, 0.2) for i in range(8)]
                if bounds
                else [hit(8, 0.9), hit(1, 0.2)]
            )

        hits, n, _ = choose("gate", search, "match", 0.7)
        self.assertEqual(calls, [(WEEK, 8), (None, 8)])
        self.assertEqual(n, 2)
        self.assertEqual([h["rid"] for h in hits], [8, 1, 0, 2, 3, 4, 5, 6])

    def test_strong_hit_and_threshold_boundary(self):
        def search(bounds, k):
            self.assertEqual(bounds, WEEK)
            return [hit(4, 1.0)]

        hits, n, best = choose("gate", search, "match", 1.0)
        self.assertEqual((hits[0]["rid"], n, best), (4, 1, 1.0))

    def test_threshold_guards_both_metrics(self):
        win = {"exact": True, "complete": True}
        for metric in win:
            rows = [{"gate": dict(win, **{metric: False}), "fusion": win, "best": 0.55}]
            self.assertEqual(tune(rows), 2.0)
            rows.append({"gate": win, "fusion": win, "best": 0.8})
            self.assertEqual(tune(rows), 0.6)

    def test_latest_answer_can_be_correct_without_latest_evidence(self):
        rows = [
            (30, "For Maple House, our venue is Lima."),
            (6, "For Maple House, our venue is Paris."),
            (1, "For Maple House, our venue is Lima."),
        ]
        q = {"projects": ["Maple House"], "field": "venue", "first": False}
        self.assertEqual(answer(rows, [0], q), ["Lima"])
        self.assertEqual(answer(rows, [1, 0], q), ["Paris"])
        self.assertEqual(answer(rows, [2, 0, 1], q), ["Lima"])

    def test_sign_test_counts_histories_not_queries(self):
        rows = [
            {"seed": s, "a": {"exact": a}, "b": {"exact": not a}}
            for s, a in [(1, True), (1, False), (2, True), (2, True), (3, True)]
        ]
        self.assertEqual(paired(rows, "a", "b", "exact"), (4, 1, 2, 0, 0.5))

    def test_recent_replacements(self):
        samples = recent()
        self.assertEqual(fingerprint(samples), TAGS["recent"])
        for sample in samples:
            for q in sample["queries"]:
                if q["group"] == "change":
                    (i,) = q["gold"]
                    self.assertEqual(int(sample["rows"][i][0]), 1)
                    self.assertEqual(int(sample["rows"][i - 1][0]), 6)

    def test_frozen_inputs_and_reader(self):
        for split, tag in HASHES.items():
            self.assertEqual(fingerprint(corpus(split)), tag)
        for sample in corpus("dev"):
            rows = sample["rows"]
            self.assertEqual(len(rows), 224)
            for q in sample["queries"]:
                self.assertEqual(answer(rows, list(range(len(rows))), q), q["values"])
                self.assertNotEqual(answer(rows, [], q), q["values"])
                self.assertEqual(answer(rows, q["gold"], q), q["values"])


if __name__ == "__main__":
    unittest.main()
