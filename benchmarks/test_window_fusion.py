import unittest

from window_fusion import HASHES, WEEK, choose, tune
from window_histories import answer, corpus, fingerprint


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
