import unittest

from coverage_replay import classify, replace_one


class CoverageTests(unittest.TestCase):
    def test_partition(self):
        meta = {i: {"session_id": i // 2} for i in range(12)}
        costs = dict.fromkeys(meta, 5)
        pool = list(range(10))

        def check(refs):
            return classify(pool, pool[:8], set(refs), costs, meta)

        self.assertEqual(check([2]), "complete")
        self.assertEqual(check([10]), "session")
        self.assertEqual(check([3, 4, 5, 6, 7, 8]), "prefix")
        self.assertEqual(check([8]), "selection")
        costs[8] = 6
        self.assertEqual(check([8]), "budget")
        costs[8] = 257
        self.assertEqual(check([8]), "long")
        pool.pop()
        self.assertEqual(check([9]), "turn")

    def test_complement_respects_prefix_allowance_and_admission(self):
        scores = [1.] * 8 + [0.2, 0.9, 2.]
        allowed = [True] * 10 + [False]
        costs = [5] * 9 + [6, 2]
        features = [{"x"}] * 8 + [{"y"}, {"z"}, {"z"}]
        out = replace_one(list(range(8)), scores, allowed, costs, features)
        self.assertEqual(out, [0, 1, 2, 8, 4, 5, 6, 7])
        features[8] = {"x"}
        self.assertEqual(replace_one(list(range(8)), scores, allowed, costs, features), list(range(8)))
