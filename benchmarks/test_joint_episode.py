import itertools
import random
import unittest

from joint_episode import best_suffix


class JointTests(unittest.TestCase):
    def test_against_exhaustive_reference(self):
        rng = random.Random(731)
        for _ in range(120):
            n = rng.randint(8, 14)
            scores = [rng.randint(-5, 30) for _ in range(n)]
            allowed = [rng.choice([True, False]) for _ in range(n)]
            lengths = [rng.randint(0, 300) for _ in range(n)]
            for p in (1, 3):
                result = best_suffix(scores, allowed, lengths, p)
                budget = sum(min(256, v) for v in lengths[p:8])
                options = [i for i in range(p, n) if i < 8 or (allowed[i] and lengths[i] <= 256)]
                best = max(sum(scores[i] for i in subset)
                           for subset in itertools.combinations(options, 8 - p)
                           if sum(min(lengths[i], 256) for i in subset) <= budget)
                self.assertEqual(result[:p], tuple(range(p)))
                self.assertEqual(len(result), len(set(result)))
                self.assertEqual(len(result), 8)
                self.assertEqual(sum(scores[i] for i in result[p:]), best)
                self.assertTrue(set(result[p:]) <= set(options))
                self.assertLessEqual(sum(lengths[i] for i in result), sum(lengths[:8]))

    def test_two_replacements_can_share_credit(self):
        scores = [10] * 6 + [5, 4, 3, 20]
        result = best_suffix(scores, [True] * 10, [10] * 8 + [2, 18], 3)
        self.assertEqual(result, (0, 1, 2, 3, 4, 5, 8, 9))

    def test_missing_and_overlong_turns(self):
        self.assertEqual(best_suffix([], [], [], 3), ())
        self.assertEqual(best_suffix([1] * 8 + [20], [True] * 9, [300] * 9, 3), tuple(range(8)))
        with self.assertRaises(ValueError):
            best_suffix([1, 2], [True], [10], 3)
