import unittest

from inferred_day import predict, prefer, preserve_sessions


class DayInferenceTests(unittest.TestCase):
    def test_vote_can_disagree_with_best_hit_without_triggering_guard(self):
        predictions, confident = predict([1, 2, 3, 3, 3], [2., 6., 5., 5., 5.], [True] * 5)
        self.assertEqual(predictions, {"first": 1, "strong": 2, "vote": 3})
        self.assertFalse(confident)

    def test_only_three_eligible_turns_contribute_and_ties_are_stable(self):
        days = [2, 3, 1, 2, 2, 2, 2]
        choices, confident = predict(days, [4., 7., 100., 4., 4., 4., 4.],
                                     [True, True, False, True, True, True, True])
        self.assertEqual(choices["vote"], 2)
        self.assertFalse(confident)

    def test_empty_lexical_evidence_falls_back_without_confidence(self):
        pred, confident = predict([4, 8], [], [])
        self.assertEqual(set(pred.values()), {4})
        self.assertFalse(confident)

    def test_session_veto_separates_loss_from_multiple_replacements(self):
        rows = [dict(rid=i, metadata={"session_id": "a" if i != 0 else "b"}) for i in range(6)]
        original = rows[:4]
        self.assertEqual(preserve_sessions(original, rows[1:5]), original)
        changed = original[:2] + rows[4:]
        self.assertEqual(preserve_sessions(original, changed), changed)
        self.assertEqual(preserve_sessions(original, changed, single=True), original)

    def test_soft_preference_only_promotes_a_fitting_admitted_turn(self):
        rows = [dict(rid=i) for i in range(11)]
        lengths = [5] * 9 + [6, 2]
        out = prefer(rows, lengths, [1.] * 11, [True] * 10 + [False], [0] * 8 + [2] * 3, 2)
        self.assertEqual(out[:3], rows[:3])
        self.assertIn(rows[8], out)
        self.assertNotIn(rows[9], out)
        self.assertNotIn(rows[10], out)
