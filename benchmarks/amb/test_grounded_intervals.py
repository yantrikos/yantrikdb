import unittest
from datetime import date

from grounded_intervals import Memory, quantity, resolve, user_memories
from grounded_intervals_score import check_sources, conflicting_copy, measure, reference, remove_endpoint

QUERY = "How many days between the harbor inspection and the lighthouse reopening?"
HISTORY = """## Memory 1
[Turn 5] User: The harbor inspection was on February 28, 2024.
## Memory 2
[Turn 8] Assistant: Expect the lighthouse reopening on February 29, 2024.
## Memory 3
[Turn 8] (cont.) The lighthouse reopening was on April 1, 2024.
## Memory 4
[Turn 9] User: We held the lighthouse reopening on March 1, 2024.
"""


class GroundedTests(unittest.TestCase):
    def setUp(self):
        self.messages = user_memories(HISTORY)

    def test_only_labelled_user_sources_and_exact_offsets(self):
        self.assertEqual([m.number for m in self.messages], [1, 4])
        result = resolve(QUERY, self.messages)
        self.assertEqual(result.days, 2)
        self.assertEqual(result.right.turn, 9)
        check_sources(result, self.messages)
        self.assertEqual(result.complete("2 days"), "2 days (2024-02-28 to 2024-03-01)")
        with self.assertRaises(ValueError):
            check_sources(result, user_memories(HISTORY.replace("March 1", "March 2")))

    def test_mixed_speaker_block_does_not_borrow_a_user_label(self):
        history = """## Memory 1
[Turn 1] User: The harbor inspection was on February 28, 2024.
[Turn 2] Assistant: The lighthouse reopening was March 1, 2024.
[Turn 3] (cont.) The lighthouse reopening was March 2, 2024.
"""
        self.assertIsNone(resolve(QUERY, user_memories(history)))
        history += "[Turn 4] User: The lighthouse reopening was March 3, 2024."
        rows = user_memories(history)
        self.assertEqual([m.turn for m in rows], [1, 4])
        result = resolve(QUERY, rows)
        self.assertEqual(result.right.turn, 4)
        self.assertEqual(result.days, 4)
        check_sources(result, rows)
        block = history.split("\n", 1)[1]
        self.assertEqual(block[result.right.start:result.right.end], "March 3, 2024")
        with self.assertRaises(ValueError):
            check_sources(result, rows[:1])

    def test_missing_support_never_uses_suggestion(self):
        self.assertIsNone(resolve(QUERY, self.messages[:1]))
        self.assertIsNone(remove_endpoint(QUERY, self.messages, date(2024, 2, 28)))

    def test_conflicts_ranges_and_uncertainty(self):
        other = Memory(7, 20, "The harbor inspection was March 5, 2024.")
        self.assertIsNone(resolve(QUERY, self.messages + [other]))
        for phrase in ("maybe February 27", "February 28-29", "February 28 or March 1"):
            changed = HISTORY.replace("February 28", phrase)
            self.assertIsNone(resolve(QUERY, user_memories(changed), default_year=2024))

    def test_equally_good_different_date_blocks_the_addition(self):
        result = resolve(QUERY, self.messages)
        for citation in (result.left, result.right):
            noisy = conflicting_copy(self.messages, citation)
            self.assertIsNone(resolve(QUERY, noisy))

    def test_direction_and_units(self):
        for q in (QUERY.replace("days", "business days"), QUERY.replace("days", "days inclusive"),
                  "How many days after the lighthouse reopening did I hold the harbor inspection?"):
            self.assertIsNone(resolve(q, self.messages))
        self.assertEqual(quantity("2 weeks."), 14)

    def test_year_inference_requires_explicit_benchmark_option(self):
        rows = user_memories(HISTORY.replace(", 2024", ""))
        self.assertIsNone(resolve(QUERY, rows))
        self.assertTrue(resolve(QUERY, rows, default_year=2024).left.assumed_year)

    def test_does_not_rewrite_other_answers(self):
        interval = resolve(QUERY, self.messages)
        for text in ("3 days", "2 days from Feb 28 to March 1", "I don't know", "about 2 days"):
            self.assertEqual(interval.complete(text), text)

    def test_measures_new_wrong_pair_even_if_duration_matches(self):
        result = resolve(QUERY, self.messages)
        group, ref = reference("2 days from March 1 to March 3")
        self.assertEqual(group, "eligible")
        change = measure("2 days", result.complete("2 days"), result.dates, ref)
        self.assertTrue(change["wrong_added"])
        self.assertFalse(change["gained"])
        self.assertEqual(reference("3 days from March 1 to March 3")[0], "no_exact_duration")
        self.assertEqual(reference("2 days")[0], "no_clear_pair")


if __name__ == "__main__":
    unittest.main()
