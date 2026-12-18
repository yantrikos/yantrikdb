"""Run with python -m unittest discover -s benchmarks -p test_speaker_evidence.py."""

import unittest

from speaker_evidence import choose, cue, evaluate


class SpeakerTests(unittest.TestCase):
    def test_neutral_questions_preserve_order(self):
        roles = ["user", "assistant"] * 8
        self.assertIsNone(cue("Which venue did we book?"))
        self.assertEqual(choose("Which venue did we book?", roles, "cue"), list(range(8)))

    def test_speaker_is_a_soft_bonus_and_an_explicit_request_takes_priority(self):
        query = "Which venue did you suggest for my event?"
        self.assertEqual(cue(query), "assistant")
        roles = ["user"] * 8 + ["assistant"] * 8
        self.assertIn(8, choose(query, roles, "cue"))
        self.assertNotIn(8, choose("Which venue did I pick?", roles, "cue"))
        self.assertNotIn(13, choose(query, roles, "cue"))
        self.assertEqual(choose(query, [None] * 16, "cue"), list(range(8)))

    def test_result_shown_only_when_it_fits(self):
        class Encoder:
            def encode_ordinary(self, text):
                return text

        turns = [{"role": "assistant", "content": "a"} for _ in range(8)]
        turns.append({"role": "user", "content": "b" * 100, "has_answer": True})
        q = dict(question_id="fixture", question_type="fixture", question="What did I decide?",
                 haystack_session_ids=["s"], haystack_sessions=[turns],
                 answer_session_ids=["s"])
        results = evaluate(q, [(0, j) for j in range(9)],
                           {"engine": range(9)}, Encoder())["outcomes"]
        self.assertTrue(results["engine/cue"]["complete"])
        self.assertFalse(results["engine/cue"]["matched"])
        self.assertFalse(results["engine/base"]["complete"])


if __name__ == "__main__":
    unittest.main()
