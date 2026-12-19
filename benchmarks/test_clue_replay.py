import unittest

from clue_replay import clues, interleave, admissions


class ClueTests(unittest.TestCase):
    def test_two_clauses_remove_speakers_before_splitting(self):
        self.assertEqual(clues("When did Ava and Li visit Rome and leave Paris?",
                               ["Li", "Ava"], False), ["visit Rome", "leave Paris"])
        self.assertEqual(clues("Where did Jo and Jordan go?", ["Jo", "Jordan"], True), ["go"])
        self.assertEqual(clues("When did Sam Lee?", ["Sam Lee"], True), [])

    def test_no_duplicate_calls_and_no_unrequested_phrase_split(self):
        self.assertEqual(clues("Paris and paris", [], True), ["Paris"])
        self.assertEqual(clues("blue mountain", [], False), ["blue mountain"])
        self.assertEqual(clues("blue mountain", [], True), ["blue", "mountain"])

    def test_interleaving_preserves_original_rows(self):
        base = [{"rid": i} for i in range(40)]
        a = [{"rid": i, "score": 1} for i in range(39, 79)]
        b = [{"rid": i} for i in range(90, 130)]
        rows, ranks = interleave(base, [a, b])
        self.assertEqual(rows[:40], base)
        self.assertEqual([r["rid"] for r in rows[40:44]], [90, 40, 91, 41])
        self.assertEqual(len(rows), 80)
        self.assertEqual(ranks[39], 0)

    def test_admissions_require_named_author_first_person_and_statement(self):
        rows = [dict(rid=i, metadata={"speaker": author}, text=t) for i, (author, t) in enumerate([
            ("Jo", "Jo: I ran."), ("Sam", "Sam: I ran."), ("Jo", "Jo: Did I run?"),
            ("Jo", "Jo: He ran."), ("Jo", "Jo: I left.")])]
        self.assertEqual(admissions("Which sports did Jo play?", rows, {0: 4, 1: 1, 2: 0, 3: 0, 4: 5}), {0})
        self.assertEqual(admissions("Which sports?", rows, {0: 0}), set())
