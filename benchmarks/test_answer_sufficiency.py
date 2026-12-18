"""Offline tests for blinded turn review and annotation integrity."""

import json
import unittest

from answer_sufficiency import blind, literal, opaque, serialize, verified_labels, winner


class Encoder:
    @staticmethod
    def encode_ordinary(text):
        return list(text)

    @staticmethod
    def decode(tokens):
        return "".join(tokens)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.q = dict(
            question_id="secret-id", question="Which room?", question_date="Tuesday",
            answer="Room 4", haystack_dates=["Monday"],
            haystack_sessions=[[{"content": "Room 4", "role": "user", "has_answer": True},
                                {"content": "x" * 300, "role": "assistant"}]],
        )

    def test_same_turn_reviewed_once(self):
        sheet, pairs = blind([(self.q, (0, 0), (0, 0))], Encoder())
        self.assertEqual(len(sheet), 1)
        self.assertEqual(pairs, [(1, 1)])
        self.assertTrue(literal(sheet[1]))

    def test_no_condition_or_annotation_in_worksheet(self):
        a, b = (0, 0), (0, 1)
        sheet, pairs = blind([(self.q, a, b)], Encoder())
        reverse, reversed_pairs = blind([(self.q, b, a)], Encoder())
        self.assertEqual(serialize(sheet), serialize(reverse))
        self.assertEqual(pairs[0][::-1], reversed_pairs[0])
        self.assertEqual(len(sheet[pairs[0][1]]["text"]), 256)
        for line in serialize(sheet).splitlines():
            self.assertEqual(set(json.loads(line)), {
                "question", "asked", "reference", "date", "role", "clipped", "text", "n",
            })

    def test_refuse_stale_missing_or_unknown_labels(self):
        sheet, _ = blind([(self.q, (0, 0), (0, 1))], Encoder())
        prefix = "worksheet-sha256 " + opaque(serialize(sheet)) + "\n"
        self.assertEqual(verified_labels(sheet, prefix + "partial full")[2], "full")
        for body in ("full", "full invalid", "partial absent full"):
            with self.assertRaises(ValueError):
                verified_labels(sheet, prefix + body)
        sheet[1]["date"] = "Friday"
        with self.assertRaisesRegex(ValueError, "changed"):
            verified_labels(sheet, prefix + "partial full")

    def test_score_ties_preserve_engine_order(self):
        row = {"hits": [[2, 0, .3], [1, 1, .2]], "scores": [1., 1.]}
        self.assertEqual(winner(row), (2, 0))
