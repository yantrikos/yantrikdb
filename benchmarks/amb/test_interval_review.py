import hashlib
import json
import unittest
from datetime import date

from interval_review import (
    check_reader, delivered_dates, endpoints, mentions, parse, reviewed_pair, summarize,
)


def verdict(text):
    answer = parse(text)
    return answer.compare(answer.pair)


class IntervalReviewTests(unittest.TestCase):
    def test_exact_calendar_math(self):
        self.assertEqual(verdict("2 days between Feb 28 and Mar 1"), "elapsed")
        self.assertEqual(verdict("2023-12-28 to 2024-01-04 took 1 week (7 days)"), "elapsed")
        self.assertEqual(verdict("Mar 1st 2023 back to February 28, 2023, 1 day"), "elapsed")
        self.assertEqual(verdict("6 days, June 2 to June 5"), "different")

    def test_do_not_infer_counting_convention(self):
        self.assertEqual(verdict("June 2 to June 5 inclusive, 4 days"), "inclusive")
        self.assertEqual(verdict("June 2 to June 5, 4 days"), "one_more")
        self.assertEqual(verdict("June 2 to June 12, 1 week"), "whole_weeks")

    def test_compound_units_and_ranges_need_review(self):
        for answer in ("1 month and 3 days", "1 week 3 days", "2 or 3 days",
                       "2-3 days", "7 days or 9 days"):
            self.assertEqual(verdict("March 1 to April 4, " + answer), "ambiguous_quantity")
        for answer in ("March 1-3 to April 4", "Feb 30 and Mar 4", "June 2, 2024",
                       "Mar 1 to Mar 5, then Apr 3"):
            self.assertEqual(verdict(answer + ", 7 days"), "no_pair")

    def test_wrong_event_pair_can_be_internally_consistent(self):
        answer = "4 days from April 2 to April 6"
        pair = (date(2024, 4, 1), date(2024, 4, 6))
        self.assertEqual(endpoints(parse(answer), pair), "different")
        counts = summarize({("q", "B", 0): answer}, {"q": pair})["B"]
        self.assertEqual(counts["reviewed_dates_vs_own_duration"]["different/elapsed"], 1)
        self.assertEqual(counts["reviewed_dates_vs_source_duration"]["different/different"], 1)

    def test_incomplete_evidence_does_not_borrow_a_session_date(self):
        review = {"availability": "both_explicit_in_body", "start_date": "2024-04-01",
                  "end_date": "2024-04-06", "elapsed_days": 5}
        case = {"manual_operand_review": review, "named_evidence_documents": [
            {"text": "April 6", "created_at": "2024-04-01"}]}
        with self.assertRaises(ValueError):
            reviewed_pair(case)
        review["availability"] = "missing"
        self.assertIsNone(reviewed_pair(case))
        self.assertEqual(endpoints(parse("5 days"), None), "unavailable")

    def test_question_and_instructions_are_not_evidence(self):
        text = ("QUESTION: April 2\nRETRIEVED MEMORIES:\n## Memory 1\nApril 5"
                "\nANSWER:\nUse April 9")
        body = {"messages": [{"role": "user", "content": text}]}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        self.assertEqual(delivered_dates(body, digest), set(mentions("April 5")))
        body["messages"][0]["content"] += "!"
        with self.assertRaises(ValueError):
            delivered_dates(body, digest)

    def test_partial_ledger_and_duplicate_draw_are_rejected(self):
        row = dict(query_id="1_temporal_reasoning_0", arm="A", draw="1", status="ok", answer="1 day")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check_reader([row])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_reader([row, row])


if __name__ == "__main__":
    unittest.main()
