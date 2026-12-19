import unittest

from conversation_chain import compare, fill, follow_up, prompts, record
from collections import Counter, defaultdict


def turn(rid, text, session, speaker="Maya"):
    return dict(rid=rid, text=f"{speaker}: {text}",
                metadata=dict(speaker=speaker, session_id=session, turn_index=rid))


class ConversationChainTests(unittest.TestCase):
    def test_bridge_uses_only_repeated_details_and_remaining_query_terms(self):
        rows = [turn(0, "Booked river pavilion exhibit. Silver arch.", "a"),
                turn(1, "river pavilion", "b"), turn(2, "river silver", "c")]
        self.assertEqual(prompts("Which exhibit did Maya book downtown?", rows, 0), {
            "topic": "exhibit book downtown",
            "expand": "exhibit book downtown pavilion Silver river",
            "remaining": "downtown",
        })

    def test_no_distinctive_term_uses_original_topic(self):
        rows = [turn(0, "Booked the exhibit.", "a")]
        self.assertEqual(set(prompts("Which exhibit did Maya book?", rows, 0).values()),
                         {"exhibit book"})
        self.assertEqual(prompts("Who was Maya?", rows, 0), {})

    def test_fill_skips_oversize_and_keeps_original_order(self):
        lengths = [40, 20, 500, 30, 10]
        self.assertEqual(fill([1, 0], [2, 1, 3, 4], lengths, 3, 75), [1, 0, 4])
        self.assertEqual(fill([1, 0], [3, 4], lengths, 2, 300), [1, 0])

    def test_follow_up_excludes_anchor_session_and_duplicates(self):
        rows = [turn(0, "Exhibit", "a"), turn(1, "Exhibit", "a")]
        hits = [turn(2, "Exhibit", "a"), rows[1], turn(3, "Exhibit", "b")]
        available, picked, page = follow_up("Maya exhibit", rows, [0], 0, hits + hits,
                                            [5., 4.], [True, True], [280, 20, 10, 50])
        self.assertEqual(available, {0, 1, 3})
        self.assertEqual(picked, [0])
        self.assertEqual(page, [0, 3])

    def test_no_visible_match_never_queries(self):
        rows = [turn(0, "packing", "a"), turn(1, "walking", "b")]
        costs = {r["text"]: 90 for r in rows}
        out, anchor = compare("Maya exhibit", rows, costs, [90, 90], self.fail)
        self.assertIsNone(anchor)
        self.assertTrue(all(result == out["adaptive"] for result in out.values()))

    def test_pool_recovery_is_separate_from_visible_recovery(self):
        totals = defaultdict(lambda: defaultdict(Counter))
        before = ({0}, [0], [0], False, False)
        out = dict(adaptive=before, existing=before, topic=before,
                   expand=({0, 1}, [0], [0, 1], True, True))
        record(totals, out, 0, {0, 1}, [0, 1], [300, 50])
        result = totals["days"]["expand"]
        self.assertEqual([result[k] for k in ("pool", "complete", "page", "new_page",
                                              "distant_pool", "distant_shown")], [1, 0, 1, 1, 1, 0])
