import unittest

from topic_probe import cue, merge


class TopicProbeTests(unittest.TestCase):
    def test_strip_only_whole_names_and_keep_order(self):
        query = "What did Jo and Sam Lee say about Jordan's bicycle?"
        self.assertEqual(cue(query, ["Jo", "Sam Lee"]), "say Jordan bicycle")
        self.assertEqual(cue(query, ["Jo", "Sam Lee"], keep_names=True),
                         "Jo Sam Lee say Jordan bicycle")

    def test_no_topic_no_probe(self):
        for keep in (True, False):
            self.assertFalse(cue("When did Sam?", ["Sam"], keep_names=keep))

    def test_merge_preserves_initial_rows_and_limits_pool(self):
        base = [dict(rid=i) for i in range(52)]
        hits = [dict(rid=i, score=5) for i in range(44, 84)]
        result = merge(base, hits)
        self.assertEqual(result[:52], base)
        self.assertEqual([r["rid"] for r in result], list(range(80)))
