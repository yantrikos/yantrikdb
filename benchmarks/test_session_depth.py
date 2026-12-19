import unittest

from session_depth import diagnose, expand


def row(rid, session, position, who):
    return dict(rid=rid, created_at=1000, metadata=dict(
        session_id=session, turn_index=position, speaker=who))


class SessionDepthTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row("a", "first", 0, "Sam"), row("b", "first", 1, "Maya"),
                     row("c", "first", 7, "Sam"), row("d", "other", 1, "Maya")]

    def test_same_timestamp_does_not_join_unrelated_sessions(self):
        base = self.rows[:1]
        self.assertEqual(expand(base, [1000], lambda _: self.rows), self.rows[:2])
        self.assertEqual(expand(base, [1000], lambda _: self.rows, fill=True), self.rows[:3])

    def test_diagnostics_separate_session_and_turn_gaps(self):
        meta = {r["rid"]: r["metadata"] for r in self.rows}
        positions = {(m["session_id"], m["turn_index"]): i for i, m in meta.items()}
        for expected, rid in zip(("in_base", "reachable", "beyond_neighbor", "missing_session"),
                                 "abcd"):
            self.assertEqual(diagnose(self.rows[:1], {"a", rid}, meta, positions), expected)

    def test_pool_cap_and_order(self):
        rows = [row(i, "one", i, str(i % 2)) for i in range(110)]
        base = rows[1::3]
        result = expand(base, [1000], lambda _: rows, fill=True)
        self.assertEqual(result[:len(base)], base)
        self.assertEqual(len(result), 80)
        self.assertEqual(len({r["rid"] for r in result}), 80)
