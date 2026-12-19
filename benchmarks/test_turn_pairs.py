import time
import unittest

from yantrikdb import YantrikDB

from turn_pairs import eligible, extend, paired


def turn(session, n, name):
    return {"metadata": dict(session_id=session, turn_index=n, speaker=name)}


class PairTests(unittest.TestCase):
    def test_no_guesses_across_gaps_sessions_or_ambiguous_positions(self):
        rows = [turn("a", 0, "Sam"), turn("a", 1, "Maya"), turn("b", 2, "Sam"),
                turn("b", 4, "Maya"), turn("b", 5, "Maya"), turn("a", 3, "Sam")]
        self.assertEqual(paired(rows), {(0, 1): 1, (1, -1): 0})
        rows.append(turn("a", 1, "Maya"))
        self.assertEqual(paired(rows), {})

    def test_current_namespace_and_forgetting(self):
        db = YantrikDB.with_default(":memory:")
        try:
            when = float(int(time.time()))

            def write(name, n, text, space="team"):
                return db.record(text, namespace=space, created_at=when,
                                 metadata=turn("visit", n, name)["metadata"])

            q = "Where is the exhibit?"
            cue = write("Maya", 0, q)
            old = write("Sam", 1, "Room A")
            new = write("Sam", 1, "Room B")
            other = write("Sam", 1, "Room C", "other")
            db.link(new, old, "supersedes")
            vec = db.embed(q)

            def neighbors():
                hits = db.recall(query=q, query_embedding=vec, namespace="team",
                                 skip_reinforce=True, top_k=40)
                base = [r for r in eligible(hits, "team") if r["rid"] == cue]
                extended = extend(db, q, vec, base, "team")
                return {r["rid"] for r in extended}

            self.assertEqual(neighbors(), {cue, new})
            self.assertTrue(db.forget(old))
            self.assertEqual(neighbors(), {cue, new})
            self.assertTrue(db.forget(new))
            self.assertEqual(neighbors(), {cue})
            self.assertNotIn(other, neighbors())
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
