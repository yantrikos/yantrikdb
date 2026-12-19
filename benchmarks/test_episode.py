import time
import unittest

from episode_select import clues, message, pools, retrieve, select


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.base = list(range(8))
        self.docs = {i: message("Rin", "A", "misc", 10) for i in range(10)}
        self.named, self.topic, _ = clues("What did Maya paint?", ["Rin", "Maya"])

    def run_select(self, **options):
        return select(self.base, list(self.docs), self.docs, self.named, self.topic, **options)

    def test_whole_names_and_distinct_topics(self):
        named, topic, queries = clues("What did Maya Lin paint and who painted murals?",
                                       ["Maya", "Maya Lin", "Ted"])
        self.assertEqual(named, {"maya lin"})
        self.assertEqual(topic, {"paint", "mural"})
        self.assertEqual(queries, ("paint", "murals"))
        self.assertEqual(clues("What did Maya do?", ["Maya"])[2], ())

    def test_author_and_protected_prefix(self):
        for i in range(3, 7):
            self.docs[i] = message("Maya", "A", "paint", 10)
        self.docs[8] = message("Rin", "B", "I painted.", 10)
        self.docs[9] = message("Maya", "B", "I painted.", 10)
        chosen = self.run_select()
        self.assertEqual(chosen[:3], self.base[:3])
        self.assertEqual(len(set(chosen)), 8)
        self.assertIn(9, chosen)
        self.assertNotIn(8, chosen)
        self.assertIn(8, self.run_select(speakers=False))
        self.assertEqual(self.run_select(), chosen)

    def test_over_budget_and_partial_messages_are_skipped(self):
        self.docs[8] = message("Maya", "B", "I painted.", 11)
        self.assertEqual(self.run_select(), self.base)
        self.docs[7] = message("Rin", "B", "misc", 300)
        self.docs[8] = message("Maya", "B", "I painted.", 257)
        self.assertEqual(self.run_select(), self.base)

    def test_complementary_turn_breaks_a_near_tie(self):
        self.docs[0] = message("Maya", "A", "paint", 10)
        self.docs[8] = message("Maya", "A", "paint", 10)
        self.docs[9] = message("Maya", "B", "paint", 10)
        for i in range(3, 7):
            self.docs[i] = self.docs[0]
        self.assertIn(9, self.run_select())
        self.assertIn(8, self.run_select(complement=False))

    def test_dedup_and_bounds(self):
        base = list(range(40))
        result = pools(base, list(range(100, 180)), [list(range(30, 50)), list(range(50, 70))])
        self.assertEqual(result["split"][:40], base)
        self.assertEqual(len(set(result["split"])), 70)
        self.assertEqual(result["depth"][:8], self.base)
        self.assertEqual(len(result["depth"]), 80)
        with self.assertRaises(ValueError):
            select(base, self.base * 2, self.docs, self.named, self.topic)

    def test_replacement_and_namespace_in_every_search(self):
        from yantrikdb import YantrikDB

        db = YantrikDB.with_default(":memory:")
        try:
            old = db.record("Maya chose Room A for the mural exhibit.", namespace="team")
            new = db.record("Maya chose Room C for the mural exhibit.", namespace="team")
            foreign = db.record("Maya chose Room B for the mural exhibit.", namespace="other")
            db.link(new, old, "supersedes")
            for i in range(12):
                db.record(f"Inventory for shelf {i}", namespace="team")
            now = time.time()
            q = "Which room did Maya choose for the mural exhibit?"
            _, _, queries = clues(q, ["Maya"])
            base = retrieve(db, q, 40, now, "team")
            deep = retrieve(db, q, 80, now, "team")
            extras = [retrieve(db, c, 20, now, "team") for c in queries]
            self.assertEqual(len(extras), 2)
            for pool in [*extras, *pools(base, deep, extras).values()]:
                self.assertIn(new, pool)
                self.assertFalse({old, foreign} & set(pool))
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
