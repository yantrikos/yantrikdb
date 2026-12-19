# Following a cue across linked conversations

Use a synthetic stress test to isolate record-link traversal. The same cue, event, participant and latest plan are the four required records in each case. The cue links to the event, person and original plan. Later decisions explicitly supersede earlier ones. Store the records under different session labels in a single namespace, plus an unrelated record in another namespace linked from the cue. Use 12 cue phrases with zero, one and two changes. Query the cue alone, never the person or the replacement text.

Compare ordinary recall, one link hop and three link hops. Keep the result limit at four, set skip_reinforce, use the bundled model and run both the main and candidate release bindings. A complete result must contain all four required IDs. Count any predecessor, a predecessor labelled active, an unrelated local record and another namespace separately.

- In an isolated store, ordinary recall may already find everything. Check that expanding does not revive past decisions.
- With a clue-domain filter only the cue is directly eligible. This tests the existing contract allowing links to cross relevance filters while keeping namespace isolation.
- In a busy store add 80 competing local messages and remove the domain restriction. This tests whether existing ranking can fit explicitly linked context into four slots.

This is a controlled traversal test. It supplies links and does not measure automatic event detection, general conversation accuracy or answer generation. No inference from time proximity. Do not enable automatic expansion based on this test.
