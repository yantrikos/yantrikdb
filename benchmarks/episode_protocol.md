# Retrieving complementary messages across sessions

Use the pinned LoCoMo conversations from temporal_expansion.py. The first two are for development and the other eight for one comparison after freezing the selector. These histories have already been used for prior experiments. Treat all results as exploratory. No answer model, judge, saved links or evidence labels at selection time.

1. Query the bundled engine with the whole question for 40 results, in one history with all sessions in scope. The first eight define the baseline and per-question token cap.
2. Keep the first three. Score the others using the remaining topic words, whether the message is by a named speaker, and the evidence already covered. Prefer complementary turns in different sessions and retain engine rank as a prior. Only make changes that fit in the baseline token cap and keep eight distinct messages when eight are available.
3. Compare that selector over the original 40, a deeper whole-question search for 80 and the original 40 supplemented by up to two searches of 20 each for different topic clues. Protect the same prefix and keep the baseline eight available to every selector. Test how much explicit speaker information and the preference for complementary evidence contribute independently.
4. Record full reference coverage, any reference covered, number of questions gained and lost, pool coverage, cost and variation by conversation. Score questions citing multiple sessions separately. Use the original 256-token per-message cap. Exclude adversarial and invalid cases using the existing eligibility rules. Do not interpret overlap as correct answers.
5. Check a store with a corrected decision, distractors and a namespace boundary. Every candidate must come from filtered engine recall. Check that no path can reintroduce a superseded or foreign record.

Keep these policies experimental. Look for more complete results overall and on multi-session questions without losing any-reference coverage in aggregate. Additional searches must improve on the same selector over a single call to justify their cost. Report regressions even when the net count improves.

## Development decision before the eight-history comparison

The first two histories favored disabling the extra reward for new sessions and uncovered terms. Run all three pools with and without that reward. The primary comparison is the single-call, speaker-aware selector without the reward (plain_single) against the original order. Compare plain_split and plain_depth against plain_single to measure the value of extra searches. Check the same single-call selector without the named-author bonus. Keep the other variants as secondary comparisons. No further fitting on the other eight histories.
