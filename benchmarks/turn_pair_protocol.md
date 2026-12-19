# Can the other half of an exchange recover missing evidence?

At write time, assign one session key and a zero-based turn number to each turn. Do not copy neighboring text, use future utterances in a stored representation, or label a link as proof of a proposition. An adjacent turn is a cue. Every message returned to a user must currently pass recall in the same namespace. Check corrected, forgotten and foreign turns, gaps, repeated positions and session boundaries separately.

Compare against fbe9c0f0 on the pinned LoCoMo data. Use the first two histories for development. Freeze a strategy before running the other eight. These histories were used in previous work. Treat this as exploratory. Keep the baseline first three results, eight slots, per-question text budget and 256-token visibility cap. Count all required turns visible, any visible, changes against the previous selector, and multi-session coverage. Separate the benefit of additional candidates from the benefit of changed ranking.

Use the full distractor version of LongMemEval S as a transfer check after freezing. The SHA256 is d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442. Take the first ten non-abstention questions of each of the six types in file order, with every history session included. Use user and assistant author labels and anonymous local session keys. Never use question type, answer-bearing flags or source session IDs to select turns. Score full visibility of reference turns using the same limits. Also count coverage of all answer-bearing sessions, which remains meaningful when a cited message exceeds 256 tokens. Keep the results separate from LoCoMo. Do not infer factual answer quality, a published benchmark score or abstention accuracy.

Extra lookups must recover evidence beyond using only the original 40 and must justify their latency. Leave default behavior alone. Keep unverified approaches in the benchmark.

## Frozen development choice

Use wider_both as the primary comparison against prior. It searches the original top 40 and up to two exact timestamps in the order they first appear, with a limit of 40 per additional call. Keep at most 40 new adjacent turns. These snapshots record the same timestamp for all turns of a session. Pair only consecutive positions from different authors within one session. The voice signal favors first-person language by the named speaker and maps first-person questions to user when the participants are user and assistant. Compare with base_both to price the extra calls, and measure each signal separately. Keep the existing five-swap cap, protected prefix and rank prior.

In development, prior completed 125 of 230. Voices alone reached 127, pairing alone 130, and both 131 using only the base pool. The additional timestamp calls yielded 127, 136 and 137 respectively. All these variants completed three of 41 multi-session questions. Session coverage among those 41 fell from 14 to 11 with wider_both. Revisit this risk after transfer. No fitting to the eight comparison histories or the transfer sample.

## Transfer extension

After 38 complete results for wider_both versus 36 for prior in the initial 60-question transfer, run the same frozen policies on the remaining 410 non-abstention questions. Report the remainder separately. Check all three role-aware variants because first-person attribution alone did better than adding neighbors on the small transfer sample. Do not refit the selector. Keep questions requiring more than eight reference turns and any without turn labels outside the shared eligibility denominator. Count these exclusions. Use the flagged turns to identify referenced sessions.
