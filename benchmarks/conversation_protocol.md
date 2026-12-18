# Conversation evidence experiment

Freeze before the first scored run. This is a retrieval experiment with no answer generator. No production query, stored memory or network model is needed.

## Question and decision

Does preserving the first four global hits and using the next four slots for nearby conversation turns yield more complete evidence than eight global hits? Keep the existing global behavior unless the local method improves complete evidence on public data, beats a wrong-day control, and avoids increasing stale-only or missing-answer lure exposure on synthetic probes. Report gains and losses separately. Do not use the results of this run to train or tune a policy.

## Retrieval

One in-memory database per question, one call returning up to 40 engine hits in native order, no reinforcement. Use the same ordered hits for each arm. Each gets eight slots, each showing at most the first 256 cl100k_base tokens of one turn. Measure tokens used as well as the common ceiling. Count identical source positions once. Link positions only inside a single session occurrence, including where IDs repeat.

- Global takes the first eight.
- Score sorts the same pool by descending engine score.
- Nearby keeps the first four hits and adds the next turn for each, then preceding turns if slots remain. Fill remaining slots from the global list.
- Wrong day preserves those same four anchors. For each anchor, choose the highest-ranked unused query match from a different calendar day than the anchor and take its following turn. Try preceding turns on the same controls next. Fall back to global for missing slots. This approximates topic matching using the query ranking.

## Evaluation

LongMemEval-S public snapshot SHA-256 08d8dad4be43ee2049a22ff5674eb86725d0ce5ff434cde2627e5e8e7e117894. Use every question, keeping dates relative to the question time. The primary outcome on the 438 answerable questions whose session and turn labels agree is coverage of every gold session by a fully visible marked turn. Secondary outcomes include at least one fully visible marked turn, marked turns reached regardless of truncation, number of visible marked turns, first-eight slot usage, query latency, question types, and the subset without future-dated histories. Report the 32 inconsistent cases separately. On the 30 abstention questions report exposure to residual marked evidence only, which cannot establish false-answer rates.

Synthetic holdout uses 12 distinct topics, four probes each. Use a common anchor with a low-overlap adjacent decision, a later revision with the previous answer kept in the corpus, a missing answer with a same-topic wrong-day lure, and a request for an older decision after revision. Each has same-domain distractors. Check the specific target turn, stale-only or wrong-version-only exposure and wrong-day lures. Do not count the deliberately missing answer as a success. Measure exposure, not generated claims.

The same search serves every arm. Treat timings as instrument diagnostics. Record build, script revision, results and any deviations before deciding whether to change production.
