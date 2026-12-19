# Offline interval review

Run this diagnostic on both reader policies from the September BEAM confirmation. The local reader ledger contains 40 temporal questions with three draws per policy. The earlier manual audit covers 14 questions selected for persistent failures on some rubric items. We have already inspected those cases. They cannot estimate error rates in the full population.

## Questions

1. How many answers explicitly state a day or week count and two dates? Among those, how often is that count consistent with their own dates?
2. On the 14 manually reviewed questions, how often do the answers identify the same dates and duration as the review? How often do they report a compatible duration without stating the dates? How often does an apparently sound calculation use different dates?
3. Do the reviewed source dates justify checking every question? Separate missing evidence, inclusive counting and whole-week rounding. Keep the original scores unchanged.

## Method

- Verify local input hashes, expected IDs, one successful answer per arm and draw, and the correspondence between saved B answers and the earlier audit. Accept no missing or duplicate temporal draws.
- Read only final answers for the self-consistency pass. Recognize explicit numeric day or week quantities and named English calendar dates or ISO dates. Refuse to choose between ambiguous quantities, ranges and extra dates. Use the audit's 2024 convention for a missing year. This convention is specific to this benchmark.
- Compare absolute elapsed calendar days, inclusive day counts and whole weeks separately. An elapsed match and a stated inclusive convention are different claims. The arithmetic check does not identify the correct events. A duration-only answer cannot be checked for internal date consistency.
- For the separate source comparison, use only the earlier reviewed pair. Check the saved elapsed count using calendar subtraction. Require both dates to appear in the named evidence body, disregarding time-of-record metadata. Flag discrepancies for review. No evidence lookup by answer text and no automatic correction of source, rubric or score.
- Report counts by arm. Three draws of a question are correlated. This is a retrospective diagnostic with no new model calls. Do not publish source text or per-answer records.
