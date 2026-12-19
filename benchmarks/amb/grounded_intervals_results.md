# Adding source dates to duration-only answers

In a replay of saved BEAM responses, the prototype supplied missing dates for five answers across two questions. Exact matches on both dates and elapsed duration increased from **31/78 to 36/78** (39.7% to 46.2%). The reader had already calculated the correct duration in all five. Duration accuracy stayed at 61/78. This is a retrospective check of answer completeness, with no change to retrieval or official BEAM scores.

## What changed

The [plan](grounded_intervals_protocol.md) was committed at 9c652bf7 and the first implementation at f044b655. The prototype reads the retrieved memory section from the original request, separates the two event descriptions and looks for explicit calendar dates near matching words in user messages. It weighs rarer terms and nearby matches more heavily. Each selected date carries a memory number, turn number and character span in the retrieved memory block. Missing or close competing matches cause the selector to decline.

Only a bare number of days or weeks can receive an addition. Both dates are chosen before the reader answer is consulted. Their elapsed time must independently equal that answer. Everything else passes through unchanged. The selector has no access to the reference answer, rubric, reviewed dates or session timestamps.

## Results

Of 40 temporal questions with three saved policy B answers each, 26 had a mechanically checkable reference. Nine lacked exactly two unambiguous recognized dates. Five had no unambiguous matching elapsed duration. No answers changed for those 14 excluded questions. The primary exclusions come from the reference format, independently of the detector's behavior.

| Comparison | Questions | Answers | Both dates and duration before | After | Questions improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| All eligible keys | 26 | 78 | 31 | 36 | 2 |
| Previously reviewed, eligible keys | 8 | 24 | 0 | 3 | 1 |
| Other eligible keys | 18 | 54 | 31 | 33 | 1 |
| Separate manual date review | 13 | 39 | 6 | 9 | 1 |

The manual review overlaps the other groups and uses its own date pairs. The reader draws for a question are correlated. The two gains at question level involve one interval between two completed project tasks and one comparison of deadlines. Both were checked against the original speaker-labelled text. Two answers gained dates in the first case and three in the second. Neither question is an independent replication of the method.

Across all 120 draws, 90 could be split into two descriptions, 18 produced two date candidates and 42 answers were bare durations. Seven draws had both a pair and a bare duration. Two candidate pairs disagreed with the reference and the reader's duration, so requiring agreement prevented two incorrect additions. Five were accepted. There were no observed losses or incorrect date additions. Preserving answers that already contain dates protects those answers by construction.

## What the checks caught

The first implementation found six gains. Inspection revealed that one block began with a user message and included a subsequent assistant reply. A date in the reply inherited the user label. Commit 2fdac1b9 stopped attribution at every turn marker, including unknown continuations, and verified offsets inside each turn. This removed one apparent gain. The table reports the corrected replay. No extra question or draw was removed.

For each of the five additions, removing all candidate blocks that mention either selected date, one date at a time, prevented all ten additions. In an additional stress test, copying one supporting turn with a conflicting date one day later prevented all ten additions. Adding both shifted turns together preserves the interval length, so the duration alone cannot resolve the conflict. The prototype declined all five such cases. When we supplied just the two shifted turns in isolation, it accepted two of five outputs and declined three. The latter probe changes the available evidence and has no independent truth label. Requiring explicit years instead of the benchmark's 2024 convention preserved the same five outputs. Repeated draws reuse evidence, so these checks cover only two different event pairs.

## Limits and next test

This small result supports a fresh test with plausible competing events that span the same number of days. A matching duration cannot distinguish those cases. The text parser trusts the benchmark's turn markers and does not authenticate speakers, identify every revision, or interpret general calendar language. A live integration would need structured speaker and event provenance. No engine default, MCP tool, server endpoint or reader policy changed.

## Reproduce

Use the saved September confirmation reader ledger, its sibling directory of request bodies, the manual interval audit and the original BEAM 100k queries archive. The script checks their fingerprints and source spans. Use a new local output name. Outputs contain diagnostic counts and IDs. Keep the ledgers and prompt bodies local.

```sh
python -m unittest discover -s benchmarks/amb -p 'test_*interval*.py'
python benchmarks/amb/grounded_intervals_score.py READER_LEDGER MANUAL_AUDIT queries.json.gz local-outcomes.json
```
