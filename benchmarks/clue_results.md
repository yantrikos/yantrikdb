# Searching independently for two clues

Keep the two timestamp searches in the opt-in episode path. The [development winner](clue_protocol.md) found all the required messages in more candidate pools, but it reduced complete LoCoMo retrieval by 13 questions. LongMemEval S improved by three. Splitting also used nearly three times as many local embeddings.

## What changed

The first search uses the original question. The control revisits two session timestamps. Topic keeps the first timestamp and searches for the question's content words. Split searches for two groups of content words, separating clauses when possible and otherwise dividing the terms in half. A single remaining clue uses the first timestamp and a topic search. The [replay](clue_replay.py) interleaves the two lists after the original 40 candidates. All methods use three database searches here. Candidate lists stop at 80 distinct messages.

Plain ranks with the original selector. Rank adds 2 / (1 + r / 8) using the better zero-based clue rank for eligible turns. Voice also admits top-five first-person statements from the requested speaker without requiring a literal topic match. It uses first-person questions to infer the user role in user/assistant transcripts. This heuristic may admit an unrelated statement.

Each method protects the first three positions and uses the original eight results' text allowance. Pool counts questions with every reference present before selection. Complete requires every cited message fully visible in eight turns with up to 256 tokens per turn. Gains and losses are paired against the original. Any requires one fully visible reference. The last column counts complete results under a separate 240-token whole-message budget.

| Dataset | Method | Pool | Complete | Gained / lost | Any | At 240 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo, 1,289 | Original | 969 | 778 | 0 / 0 | 936 | 739 |
| | Topic | 1,002 | 775 | 6 / 9 | 933 | 735 |
| | Split plain | 991 | 757 | 8 / 29 | 917 | 720 |
| | Split rank | 991 | 765 | 16 / 29 | 924 | 724 |
| | Split voice | 991 | 765 | 17 / 30 | 925 | 725 |
| LongMemEval S, 470 | Original | 426 | 338 | 0 / 0 | 415 | 253 |
| | Topic | 428 | 337 | 1 / 2 | 416 | 253 |
| | Split plain | 439 | 337 | 5 / 6 | 413 | 243 |
| | Split rank | 439 | 341 | 9 / 6 | 415 | 251 |
| | Split voice | 439 | 341 | 9 / 6 | 415 | 251 |

## Across sessions

| Dataset | Method | Pool | Complete | Gained / lost | Any | At 240 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo, 277 | Original | 86 | 44 | 0 / 0 | 175 | 32 |
| | Topic | 109 | 44 | 1 / 1 | 175 | 32 |
| | Split plain | 118 | 42 | 1 / 3 | 172 | 30 |
| | Split rank | 118 | 43 | 2 / 3 | 171 | 29 |
| | Split voice | 118 | 43 | 3 / 4 | 172 | 30 |
| LongMemEval S, 283 | Original | 255 | 206 | 0 / 0 | 274 | 141 |
| | Topic | 256 | 204 | 0 / 2 | 274 | 141 |
| | Split plain | 263 | 205 | 4 / 5 | 273 | 136 |
| | Split rank | 263 | 208 | 7 / 5 | 274 | 143 |
| | Split voice | 263 | 208 | 7 / 5 | 274 | 143 |

On LoCoMo, splitting brought all cross-session references into the pool for 38 new cases and lost six. Only one of the 38 became complete under split voice. On LongMemEval S it gained nine and lost one in the pool. Again only one new case became complete. Additional first-person admissions failed to improve complete counts over the simpler rank bonus on either dataset.

Two independent queries actually ran on 1,270 LoCoMo questions, including 266 across sessions. Split voice completed 760 of those 1,270 (16 gained, 30 lost) and 42 of the 266 (three gained, four lost). All 470 LongMemEval S questions triggered the split. LoCoMo took 3,867 database searches per method and 1,289, 2,578 or 3,848 embeddings for original, topic and split respectively. LongMemEval S took 1,410 searches and 470, 940 or 1,410 embeddings. Identical searches are shared within the comparison.

## Reproduction

Use the pinned 256-dimensional encoder and compiled Python package from the [coverage replay](coverage_results.md). The eight comparison histories and the 470 non-abstention questions were used in previous trials. These are exploratory evidence retrieval measurements. No answer model was used.

```sh
python benchmarks/clue_replay.py /path/to/locomo10.json dev
python benchmarks/clue_replay.py /path/to/locomo10.json held --policies halves_plain halves_rank halves_voice
python benchmarks/clue_replay.py /path/to/longmemeval_s_cleaned.json transfer --policies halves_plain halves_rank halves_voice
python benchmarks/clue_replay.py /path/to/longmemeval_s_cleaned.json remainder --policies halves_plain halves_rank halves_voice
```

For sharded runs set --shards N and run each --index from zero to N minus one. Use four shards for held and five for remainder, then sum counts. Combine transfer and remainder for the full LongMemEval S comparison.
