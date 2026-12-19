# Should recall guess the conversation day?

Keep the current ranking when no day is supplied. Restricting recall to a guessed day lost 59 complete results on LoCoMo and 153 on LongMemEval S. A softer preference helped LoCoMo, but every variant tested lost complete results on LongMemEval S. The [selection criteria](inferred_day_protocol.md) required improvement on both.

## Prediction

The [replay](inferred_day.py) uses the pinned 256-dimensional Model2Vec base model from [model_episode.py](model_episode.py) and the existing eligibility rules. It preserves the original calendar days when rebasing timestamps. It predicts from the first 40 hits across all dates, with no access to the references. The vote sums the three best eligible scores per day with weights 1, 0.5 and 0.25. Both scoring methods fall back to the first hit when no message qualifies.

The development histories selected the vote. The table counts correct guesses only where all references lie on one calendar day. A single day can contain several sessions.

| Sample | Single-day questions | First hit | Strongest eligible hit | Vote |
| --- | ---: | ---: | ---: | ---: |
| LoCoMo development | 189 | 128 | 133 | 136 |
| LoCoMo comparison | 1,012 | 678 | 766 | 752 (74.3%) |
| LongMemEval S | 276 | 243 | 242 | 247 (89.5%) |

## Retrieval

The original policy probes up to two timestamps after the first search. Soft preference adds 1.5 to eligible messages on the predicted day while preserving the first three results and the original text allowance. The guard requires agreement with the strongest eligible hit and a lead of at least 25% over the runner-up. Hard filtering runs a second search solely within the predicted day and selects from those hits. It can change the leading positions and display allowance. Each policy uses one embedding and at most three searches. The replay shares identical searches between policies.

Complete means all reference message IDs appear in up to eight selected turns. Gains and losses compare each question with the original policy. Any counts questions with at least one reference. Each turn displays up to 256 tokens. The 240 column counts complete results after separately packing into a 240-token total budget. Multi counts complete results on questions spanning sessions.

| LoCoMo, 1,289 questions | Complete | Gains | Losses | Any | 240 | Multi / 277 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 778 | – | – | 936 | 739 | 44 |
| Hard | 719 | 100 | 159 | 878 | 693 | 0 |
| Soft | 794 | 20 | 4 | 953 | 755 | 42 |
| Guarded soft | 788 | 11 | 1 | 946 | 747 | 44 |
| Guarded hard | 803 | 56 | 31 | 967 | 773 | – |

| LongMemEval S, 470 questions | Complete | Gains | Losses | Any | 240 | Multi / 283 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 338 | – | – | 415 | 253 | 206 |
| Hard | 185 | 4 | 157 | 398 | 146 | 65 |
| Soft | 335 | 1 | 4 | 416 | 253 | 203 |
| Guarded soft | 334 | 0 | 4 | 415 | 252 | 202 |
| Guarded hard | 284 | 2 | 56 | 411 | 215 | – |

Guarded hard was added after development. Its counts substitute the hard results only for questions passing the guard (690 on LoCoMo, 295 on LongMemEval S). The aggregates do not include the intersection of the guard and multi-session groups.

## Where filtering fails

| Predicted day contains | LoCoMo questions | Complete before → hard | LongMemEval S questions | Complete before → hard |
| --- | ---: | ---: | ---: | ---: |
| All references | 752 | 619 → 719 | 247 | 182 → 185 |
| Some references | 159 | 35 → 0 | 188 | 142 → 0 |
| No references | 378 | 124 → 0 | 35 | 14 → 0 |

The largest LongMemEval S loss came from finding a relevant day and then discarding evidence on other days. Even a perfect prediction of one relevant day would leave that failure mode intact.

## Exploratory session safeguard

All four guarded soft losses on LongMemEval S involved multiple days. After seeing that result, we tried reverting the entire ordering if a previously represented session disappeared. A stricter version also allowed at most one replacement. Both checks operate on the selected messages alone.

| Policy | LoCoMo complete (gains / losses) | Multi | LongMemEval S complete (gains / losses) | Multi |
| --- | ---: | ---: | ---: | ---: |
| Soft, keep sessions | 781 (4 / 1) | 43 | 337 (1 / 2) | 205 |
| Soft, also limit replacements | 778 (1 / 1) | 43 | 337 (1 / 2) | 205 |
| Guarded soft, keep sessions | 779 (2 / 1) | 43 | 336 (0 / 2) | 204 |
| Guarded soft, also limit replacements | 778 (1 / 1) | 43 | 336 (0 / 2) | 204 |

Preserving a session still allows the specific message needed as evidence to disappear. All four variants lost cross-session coverage on both datasets.

## Reproduction

Use the local model snapshot and source datasets with the matching episode binding. Run from the repository root.

```sh
python benchmarks/inferred_day.py /path/to/locomo10.json dev --method vote
python benchmarks/inferred_day.py /path/to/locomo10.json held --method vote
python benchmarks/inferred_day.py /path/to/longmemeval_s_cleaned.json transfer --method vote
python benchmarks/inferred_day.py /path/to/longmemeval_s_cleaned.json remainder --method vote
```

Sum the counters across the 60 transfer and 410 remaining LongMemEval S questions. For parallel runs use `--shards N --index I` for each index from zero through N minus one and sum across shards. This run used four shards for the eight LoCoMo comparison histories and five for the LongMemEval S remainder. The safeguard rerun reproduced every original counter from `62d27012` across all 11 files including development.

These histories have been used in earlier experiments. The results measure message retrieval on those histories. No answer model was evaluated. This experiment leaves the engine defaults unchanged and does not evaluate the separate MCP option for dates supplied in the question.
