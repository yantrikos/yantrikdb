# Conversation memory alongside ordinary notes

An unlabelled note used to disable conversational selection for every hit. The opt-in Python recall_episode helper now leaves unlabelled notes in their original slots. It uses only trusted speaker metadata to select turns and share terms between adjacent messages. It never infers the author from a text prefix. The final optional text budget can still omit a message that does not fit. The earlier select_episode_hits helper keeps its existing fallback.

The helper skips redundant timestamp probes when the input already specifies one exact instant or when every flexible slot is an ordinary note. MCP uses the updated helper in embedded and HTTP mode. The candidate endpoint and default recall remain unchanged.

## Stress test with missing speaker metadata

The [mixed-store replay](mixed_episodes.py) removes the speaker label from the first turn and every tenth turn thereafter in each history. It keeps the original body, speaker prefix, turn index, session and timestamp. This simulates incomplete imports. Real stores may have a different mix. The two selectors read the same engine results. The previous selector reverts to the first eight active hits when any speaker is missing. No changes were made to the model, number of searches or original per-question text limit.

Complete means all required evidence turns were fully visible in eight slots, with up to 256 tokens per turn. Any means at least one such turn was visible. Cross-session requires cited messages from two or more sessions. Gains and losses are paired on each question.

| Dataset with missing labels | Questions | Complete before | Complete after | Gained / lost | Any before / after |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo development | 230 | 122 | 135 | 15 / 2 | 146 / 158 |
| LoCoMo comparison | 1,289 | 697 | 761 | 72 / 8 | 860 / 921 |
| Comparison across sessions | 277 | 35 | 42 | 7 / 0 | 159 / 170 |
| LongMemEval S initial sample | 60 | 37 | 40 | 5 / 2 | 46 / 50 |
| LongMemEval S remaining | 410 | 271 | 293 | 30 / 8 | 353 / 363 |
| LongMemEval S combined | 470 | 308 | 333 | 35 / 10 | 399 / 413 |
| Combined across sessions | 283 | 183 | 201 | 26 / 8 | 268 / 273 |

With all speaker labels present, the two selection paths returned the same ordered hits for all 1,989 scored questions. Complete counts remained 140 of 230 on LoCoMo development, 778 of 1,289 on LoCoMo comparison and 338 of 470 on LongMemEval S.

## How far to search

Keep the two-probe limit. The [frozen session-depth comparison](session_depth_protocol.md) used fully labelled histories. Each method starts with 40 hits. The baseline retrieves up to 40 hits at each of the first two distinct timestamps and adds direct neighbors of the original hits, to a maximum of 80 candidates. Six uses six timestamps. Fill retains the same direct neighbors, then uses space left in the 80-candidate pool for farther messages from the same sessions. Each policy gets the original eight-turn text allowance. The 240-token check skips entire turns that do not fit.

| Policy | Searches | LoCoMo complete | Cross-session | Complete at 240 | LongMemEval S complete | Cross-session | Complete at 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two | 3 | 778 | 44 | 739 | 338 | 206 | 253 |
| Six | 7 | 782 | 46 | 741 | 335 | 203 | 248 |
| Fill two | 3 | 782 | 44 | 743 | 336 | 205 | 252 |
| Fill six | 7 | 780 | 45 | 740 | 334 | 203 | 249 |

Six gained nine and lost five on LoCoMo. It gained three and lost six on LongMemEval S. Fill two gained five and lost one on LoCoMo and lost two on LongMemEval S. None of the alternatives passed the transfer criteria. The replay shares identical calls across strategies and counts the calls each strategy would have made independently.

The pool column counts questions with every reference in the candidate set before selection. Older questions have at least one reference over 90 days old (714 on LoCoMo and 28 on LongMemEval S).

| Dataset | Policy | Total searches | Pool | Any in eight | Older complete |
| --- | --- | ---: | ---: | ---: | ---: |
| LoCoMo | Two | 3,867 | 969 | 936 | 367 |
| LoCoMo | Six | 9,023 | 999 | 940 | 370 |
| LoCoMo | Fill two | 3,867 | 1,018 | 940 | 370 |
| LoCoMo | Fill six | 9,023 | 1,026 | 939 | 368 |
| LongMemEval S | Two | 1,410 | 426 | 415 | 26 |
| LongMemEval S | Six | 3,290 | 430 | 413 | 24 |
| LongMemEval S | Fill two | 1,410 | 430 | 413 | 26 |
| LongMemEval S | Fill six | 3,290 | 445 | 412 | 24 |

## Why cross-session questions still fail

The diagnostic classifies all questions with references spanning several sessions. It uses evidence IDs only after retrieval and considers every original hit as a possible starting point, ignoring the limit on how many timestamps to revisit.

| Position of required evidence relative to the first 40 | LoCoMo / 277 | LongMemEval S / 283 |
| --- | ---: | ---: |
| Already complete in the pool | 79 | 253 |
| Reachable with immediate neighbors | 21 | 6 |
| Sessions represented but at least one reference farther away | 114 | 20 |
| At least one session absent | 63 | 4 |

Even an unlimited number of exact timestamp probes constrained to immediate neighbors could cover at most 100 of the 277 LoCoMo cases before ranking. This upper bound applies to this model and these initial hits. Longer-range association or a different first search is needed to address the remaining 177 cases. On LongMemEval S, ranking and text limits are larger concerns.

## Reproduction

Use the pinned 256-dimensional Model2Vec snapshot, local cache and package setup from the [embedding comparison](embedding_results.md). These datasets were used in previous experiments. Results describe message retrieval without an answer model or judge. Thirty abstention questions in LongMemEval S are outside the evaluation.

```sh
python benchmarks/session_depth.py /path/to/locomo10.json dev
python benchmarks/session_depth.py /path/to/locomo10.json held --policies six fill2 fill6
python benchmarks/session_depth.py /path/to/longmemeval_s_cleaned.json transfer --policies six fill2 fill6
python benchmarks/session_depth.py /path/to/longmemeval_s_cleaned.json remainder --policies six fill2 fill6
python benchmarks/mixed_episodes.py /path/to/locomo10.json held
python benchmarks/mixed_episodes.py /path/to/longmemeval_s_cleaned.json transfer
python benchmarks/mixed_episodes.py /path/to/longmemeval_s_cleaned.json remainder
```

Pass --clean to mixed_episodes.py to check exact selection agreement when all speakers are present. To reproduce sharding, use --shards 4 for held and --shards 5 for remainder, running each --index from zero to one less than the shard count and summing counts.
