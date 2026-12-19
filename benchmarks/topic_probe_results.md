# Revisiting a topic across sessions

Keep the two timestamp searches for now. The [topic query](topic_probe_protocol.md) found more evidence, but it did not consistently put it into the eight visible results. These are exploratory retrieval results from reused histories. No answer model or judge was involved.

## One topic search in place of one timestamp search

Use the [frozen choice](topic_probe.py) from development, removing speaker names and stop words from a second query across the original time range. Add its rank contribution only to candidates eligible under the original question. Each policy uses three database searches per question. The topic policy uses two local embeddings per question instead of one. The initial 40 results, first three protected slots, 80-candidate limit and eight-turn text allowance are unchanged.

Each pair shows the two-timestamp baseline followed by the topic policy. Pool counts questions where all required messages are present before ranking. Complete requires all reference messages visible in eight slots, with up to 256 tokens per message. Any requires at least one. The 240-token column uses a separate whole-message cap. Gains and losses compare complete outcomes by question.

| Comparison | Questions | Pool | Complete | Gained / lost | Any | 240 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 1,289 | 969 / 1,002 | 778 / 776 | 13 / 15 | 936 / 932 | 739 / 736 |
| Across sessions | 277 | 86 / 109 | 44 / 43 | 0 / 1 | 175 / 172 | 32 / 30 |
| Evidence over 90 days old | 714 | 475 / 503 | 367 / 366 | 5 / 6 | 491 / 487 | 342 / 341 |
| LongMemEval S | 470 | 426 / 428 | 338 / 343 | 7 / 2 | 415 / 419 | 253 / 255 |
| Across sessions | 283 | 255 / 256 | 206 / 208 | 4 / 2 | 274 / 276 | 141 / 144 |
| Evidence over 90 days old | 28 | 28 / 28 | 26 / 26 | 0 / 0 | 28 / 28 | 18 / 18 |

For cross-session LoCoMo, the topic query brought all evidence into the pool for 15 of 114 cases beyond immediate neighbors and six of 63 cases missing an entire session. For 21 cases reachable by immediate neighbors, coverage rose from seven to nine. None of the 21 newly covered distant or missing-session cases became complete in the final eight. On LongMemEval S, both net additional cross-session completions came from the group that already had all evidence in the initial 40.

## Filling unused text capacity

The [refill comparison](topic_probe.py) keeps the baseline searches and uses the original question. After skipping oversized messages, try unselected qualifying turns in descending conversation score until eight messages or the text cap. The existing visible turns stay in order. The message count and actual text spend can increase. Added and cited count individual appended messages and the subset explicitly cited as evidence. The dataset citations may omit useful context.

| Dataset | Text limit | Complete before / after | Across sessions | Messages added | Cited | Extra tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 120 | 568 / 568 | 11 / 11 | 196 | 1 | 2,884 |
| LoCoMo | 240 | 739 / 740 | 32 / 32 | 257 | 1 | 5,431 |
| LoCoMo | 480 | 778 / 778 | 44 / 44 | 0 | 0 | 0 |
| LongMemEval S | 120 | 116 / 117 | 30 / 31 | 161 | 2 | 3,739 |
| LongMemEval S | 240 | 253 / 253 | 141 / 141 | 202 | 2 | 5,136 |
| LongMemEval S | 480 | 297 / 305 | 161 / 166 | 380 | 9 | 15,725 |

Refilling had the biggest gain at 480 tokens on LongMemEval S. Only nine of the additional 380 messages were cited. Keep it experimental given the extra context cost and absence of downstream answer evaluation.

## Mixed stores

The engine now budgets the two timestamp searches for times where at least one positioned turn has a speaker. It preserves the first occurrence of a usable timestamp even if that first hit is a note. The [native regression](../tests/test_episode_recall.py) starts with two notes whose distinct timestamps previously prevented retrieval of an implicit reply. The question and reply share a third timestamp. The reply ranks outside the first 40 in a store with 45 distractors. With the same compiled library the previous Python helper missed the reply and the updated helper returned it alongside both notes in ten consecutive replays. Another regression with positions only on notes now needs one search instead of three.

The [missing-label stress test](mixed_episodes.py) compares this schedule against the previous schedule with the same selector. With every tenth label removed, both schedules agreed on complete and any evidence for all 1,989 scored questions. Many timestamps still have a labelled turn under this pattern. The targeted tests establish the fix in the case where an entire timestamp is unlabelled.

## Reproduction

Compile the Python binding from this branch and load its matching Python package. The first exploratory run loaded a standalone linked-recall build that failed the combined creation-window and historical follow-up tests. The release rebuild from this branch passed both. All reported comparisons use the rebuilt library. Use the pinned local 256-dimensional model and datasets from the [session-depth replay](session_depth_results.md). The comparison reuses eight LoCoMo histories. LongMemEval S combines the first 60 eligible questions and the other 410. The 30 abstention questions are excluded.

```sh
python benchmarks/topic_probe.py /path/to/locomo10.json dev
python benchmarks/topic_probe.py /path/to/locomo10.json held --policies topic_rank
python benchmarks/mixed_episodes.py /path/to/locomo10.json held --compare-probes
python benchmarks/topic_probe.py /path/to/longmemeval_s_cleaned.json transfer --policies topic_rank
python benchmarks/mixed_episodes.py /path/to/longmemeval_s_cleaned.json transfer --compare-probes
```

Repeat both transfer commands with remainder and the mixed LoCoMo command with dev. The topic replay also reports refill counts from the same baseline. For the original sharding use four shards for held and five for remainder. Pass --shards N and --index I for each I from zero to N minus one, then sum counts.
