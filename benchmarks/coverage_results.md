# How much does a conversation date help?

On LoCoMo, knowing the correct calendar day brought complete retrieval from 734 to 944 of 1,012 questions tied to a single timestamp. That leaves 68 incomplete even with the right day. Without a supplied date, the current system completed just 44 of 277 questions requiring evidence from multiple sessions. These tasks measure different abilities.

## Supplying a correct time

These are ideal hints derived from the references. They measure what a caller can gain by providing the right creation time. They do not measure automatic date recognition. Only questions whose references all share one timestamp qualify. The day uses the calendar clock recorded by the dataset. The week spans 3.5 days on either side of the timestamp, clipped at the end of the history. This differs from searching the most recent week. Multiple sessions can share a timestamp.

| Dataset | Time supplied | Complete | Gained / lost vs none | Any evidence | Text tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| LoCoMo, 1,012 | None | 734 | 0 / 0 | 761 | 239,444 |
| | Centered week | 928 | 196 / 2 | 945 | 242,965 |
| | Calendar day | 944 | 211 / 1 | 959 | 246,070 |
| | Exact timestamp | 944 | 211 / 1 | 959 | 246,070 |
| LongMemEval S, 188 | None | 133 | 0 / 0 | 142 | 148,721 |
| | Centered week | 140 | 7 / 0 | 149 | 151,261 |
| | Calendar day | 144 | 12 / 1 | 151 | 155,163 |
| | Exact timestamp | 155 | 22 / 0 | 159 | 161,840 |

Complete means every cited message is fully visible among eight results, with up to 256 tokens per message. Any means at least one is fully visible. The token totals reflect actual displayed lengths. Each time window changes the original eight and therefore its text allowance. The single-timestamp LongMemEval S subset includes questions citing multiple sessions at the same timestamp. The day comparison was added after seeing the week and timestamp results. All earlier aggregate counts matched on the rerun.

## What fails without a supplied date?

The table partitions misses for the original two-probe policy. First check if a whole session is absent from the candidate pool. Next check for a missing reference turn in a represented session. If all evidence is present, check for an oversized message, a conflict with keeping the first three hits, and then a text budget shortfall even with the cheapest available fillers. No prefix conflicts occurred. The final column counts remaining misses where an ideal selector might still succeed.

| Questions | Complete | Session absent | Turn absent | Over 256 | Budget | Selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo, 1,289 | 778 | 74 | 246 | 0 | 27 | 164 |
| Across sessions, 277 | 44 | 63 | 128 | 0 | 14 | 28 |
| LongMemEval S, 470 | 338 | 5 | 39 | 29 | 0 | 59 |
| Across sessions, 283 | 206 | 4 | 24 | 1 | 0 | 48 |

On the LoCoMo cross-session subset the optimistic ceiling is 72 of 277 at the current pool and budget. The corresponding LongMemEval S ceiling is 254 of 283. This assumes a selector can see the labels and use even lexically ineligible fillers. No deployed selector has that information. An improved first search has more room to help on LoCoMo. Choosing among already retrieved messages matters more on LongMemEval S.

## Complementary selection

The [development choice](coverage_protocol.md) replaces the second timestamp search with a topic query, then permits one exchange in the last five slots to cover additional question terms. Compare with that topic pool alone and the original policy. The topic query needs one extra local embedding. All methods keep the original three leading hits and the original eight-hit text allowance. No method uses evidence labels to select messages in this comparison.

| Dataset | Policy | Complete | Gained / lost | Any | All sessions represented | Cross-session complete |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | Original | 778 | 0 / 0 | 936 | 998 | 44 |
| | Topic pool | 775 | 6 / 9 | 933 | 1,012 | 44 |
| | Topic pool and term coverage | 776 | 7 / 9 | 933 | 1,012 | 44 |
| LongMemEval S | Original | 338 | 0 / 0 | 415 | 419 | 206 |
| | Topic pool | 337 | 1 / 2 | 416 | 422 | 204 |
| | Topic pool and term coverage | 336 | 1 / 3 | 415 | 421 | 204 |

Keep complementary selection experimental. Showing a message from the right session frequently fails to surface the specific turn needed. The next comparison should try retrieving separate clues independently, especially for questions spanning sessions.

## Reproduction

Use the local Python release binding and pinned 256-dimensional encoder described in the [topic replay](topic_probe_results.md). Data were reused. The comparison covers eight LoCoMo histories and all 470 non-abstention LongMemEval S questions. No answer model was used. The results cannot establish human-equivalent memory, factual answer quality or reliable abstention.

```sh
python benchmarks/coverage_replay.py /path/to/locomo10.json dev
python benchmarks/coverage_replay.py /path/to/locomo10.json held --policies topic_words
python benchmarks/coverage_replay.py /path/to/longmemeval_s_cleaned.json transfer --policies topic_words
python benchmarks/coverage_replay.py /path/to/longmemeval_s_cleaned.json remainder --policies topic_words
```

For sharded runs use four shards for held and five for remainder. Set --shards N and run every --index from zero to N minus one. Sum counts across shards. Combine transfer and remainder for LongMemEval S.
