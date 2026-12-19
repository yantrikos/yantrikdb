# Associative recall from a single cue

## Explicit links

The [controlled test](associative_protocol.md) compares main at `2e64f7c5` with the standalone fix at `5b605d8f`. Each cell counts queries out of 36. Success requires the cue, event, person and current plan together in four results. The three figures in each cell are ordinary recall, one hop and three hops in that order.

| Store | Complete before | Complete after | Superseded labelled active before | Superseded labelled active after |
| --- | --- | --- | --- | --- |
| Isolated | 36 / 12 / 12 | 36 / 36 / 36 | 0 / 24 / 24 | 0 / 0 / 0 |
| Cue domain only | 0 / 12 / 12 | 0 / 12 / 36 | 0 / 24 / 24 | 0 / 0 / 0 |
| 80 distractors | 0 / 6 / 6 | 0 / 12 / 12 | 0 / 22 / 22 | 0 / 0 / 0 |

The current-only policy now applies to linked records. Each replacement costs a hop. A direct link to a plan followed by two changes needs three hops to reach the latest plan. A shorter path can still deliver that plan via ordinary recall. The original relevance filters can be crossed by design. No result from the other namespace appeared. Legacy reads retain the previous plan with its superseded status.

In the busy store, three-hop results containing the current plan rose from 7 to 15. Results containing unrelated inventory also rose from 16 to 24 as stale records left the list. The fixture reuses the same event and distractors, so the counts characterize this mechanism only.

In a separate MCP smoke test with a temporary store and an unchanged MCP checkout at `64ea870`, the same graph call returned a replaced hall as active at one and two hops before the fix. After switching the native binding it returned only the cue, current hall and coordinator at zero, one and two hops.

## Exploratory prioritization

On the fixed build, take the first four from a three-hop request for up to 54 results. Compare with keeping the seed and moving its support targets, following up to two replacements, ahead of other hits in the same pool. Request depth affects retrieval, so the score baseline here differs from the four-result calls above.

* With clean links, complete results rose from 6 to 21 of 36.
* Adding one misleading support link raised complete results from 6 to 19 under promotion, but the misleading record appeared 14 times versus zero. Falling back to score order above three targets avoided those 14 errors and lost the gains.
* After forgetting the newest plan in the misleading fixture, the forgotten ID never appeared in the four slots. The previous plan can become active again when its superseding link breaks. Score order, promotion and the three-target guard returned such a plan 8, 16 and 8 times. A fourth variant checked broken links, withheld the affected predecessor and disabled promotion on a lost link. Predecessor appearances fell to zero but unrelated inventory appeared in all 36 cases.

These ranking and deletion experiments remain in the benchmark. Forgetting a replacement alone does not establish the user's intended current plan.

## Automatic association without saved links

These exploratory runs reuse all ten histories of the pinned LoCoMo snapshot. Of 1,986 questions, 446 are adversarial, 4 lack evidence, 9 have unresolved IDs and 8 require over eight turns. Of the 1,519 eligible questions, 318 cite messages across multiple sessions. Measurements concern fully visible reference turns, without an answer model or judge.

From the top 40, keep seven results. Replace the eighth with the first lower-ranked turn from another session than the top hit that shares a query term and two rare nonquery terms with that hit. Terms have at least four characters. Rare terms appear in at most 5% of the history's turns. The control substitutes rank nine on exactly the same triggers. The rule fired 466 times overall and 100 times on cross-session questions.

| Selection | All evidence, 1,519 | All evidence, 318 cross-session | At baseline token spend, 1,519 | At baseline token spend, 318 |
| --- | ---: | ---: | ---: | ---: |
| First eight | 798 | 31 | 798 | 31 |
| Rank nine control | 795 | 32 | 792 | 31 |
| Automatic association | 795 | 33 | 790 | 30 |

The normal cap is eight turns of up to 256 tokens each. The stricter comparison also limits the total to what the original eight used for that question. Automatic association gained five complete cases and lost eight overall, with zero gains and eight losses under the stricter comparison. Keep it disabled.

Of 287 cross-session misses, 231 lacked at least one required turn in the top 40. Of the 56 remaining misses, only seven could be completed by a perfect cross-session choice for slot eight at baseline token spend. This diagnostic uses labels after retrieval.

## Candidate coverage and ranking

Compare the first 40 results, an independent top-80 call, and the original 40 supplemented with adjacent turns. For each hit in rank order, add the immediately preceding and following messages in that session, skipping duplicates and stopping at 80. This uses the dataset's ordered sessions. Pool coverage only asks whether all required IDs are available before ranking.

| Candidates | All IDs present, 1,519 | All IDs present, 318 cross-session |
| --- | ---: | ---: |
| Top 40 | 1,029 | 87 |
| Top 80 | 1,134 | 118 |
| Top 40 plus adjacent turns | 1,170 | 112 |

Against top 80, adding adjacent turns gained 100 and lost 64 cases overall. Across sessions it gained 17 and lost 23. Two runs gave the same counts.

For a separate end-to-end retrieval check, preserve the original first four results and use the existing temporal benchmark's lexical scorer to select four more from each pool. Insert any missing protected IDs at the front before capping at 80.

| Eight results | Complete | Complete across sessions | Complete at baseline spend | Across sessions at baseline spend |
| --- | ---: | ---: | ---: | ---: |
| Original order | 798 | 31 | 798 | 31 |
| Rerank 40 | 788 | 28 | 764 | 25 |
| Rerank 80 | 782 | 29 | 760 | 21 |
| Rerank 40 plus adjacent | 789 | 28 | 765 | 23 |

Adjacent turns plus reranking gained 54 and lost 63 complete cases against original order. Restricting tokens to baseline spend widened that gap to 39 gains and 72 losses. The larger pool provides more evidence for a future selector. Enabling this particular ranking rule would reduce recall. A useful next test is to retrieve separate parts of a multi-session question independently and select complementary evidence under the same token cap.

## Reproduction

Use separate release Python bindings with the bundled 64-dimensional model offline. Run the synthetic replay once per binding with fresh output paths. Use the fixed binding for the remaining probes. The LoCoMo scripts check the snapshot hash in `temporal_expansion.py`. Install `tiktoken` with the `cl100k_base` encoding available locally. No corpus or per-query output is included here.

```sh
python benchmarks/associative_recall.py replay.jsonl
python benchmarks/associative_priority.py
python benchmarks/associative_implicit.py /path/to/locomo10.json
python benchmarks/associative_pool.py /path/to/locomo10.json
python -m unittest discover -s benchmarks -p "test_*.py"
```

The standalone fix passed formatting, Clippy with warnings capped, and the Rust workspace suite (2,745 passed, 19 ignored). The integration branch also passed 56 focused Rust tests alongside the date, history and follow-up changes. The benchmark suite passed 15 tests.
