# What time windows add to recall

Keep global retrieval as the default. When a caller knows the day, restricting the search to that day is worth testing in the product. On the 170 single-support questions, a correct day supplied from the labels recovered 169 supporting sessions in the top five, compared with 160 globally. This measures the value of accurate timing information. It says nothing about how well a model can infer dates.

## Method

The public LongMemEval-S cleaned dataset contained 470 answerable questions and 30 abstention cases. Each question used a separate in-memory store with at most 616 turns. The experiment indexed turn text and used the original session dates shifted to preserve their age at question time. The binding was a Windows release build of bc239cc0, using the bundled 64-dimensional model, with reinforcement disabled. This is a retrieval diagnostic. There was no answer generator or judge.

Each method could return five distinct conversation sessions. A hit means at least one turn from a labeled session was surfaced, even if that particular turn lacked the answer. Three questions needed more than five sessions. We counted both partial and complete coverage and kept them separate from the question of whether a downstream reader could answer correctly.

| Method | At least one session | All required sessions | Support hits out of 890 | Median retrieval ms |
| --- | ---: | ---: | ---: | ---: |
| Global top 20 turns in engine order | 455 | 397 | 788 | 5.49 |
| Same 20 turns sorted by score | 453 | 409 | 805 | 5.49 |
| Preserve first, then sort by score | 453 | 409 | 805 | 5.49 |
| Preserve three sessions, then sort by score | 454 | 407 | 802 | 5.49 |
| Global top 80 in engine order | 457 | 399 | 792 | 11.43 |
| Global top 80 sorted by score | 453 | 410 | 808 | 11.43 |
| Seven-day lower bound | 294 | 199 | 448 | 5.24 |
| Progressive widening | 451 | 392 | 788 | 16.33 |
| Four disjoint time periods pooled by score | 453 | 409 | 806 | 16.88 |
| First three global sessions, then time periods | 454 | 407 | 803 | 22.39 |

Time periods covered up to 7 days, 7 to 30 days, 30 to 90 days and older history, with 20 candidate turns per period. Widening stopped if there were five sessions and the best two turn scores differed by at least 0.1. That exploratory rule stopped early on 45 questions, losing evidence on 17 of those compared with searching all periods. The raw scores are uncalibrated across calls. Timing measures warm binding calls, summed for multi-call methods. It excludes embedding the question, postprocessing, network time and answer generation. Four workers ran independent questions.

## What changed the conclusion

Pooling four windows recovered more evidence than the original global order. Sorting the same global results by score recovered almost the entire gain. On 469 of 470 questions the four periods and the rescored global pool found the same number of labeled sessions. Holding the first global result did not change aggregate coverage. Keeping three protected more single-support cases at a cost in overall coverage. The score-only policy also lost the last supporting session on four questions that the original order could answer at the session level. No automatic change to ranking or time routing follows from this sample.

In 69 histories, at least one session was later than the recorded question timestamp. The primary analysis retained every provided turn, including later turns in the most recent band. Restricting analysis to the other 401 histories gave 336 complete recoveries globally, 347 after sorting by score, 347 from the four periods, 331 with progressive widening and 153 from a seven-day window. All 170 single-support questions remained in this subset.

## Reproduce

Use a fresh output path and the public file with SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. The final numeric argument caps the number of questions per category.

```sh
python benchmarks/temporal_replay.py longmemeval_s_cleaned.json results.jsonl 500
python benchmarks/summarize_temporal_replay.py results.jsonl longmemeval_s_cleaned.json
```

The controls were added after the initial trial. The results are exploratory. A deployment decision needs an independent set of real queries with answer-bearing spans, stale revisions, absent answers, and a latency budget.

## Large-store regression

Run `python benchmarks/window_reach.py` with the target release binding. This separate test bypasses keywords, sets importance below the fallback threshold and puts one weak vector inside a two-second window. All decoys score higher by similarity but have a creation time one day later. The 470 public question histories were too small to exercise this failure.

At 101 rows the creation and event windows both worked on main 2e64f7c5. At 10,001 and 11,001 rows the global vector pool excluded the target, so a creation-only search missed it. Event-only and combined bounds still worked. The local change recovers the target at both sizes, also at an exact timestamp. Domain, source, type and disjoint date controls return no rows.

The local branch adds a bounded lookup over the creation-time index for a capped query with no namespace or event filter. It reuses the in-memory vector scan to recover eligible rows missing from the initial candidate pool. It does not bypass the global search or change the public date parameters. If more rows fall inside the interval than the candidate budget permits, it discards the entire supplemental list and keeps the existing behavior. The limit applies before the other eligibility filters. This is a correctness improvement for selective windows, with no measured latency benefit. Named namespaces and explicit event bounds keep their existing retrieval paths.
