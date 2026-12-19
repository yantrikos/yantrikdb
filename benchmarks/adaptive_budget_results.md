# Adaptive episode text budgets

The opt-in adaptive mode preserved the ordinary 240-token response and recovered 40 more complete results in 1,759 comparison questions. It expanded 328 responses. Compared with widening the original selection to 272 tokens, it completed 15 more questions while spending 8,823 fewer text tokens in total. A fixed 304-token allowance still produced more complete results overall.

## Use

```python
hits = recall_episode(
    db, query, namespace="team", count_tokens=count_tokens,
    search_session_times=True, adaptive=True,
)
```

The MCP equivalent is `episode="adaptive"` with an explicit namespace. Leave the existing modes in place if the response needs a different trade-off. Adaptive and extended are separate options.

The selector first packs the ordinary session results at 240 text tokens. If any of the eight slots remain open, it considers missing turns from the same pool in descending conversation score, breaking ties by pool position. An eligible turn must match the topic directly or through a trusted adjacent turn. Its score must reach 80% of the strongest eligible score, even if the strongest turn is already visible. The score combines pool rank, weighted term matches, conversational context and speaker cues. The threshold does not estimate answer confidence. The selector skips any turn that cannot fit under the 304-token ceiling. All selected turns remain whole.

Set `max_text_tokens` to change the total cap. The first pass uses the smaller of 240 and the total unless `keep_text_tokens` is also supplied. The prefix guarantee assumes the same ordered candidates and tokenizer. Text limits exclude metadata and wrappers. The additional pass reuses the eligible scores and token counts. It requires no new searches or embeddings.

## Complete evidence and cost

The [protocol](adaptive_budget_protocol.md) selected two thresholds on 230 development questions. Both passed the transfer criteria. The implementation uses the cheaper one. The table reports complete evidence, questions with at least one reference, complete evidence across days, mean additional text tokens per question compared with 240, and the number of expanded responses. Counts use full message IDs, with no clipping.

Fixed rows use [prefix-preserving packing](small_budget_results.md) over the original eight. Pool controls can fill slots from the full candidate pool by conversation score, then revisit skipped originals. Their advantage includes access to additional candidates. The adaptive variants also use the full pool and stop at the stated score threshold.

| LoCoMo, 1,289 questions | Complete | Any | Across days / 277 | Mean extra tokens | Expanded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 240 | 739 | 902 | 32 | 0 | 0 |
| Fixed 272 | 754 | 913 | 36 | 12.82 | 489 |
| Pool 272 | 757 | 920 | 36 | 17.79 | 595 |
| Fixed 304 | 766 | 929 | 39 | 22.33 | 594 |
| Pool 304 | 779 | 940 | 44 | 26.99 | 601 |
| Adaptive 67% | 768 | 934 | 40 | 13.11 | 306 |
| Adaptive 80% | 759 | 928 | 36 | 7.60 | 176 |

| LongMemEval S, 470 questions | Complete | Any | Across days / 194 | Mean extra tokens | Expanded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 240 | 253 | 370 | 99 | 0 | 0 |
| Fixed 272 | 263 | 380 | 104 | 24.10 | 257 |
| Pool 272 | 264 | 380 | 104 | 43.15 | 456 |
| Fixed 304 | 284 | 390 | 115 | 54.40 | 413 |
| Pool 304 | 289 | 391 | 118 | 73.85 | 467 |
| Adaptive 67% | 280 | 390 | 112 | 33.37 | 254 |
| Adaptive 80% | 273 | 386 | 110 | 19.65 | 152 |

## Trade-offs

The 80% policy preserved all baseline turns. Compared with fixed 272 it gained 13 complete LoCoMo cases and lost eight. On LongMemEval S it gained 18 and lost eight. Compared with fixed 304 the corresponding counts were eight gained and 15 lost, then eight gained and 19 lost. Extra text totaled 19,027 tokens versus 27,850 for fixed 272, a 31.7% reduction in additional text or 2.2% of total response text. The adaptive ceiling is higher than 272 and an individual query may cost more. Use an explicit ceiling where that matters.

LoCoMo references cited 38 of 190 appended turns. LongMemEval S references cited 37 of 163. Uncited context can help or distract. These are reused histories and no answer model was evaluated. The measurements cannot establish accuracy on new conversations.

## Reproduction

Use the matching Python package, local 256-dimensional Model2Vec snapshot and source files from the [small-budget comparison](small_budget_results.md). The [replay](adaptive_budget.py) checks the ordered indices from the implementation against an independent selector for every question. The fresh run reproduced the cached candidate metrics across all 11 shards.

```sh
python benchmarks/adaptive_budget.py /path/to/locomo10.json dev
python benchmarks/adaptive_budget.py /path/to/locomo10.json held
python benchmarks/adaptive_budget.py /path/to/longmemeval_s_cleaned.json transfer
python benchmarks/adaptive_budget.py /path/to/longmemeval_s_cleaned.json remainder
```

Sum the counters across transfer and remainder. The parallel run used `--shards 4` for held and `--shards 5` for remainder with each zero-based `--index` once.
