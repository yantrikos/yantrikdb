# More evidence after the first eight turns

Use `recall_episode(..., search_session_times=True, extended=True)` to request up to four additional turns from the same candidate pool. The MCP equivalent is `episode="extended", top_k=12`. The first eight retain their identity and order. The default selection remains unchanged.

## How the choice was made

The [original comparison](extra_turns_protocol.md) tested appending by conversation score or by pool order. Neither score-only allowance beat pool order on both datasets. The separate experiment with eight slots and 32 extra tokens for exchanges gained 48 complete LoCoMo results but lost three, and had no effect on LongMemEval S. That experiment stays in the benchmark.

After seeing the results, we tried alternating between the two orders, starting with each in turn, with and without a speaker restriction on the pool order. The opt-in version starts with conversation score. For the second and fourth additions it takes the next available candidate from the requested speaker in pool order. With no identified speaker it considers all labelled speakers. If one order runs out, it uses the other. It skips previously selected messages and any message without a speaker label. Each addition needs 1 to 256 tokens and the four together can use up to 512. The existing total text cap still applies after selection.

This is an exploratory choice on reused data. The prototype and final version agree on complete counts. The final selector also retains the original no-topic fallback. Independent validation is needed before considering any change to the default.

## Evidence retrieval

Complete requires every cited message fully visible, with up to 256 tokens per message. Any requires one. At 10 truncates the ordered selection after ten turns, matching the default MCP count limit. At 240 applies a separate whole-message text cap of 240 tokens. The last column measures actual additional text per query on average, excluding metadata. The original selection has at most eight messages. Extensions have at most twelve.

| LoCoMo comparison, 1,289 questions | Complete | Any | At 10 | At 240 | Extra tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 778 | 936 | 778 | 739 | 0 |
| Pool order, 128 | 800 | 965 | 795 | 742 | 106 |
| Score, 128 | 861 | 1,036 | 853 | 758 | 112 |
| Pool order, 512 | 802 | 972 | 795 | 742 | 119 |
| Score, 512 | 880 | 1,051 | 853 | 757 | 161 |
| Extended | 865 | 1,044 | 842 | 756 | 144 |

| LongMemEval S, 470 questions | Complete | Any | At 10 | At 240 | Extra tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 338 | 415 | 338 | 253 | 0 |
| Pool order, 128 | 360 | 422 | 359 | 255 | 119 |
| Score, 128 | 351 | 417 | 351 | 253 | 114 |
| Pool order, 512 | 363 | 424 | 355 | 255 | 346 |
| Score, 512 | 363 | 423 | 353 | 253 | 267 |
| Extended | 370 | 424 | 355 | 253 | 251 |

## Across conversations

| Subset | Questions | Original | Pool order, 512 | Score, 512 | Extended | Original → extended at 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo across sessions and days | 277 | 44 | 49 | 61 | 59 | 32 → 32 |
| LongMemEval S across sessions | 283 | 206 | 227 | 226 | 232 | 141 → 141 |
| LongMemEval S across days | 194 | 143 | 156 | 159 | 161 | 99 → 99 |

The extended selector gained 87 complete results on LoCoMo and 32 on LongMemEval S without losing any original results. The cross-day subsets gained 15 and 18 respectively. Keeping the original prefix makes these gains possible by using more context. The 240-token check found no additional cross-day completions. Most appended messages were outside the reference set. The datasets cited 165 of 5,152 additional LoCoMo messages and 62 of 1,879 additional LongMemEval S messages. These counts do not measure whether other messages help or distract an answer model.

## Reproduction

Use the matching experimental Python engine, local pinned 256-dimensional Model2Vec snapshot and source datasets from the [previous replay](inferred_day_results.md). The [comparison](extra_turns.py) shares all reads between selectors. There were three searches per question, 3,867 on LoCoMo comparison histories and 1,410 on LongMemEval S, with one local query embedding per question. On the 230 development questions extended completed 161 versus 140 originally. No answer model was used.

```sh
python benchmarks/extra_turns.py /path/to/locomo10.json dev
python benchmarks/extra_turns.py /path/to/locomo10.json held
python benchmarks/extra_turns.py /path/to/longmemeval_s_cleaned.json transfer
python benchmarks/extra_turns.py /path/to/longmemeval_s_cleaned.json remainder
```

Combine transfer and remainder by summing the counters. For the sharded comparison run held with `--shards 4` and remainder with `--shards 5`, supplying each zero-based `--index` and summing across indices.
