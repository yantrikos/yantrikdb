# Increasing an eight-turn text budget

A caller using a 240-token cap can keep the same messages and spend a little more on skipped turns. With 272 tokens this recovered 15 complete results on LoCoMo and 10 on LongMemEval S. With 304 tokens the gains were 27 and 31. Neither increase dropped a previously returned turn. The 240-token cap is a benchmark setting. Ordinary episode recall has no total text cap unless the caller supplies one.

## Use

```python
hits = recall_episode(
    db, query, namespace="team", count_tokens=count_tokens,
    search_session_times=True, keep_text_tokens=240, max_text_tokens=272,
)
```

The equivalent MCP options are `episode="session"`, `episode_keep_tokens=240` and `episode_tokens=272`. The original 240-token pass skips any message that does not fit. The second pass revisits only those skipped messages in order, with the remaining space up to the new total. Both passes use the same ordered results and token counts. Metadata and wrappers are outside the budget. The setting adds no database reads, embeddings or result slots. When all eight already fit, widening the cap has no effect.

The prefix guarantee applies to the ordinary smaller-cap selection for the same candidates, order, tokenizer and result limit. It does not preserve a snapshot across database changes or recursively reconstruct earlier two-pass requests. Choose one smaller reference cap and retain it when comparing wider caps. Different wider caps can return different additions.

## Results with a preserved 240-token prefix

Complete means all reference messages returned in full. Multi-day requires evidence from more than one calendar day in the source history. Mean extra tokens count actual additional message text across all questions. The columns use the eight LoCoMo comparison histories (1,289 questions, 277 multi-day) and LongMemEval S (470 questions, 194 multi-day).

| Total cap | LoCoMo complete | Multi-day | Mean extra tokens | LongMemEval S complete | Multi-day | Mean extra tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 240 | 739 | 32 | 0 | 253 | 99 | 0 |
| 248 | 744 | 33 | 3.4 | 256 | 99 | 5.7 |
| 256 | 751 | 34 | 7.0 | 259 | 102 | 11.4 |
| 272 | 754 | 36 | 12.8 | 263 | 104 | 24.1 |
| 304 | 766 | 39 | 22.3 | 284 | 115 | 54.4 |

## What happens if we just raise the cap?

An earlier long turn can now fit and displace later short ones. The paired counts below compare each single-pass result with the ordinary 240-token selection.

| Cap | LoCoMo complete | Gained / lost | LongMemEval S complete | Gained / lost |
| --- | ---: | ---: | ---: | ---: |
| 248 | 745 | 8 / 2 | 256 | 8 / 5 |
| 256 | 756 | 19 / 2 | 263 | 18 / 8 |
| 272 | 758 | 22 / 3 | 273 | 30 / 10 |
| 304 | 768 | 30 / 1 | 275 | 42 / 20 |

At 272, ordinary packing recovered more complete results overall. Preserving the prefix protects specific answers already supported by the smaller result. At 304, preserving the prefix also yielded more complete LongMemEval S results overall.

## Other approaches

The [protocol](small_budget_protocol.md) separates the selector's internal allowance from the final text limit. Without a total cap we used the previous display metric of up to 256 tokens per turn. A single additional exchange required a score lead greater than four and preserved the first three positions. Giving it 0, 8, 16 or 32 tokens raised LoCoMo completion from 778 to 778, 781, 787 or 800 respectively. All four runs stayed at 338 on LongMemEval S. Allowing removal of up to two turns lacking topic or context matches without extra credit recovered two LoCoMo completions but lost one previously supported any-evidence result. Neither change transferred to both datasets.

With a fixed 240-token cap, packing the eight in conversation score order reached 767 on LoCoMo (31 gained, three lost) and 251 on LongMemEval S (37 gained, 39 lost). At 272 it reached 773 and 273, with one and 31 losses. Packing the extended selection in its normal order and truncating to eight returned 758 and 273 at 272, with three and ten losses.

A final control preserved the 240-token prefix, then tried all eligible pool messages by score before the skipped originals. At 272 it reached 757 and 264 with zero losses, using 17.8 and 43.2 extra tokens on average. At 304 it reached 779 and 289 using 27.0 and 73.9 additional tokens. Actual spend can increase by more than the cap change when filling previously unused space. That control can introduce messages outside the original eight. It remains experimental. The implemented option only revisits already selected turns.

## Reproduction

Use the matching Python engine and the pinned 256-dimensional local Model2Vec snapshot from the [extra-turn comparison](extra_turns_results.md). The [replay](small_budget.py) checks the implementation against a separate construction of the preserved prefix at each cap. An independent run from fresh engine searches reproduced all counters from the cached candidates across development, comparison and transfer. These are reused histories. The metric measures message retrieval and cannot establish answer quality.

```sh
python benchmarks/small_budget.py /path/to/locomo10.json dev
python benchmarks/small_budget.py /path/to/locomo10.json held
python benchmarks/small_budget.py /path/to/longmemeval_s_cleaned.json transfer
python benchmarks/small_budget.py /path/to/longmemeval_s_cleaned.json remainder
```

Sum the counters across transfer and remainder. For parallel runs use `--shards 4` for held and `--shards 5` for remainder, with each zero-based `--index` once.
