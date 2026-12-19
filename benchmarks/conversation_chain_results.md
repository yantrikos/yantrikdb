# Following a conversation clue and using more of the available text budget

The extra search found missing evidence but seldom surfaced it in the final eight. Keep it experimental. An alternative using only existing candidates improved completion on both datasets. It keeps the adaptive response first, then appends up to four whole topic matches in score order within the same 304-token ceiling.

## Opt-in use

```python
hits = recall_episode(
    db, query, namespace="team", count_tokens=count_tokens,
    search_session_times=True, adaptive=True, extended=True,
)
```

The equivalent MCP arguments are `episode="adaptive_extended"` and `top_k=12` with the query and namespace. The first pass packs at 240 tokens and the original adaptive selection may fill remaining slots with strong matches. The final pass skips already selected turns, adds at most four and charges each against the remaining total, up to 256 tokens per addition. It keeps the speaker, topic and adjacency checks from conversation scoring, dropping the adaptive 80% threshold only for the final additions. No extra searches or embeddings are required. Text budgets exclude metadata and wrappers. Existing modes remain unchanged when used individually.

## Results at a common 304-token ceiling

Complete requires every reference turn in full. Any requires at least one. Days counts complete questions with references on more than one source calendar day. At 10 applies the default MCP result count. Mean text covers all questions, including unchanged responses.

| LoCoMo, 1,289 questions | Complete | Any | Days / 277 | At 10 | Mean text tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 759 | 928 | 36 | 759 | 216.89 |
| Extended with cap | 816 | 995 | 45 | 811 | 286.87 |
| Continue at 80% | 786 | 967 | 38 | 786 | 227.38 |
| Outside anchor session | 790 | 968 | 47 | 789 | 286.57 |
| Alternate score and speaker | 824 | 1,003 | 48 | 820 | 293.56 |
| Combined, score order | 829 | 1,006 | 48 | 828 | 288.72 |

| LongMemEval S, 470 questions | Complete | Any | Days / 194 | At 10 | Mean text tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 273 | 386 | 110 | 273 | 238.34 |
| Extended with cap | 275 | 377 | 106 | 275 | 289.24 |
| Continue at 80% | 273 | 386 | 110 | 273 | 238.34 |
| Outside anchor session | 289 | 391 | 118 | 289 | 291.73 |
| Alternate score and speaker | 289 | 391 | 118 | 289 | 295.15 |
| Combined, score order | 289 | 391 | 118 | 289 | 292.80 |

The combined mode preserved every adaptive turn and recovered 70 and 16 complete results respectively. Relative to capped extended mode, it gained 24 and lost 11 LoCoMo cases, then gained 36 and lost 22 LongMemEval S cases. Its average additional text relative to adaptive was 67.2 tokens across both sets. It appended 2,607 and 623 messages respectively. Only 116 and 22 of those were cited. Uncited messages may be useful context or distractions. The [development choice](turn_limit_protocol.md) was frozen before the comparison runs.

## What an extra search bought

The [association replay](conversation_chain.py) tests the [one-search protocol](conversation_chain_protocol.md). The anchor is the strongest eligible visible turn. Existing fills spare slots from outside its session. Topic additionally searches using the question's content words. Expand adds up to three distinctive anchor terms. Remaining removes topic words already covered by the anchor. New messages must come from another session. All preserve adaptive results.

Pool counts questions with all references among candidates. Eight counts complete results within eight turns and 304 tokens. New counts those eight-turn completions that require a reference missing from the original pool. Page separately adds up to four turns with 256 **additional** tokens to the adaptive result. The page can exceed 304 total and is a diagnostic only.

| Dataset | Method | Pool | Eight | New | Page | Multi-day pool | Multi-day eight | Multi-day page |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | Existing | 969 | 766 | 0 | 818 | 86 | 42 | 56 |
| | Topic | 1,008 | 765 | 0 | 822 | 111 | 41 | 63 |
| | Expand | 1,008 | 765 | 0 | 822 | 111 | 41 | 63 |
| | Remaining | 999 | 765 | 0 | 825 | 104 | 41 | 64 |
| LongMemEval S | Existing | 426 | 289 | 0 | 332 | 176 | 118 | 145 |
| | Topic | 429 | 289 | 0 | 331 | 178 | 118 | 144 |
| | Expand | 435 | 289 | 0 | 330 | 181 | 118 | 143 |
| | Remaining | 436 | 290 | 2 | 333 | 180 | 117 | 143 |

Expanding from the anchor recovered 58 previously absent reference messages from other days among multi-day LoCoMo questions. None reached the eight-turn result. The corresponding LongMemEval S counts were seven and zero. Remaining won two complete cases and lost one relative to existing on LongMemEval S, including a loss across days. Neither method met the criteria for enabling a second query.

Each search variant required one additional top-40 read and local query embedding when an anchor and prompt were available. The diagnostic ran that step on 1,278 LoCoMo questions and all 470 LongMemEval S questions. Skipping full responses would leave 505 and 469 potential follow-up calls respectively. Duplicate calls were shared across variants in the replay.

## Reproduction

Use the matching experimental Python engine with the pinned 256-dimensional local model, tokenizer and data from the [adaptive comparison](adaptive_budget_results.md). Run each replay on each split.

```sh
python benchmarks/conversation_chain.py /path/to/locomo10.json dev
python benchmarks/conversation_chain.py /path/to/locomo10.json held
python benchmarks/conversation_chain.py /path/to/longmemeval_s_cleaned.json transfer
python benchmarks/conversation_chain.py /path/to/longmemeval_s_cleaned.json remainder
```

Repeat with [turn_limit.py](turn_limit.py). Combine transfer and remainder counters. For parallel runs use four shards for held and five for remainder, setting `--shards` and each zero-based `--index`. The wider response replay compared the ordered IDs with the implementation on every question. All 11 fresh shards reproduced the cached candidate metrics. These histories were used in prior experiments. The results measure retrieval without evaluating an answer model.
