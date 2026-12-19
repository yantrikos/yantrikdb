# When should recall widen the search window?

Keep global search for an unspecified date. On the eight reserved [LoCoMo conversations](https://github.com/snap-research/locomo), the most recent week filled eight slots on every question. Stopping there lost 611 complete cases and gained 12 compared with global recall. Explicit user-supplied bounds remain useful. This experiment tested automatic calendar routing in the absence of such bounds.

## Held-out results

[Protocol](temporal_expansion_protocol.md) pinned at cbd452d7 and implementation at 74ac0dcf. The first two conversations were used for development. We ran retrieval once on the other eight. Of their 1,682 questions, 1,289 were eligible, 375 adversarial, eight had unresolved references, eight needed more than eight messages and two lacked references. Complete means every referenced message fit in full within eight slots and 256 tokens per message. Any means at least one was fully shown. Original budget caps each policy at the number of tokens Global used on that question. Older means at least one required message was over 90 days old.

| Policy | Complete | Won / lost vs Global | Original budget | Any | Lost last reference | Older / 714 | Mean tokens | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 678 | 0 / 0 | 678 | 836 | 0 | 311 | 236.2 | 7.51 |
| First full window | 79 | 12 / 611 | 76 | 109 | 744 | 0 | 219.1 | 4.11 |
| Protected bands | 670 | 42 / 50 | 652 | 827 | 65 | 301 | 251.4 | 24.48 |
| Global depth | 671 | 43 / 50 | 649 | 826 | 68 | 304 | 251.3 | 7.57 |

Protected bands kept the first four global results. The other four came from rescoring a pool with an average of 11.71 candidates outside the global top 40. The four extra searches recovered 19 older cases and lost 29 relative to Global. Against identical rescoring of just the global pool, the bands gained 11 complete cases and lost 12 overall. The predeclared promotion criteria failed.

| Conversation | Eligible | Global | First full | Bands | Depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| conv-41 | 152 | 80 | 16 | 76 | 77 |
| conv-42 | 195 | 100 | 19 | 98 | 100 |
| conv-43 | 177 | 98 | 7 | 99 | 99 |
| conv-44 | 123 | 58 | 4 | 61 | 61 |
| conv-47 | 149 | 77 | 6 | 76 | 76 |
| conv-48 | 190 | 105 | 8 | 101 | 102 |
| conv-49 | 148 | 80 | 12 | 79 | 76 |
| conv-50 | 155 | 80 | 7 | 80 | 80 |

The adjusted two-sided sign-flip p-values comparing Protected bands with Global, First full and Global depth were 0.9844, 0.0234 and 1.0. Only eight conversation units contributed. On the separate 230 eligible development questions, complete counts in table order were 120, 15, 117 and 117.

All methods returned hits on all 375 adversarial questions. In table order they surfaced at least one listed reference on 229, 36, 245 and 246. Overlap alone cannot diagnose false answers. This study used message text and speaker names only, with no model reading the answers, no image input and no judge. It does not produce a BEAM score. Session dates approximate save time and all questions use the end of the conversation as the reference time. The data do not test a user explicitly asking about the last week.

## Reproduction and limits

Use Python 3.11+, tiktoken with cl100k_base and the local release binding of a8b61d6c (bundled 64-dimensional model). The [source fingerprint and policies](temporal_expansion_protocol.md) are fixed. Use fresh output filenames. The scoring script rejects missing, duplicated or out-of-order rows. To recompute the table from cached files, run just the score commands.

```sh
python -m unittest discover -s benchmarks -p test_temporal_expansion.py
python benchmarks/temporal_expansion.py locomo10.json dev dev.jsonl
python benchmarks/temporal_expansion_score.py locomo10.json dev dev.jsonl
python benchmarks/temporal_expansion.py locomo10.json held held.jsonl
python benchmarks/temporal_expansion_score.py locomo10.json held held.jsonl
```

Timings sum local engine calls and lexical selection where applicable. They exclude ingestion, embedding the question, building term statistics, assembling the candidate pool and network costs. Policies share the same global call and run in fixed order. These figures do not predict production latency. The full historical upper bound on Global makes the time predicate consistent across policies. Global is one call, First full needed one here, Protected bands used five and Global depth used one. Future experiments should test an independent signal that the selected messages actually answer the question before considering early stopping.
