# What went wrong in saved interval answers?

The next experiment should connect each date to a specific event and message before calculating elapsed time. Date arithmetic alone would have accepted seven answers that used a different pair from the source review. Checking that the two dates occurred somewhere in the retrieved text would also have accepted all seven.

## Answer consistency

We checked both reader policies in the September 2026 BEAM confirmation. A used the original answer instructions. B asked for explicit values. Each policy supplied three answers to each of the same 40 temporal questions. Counts below are draws, not independent questions.

| Check against dates in the answer | A / 120 | B / 120 |
| --- | ---: | ---: |
| Exact elapsed days or equivalent weeks | 2 | 51 |
| One day more, explicitly inclusive | 0 | 2 |
| One day more, convention unspecified | 0 | 1 |
| Quantity without a usable pair of dates | 98 | 47 |
| No recognized day or week quantity | 16 | 15 |
| Multiple, mixed or ambiguous quantities | 4 | 4 |

B made 54 intervals checkable under this parser. Of those, 51 matched elapsed time. A made only two checkable, so comparing accuracy percentages would be misleading. We revised the parser after inspecting a compound month-and-day answer. Its residual days alone cannot represent the total interval. The diagnostic skips such claims.

## Comparison with named evidence

The [review plan](interval_review.md) uses an existing manual audit of 14 questions selected for persistent failures on at least one B rubric item. Both dates were explicit in the named evidence for 13. Calendar subtraction reproduced all 13 reviewed elapsed counts. We left the remaining question unassessed on both arms.

| Comparison on 13 questions | A / 39 | B / 39 |
| --- | ---: | ---: |
| Both reviewed dates and exact elapsed time | 0 | 6 |
| Both reviewed dates and one more day | 0 | 3 |
| Different date pair | 1 | 7 |
| Neither date stated, duration matches elapsed time | 22 | 11 |
| Neither date stated, other duration | 14 | 9 |
| Neither date stated, no recognized quantity | 2 | 3 |

The seven different B pairs span five questions. All seven match the elapsed time between their own dates. A separate, post-hoc check verified the saved request body hash for each of 240 answers and searched only the retrieved memory section. Both dates appeared in that larger section in every one of the seven cases. At least one was absent from the named evidence for each. This is a possible mix-up between events. Presence does not establish that the reader used a particular message. A benchmark reference can also omit relevant material.

The original and revised instructions each left some answers without either endpoint despite matching the reviewed duration. This happened on all three draws of seven questions for A and three for B. Those answers may omit information the rubric requires. The subset was selected using B failures, so it cannot measure the effect of switching policies.

## Reproduce locally

Use the original confirmation reader ledger, its sibling directory of request bodies and the previously saved manual operand audit. The diagnostic pins both inputs, checks every temporal draw and joins the reviewed B answers by exact text. It emits aggregate counts. Omitting the optional bodies directory skips the additional delivery check.

```sh
python -m unittest discover -s benchmarks/amb -p test_interval_review.py
python benchmarks/amb/interval_review.py READER_LEDGER MANUAL_AUDIT --bodies READER_BODIES
```

The parser recognizes a limited set of English and ISO dates and numeric day or week counts. Missing years use the audit's 2024 convention. Date order is ignored for elapsed distance. The check does not resolve event identity, chronological direction, conflicting records or references such as yesterday. No new model calls, changed scores or production behavior.

For a fresh trial, keep the retrieved messages fixed. Compare the current reader with a version that identifies the two event descriptions, their source message IDs and explicit dates. Require an unresolved result for missing or conflicting dates. Calculate elapsed time separately, state both endpoints and test inclusive counting only when requested. Measure event selection, arithmetic and missing-answer behavior independently.
