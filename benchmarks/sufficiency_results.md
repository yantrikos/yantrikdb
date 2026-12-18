# How much can one retrieved message tell us?

In a blinded review of 32 selected questions, the highest-scoring message gave a complete answer in 15 original histories and in 10 histories after the marked answer turns were removed. **A score above the threshold did not establish that the top message contained the answer.** Conversely, deleting the marked turns left some usable answers in the conversations.

## Paired outcomes

| Judgment | Original | Marked turns removed |
| --- | ---: | ---: |
| Full answer | 15 | 10 |
| Partial answer | 9 | 9 |
| No answer in the visible text | 6 | 11 |
| Conflicting value | 1 | 1 |
| Unclear | 1 | 1 |

The same turn won in 17 pairs. The 64 positions required 47 distinct judgments. After removal, five questions lost full support and none gained it. The paired change was −15.6 percentage points with an approximate 95% bootstrap interval of −28.1 to −3.1 points. Six original winners and eleven after removal were clipped to 256 tokens. The review covers the displayed text of the top turn only. A reader with eight turns could piece together a fuller answer.

The reference appeared literally in 11 original winners, all sufficient, and seven winners after removal, six sufficient. A matching value can still lack attribution to the user. Conversely, paraphrases and answers requiring arithmetic can be sufficient without a literal match. A reference answer is available only for evaluation.

## Scope

- Sampled 32 of the 106 questions from the [confidence study](confidence_results.md) whose score crossed the threshold when unmarked context was restored. The [protocol](sufficiency_protocol.md) and sample order were frozen at 0a6c7aad. This is an enriched sample of difficult questions. It does not measure overall engine accuracy.
- A single AI reviewer saw shuffled items with the question, reference, speaker, times and visible message. Scores, test conditions, IDs and dataset support marks were hidden. Similar items could be recognizable. There was no independent human review. Ratings measure support for the benchmark answer, not independent factual verification.
- Judgments were committed at a062d4b5 before comparing arms. The worksheet fingerprint now binds the label file to the ordered items. The worksheet, source turns, reference answers and raw score caches are excluded from this repository.

## Reproduce

Start with the [confidence study](confidence_results.md) caches for the same snapshot. Run from the repository root. The scoring command checks the worksheet fingerprint before applying the stored labels. A changed retrieval run may yield a different sample or different winners. Generate a local worksheet and collect fresh judgments in that case.

```sh
python benchmarks/answer_sufficiency.py INPUT public-scores.jsonl negative-scores.jsonl hard-scores.jsonl --labels benchmarks/sufficiency_labels.txt
python benchmarks/answer_sufficiency.py INPUT public-scores.jsonl negative-scores.jsonl hard-scores.jsonl --worksheet LOCAL_REVIEW.jsonl
python -m unittest discover -s benchmarks -p test_answer_sufficiency.py
```

For new judgments, keep the worksheet local. Start a new label file with `worksheet-sha256`, one space and the SHA-256 of the generated worksheet normalized to LF line endings. Put one rubric word per item in worksheet order on the remaining lines. Lock judgments before comparing conditions.
