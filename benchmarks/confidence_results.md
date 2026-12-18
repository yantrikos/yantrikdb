# When to trust a reranker

**Keep the current defaults.** The conservative substitution rule recovered seven of the twenty net gains from full reranking on confirmation. The [frozen target](confidence_protocol.md) was at least ten. A model threshold recovered seventeen but frequently activated on unanswered questions and on conversations missing the marked answer.

## Coverage of supporting memories

The same eight slots were available to each method, with a maximum of 256 cl100k_base tokens per turn. Complete evidence requires at least one fully visible marked turn in every supporting session. The strict budget also caps each question at its original text spend. These are retrieval results. No generator was asked to answer.

| Policy | Complete / 438 | Confirmation / 221 | Strict confirmation / 221 | Confirmed gains / losses | Changed sets on whole-session negatives / 221 | Newly exposed abstentions / 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine order | 266 | 135 | 135 | 0 / 0 | 0 | 0 |
| Rerank all | 309 | 155 | 153 | 21 / 1 | 219 | 2 |
| Reciprocal rank fusion | 296 | 152 | 149 | 17 / 0 | 216 | 2 |
| Model threshold | 296 | 152 | 150 | 18 / 1 | 8 | 0 |
| Engine threshold | 276 | 141 | 141 | 6 / 0 | 5 | 0 |
| Both thresholds | 299 | 152 | 151 | 17 / 0 | 13 | 0 |
| Up to two swaps, score margin only | 301 | 153 | 148 | 18 / 0 | 88 | 1 |
| Up to two swaps, score margin and threshold | 275 | 142 | 141 | 7 / 0 | 1 | 0 |

Full reranking gained 9.0 percentage points on confirmation. The model threshold gained 7.7 points and the strict swap rule gained 3.2. Approximate paired 95% bootstrap intervals were 5.0 to 13.6, 4.1 to 11.8 and 0.9 to 5.4 points, respectively. The confirmation split was held out of calibration. The underlying dataset has been used for previous studies, and the diagnostic policies are exploratory.

The thirty native abstention questions already exposed marked material four times at baseline. Full reranking raised this to six. The model threshold stayed at four but still triggered on fourteen questions. Triggering a rerank, changing the set, surfacing a marked turn and generating a wrong answer are distinct events. No arm surfaced a designated lure on the 48 synthetic cases. None recovered the 36 synthetic targets either. The model threshold triggered on all twelve missing-answer probes.

## The missing-answer test

Thresholds came only from 217 development questions after withholding all labelled supporting sessions. We then used the same thresholds for 221 confirmation questions with evidence intact and with two different kinds of removal. The [harder control](confidence_stress.md) was specified after seeing the first comparison. It retains unmarked turns, which can contain supporting information themselves.

| Decision | Intact / 221 | Whole sessions withheld / 221 | Only marked turns withheld / 221 | Paired 95% interval for increase between removal methods |
| --- | ---: | ---: | ---: | ---: |
| Model threshold triggered | 164 | 9 | 115 | 41.6 to 54.3 pp |
| Engine threshold triggered | 49 | 6 | 31 | 7.2 to 15.8 pp |
| Both triggered | 142 | 14 | 105 | 34.4 to 48.0 pp |
| Strict swap changed membership | 43 | 1 | 27 | 7.2 to 16.3 pp |

All 106 additional model triggers had their highest score inside a previously removed supporting session. In 47, the winning position immediately preceded or followed a marked turn. This post-hoc localization uses the original occurrence indices. It does not establish how many of the retained turns independently answer the query. The next evaluation should distinguish a complete assertion from a nearby question, a repetition or an outdated assertion, with answer sufficiency independently labelled.

## Reproducibility

- Engine release 0459724f, experimental plan ranking off. Global positions come from the [widening benchmark](widen_results.md), using LongMemEval-S SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. Of 500 public questions, 438 had aligned labels, 30 were abstentions and 32 had inconsistent support labels. Earlier snapshot caches must not be substituted.
- MCP fe7878e, offline ms-marco-MiniLM-L6-v2 int8, 128-token input and 32-token window head. Each logit is specific to this scorer and candidate batch. The separate production cascade was not evaluated. Compared with the previous study's batch including scoped candidates, limiting the model to global positions changed membership for 61 aligned questions, adding two complete cases with none lost. The candidate-dependent text window is one possible reason. No head-to-head model improvement follows.
- Each negative used a freshly indexed isolated store, with the question time as upper bound and original occurrence positions retained. The scorer rejects future hits and checks removed positions before reporting. One question had zero global hits and another had four. Empty sets count below observed scores and never trigger. Maximum-score thresholds at the empirical 95th percentile were −1.15715 for MiniLM and 0.48185 for the engine. The 80th-percentile values were −5.35570 and 0.44747. These values are experimental and are not deployment recommendations.
- Paired intervals resample whole questions 5,000 times with seed 291. A second replay using cached scores produced a byte-identical per-question outcome file.

Run with Python 3.11 or later, the release binding, tiktoken, MCP source, ONNX dependencies and cached models. Use a fresh directory for outputs. Generate `public-rank.jsonl`, `synthetic.json` and `synthetic-rank.jsonl` as described in the widening benchmark. Replace INPUT with the public dataset path.

```sh
python benchmarks/confidence_negatives.py INPUT negative.jsonl
python benchmarks/confidence_negatives.py INPUT hard.jsonl --marked-only
python benchmarks/confidence_logits.py INPUT public-rank.jsonl public-scores.jsonl
python benchmarks/confidence_logits.py INPUT negative.jsonl negative-scores.jsonl
python benchmarks/confidence_logits.py INPUT hard.jsonl hard-scores.jsonl
python benchmarks/confidence_logits.py synthetic.json synthetic-rank.jsonl synthetic-scores.jsonl
python benchmarks/confidence_score.py INPUT public-scores.jsonl negative-scores.jsonl synthetic.json synthetic-scores.jsonl outcomes.jsonl
python benchmarks/confidence_stress.py INPUT negative-scores.jsonl hard-scores.jsonl
python -m unittest discover -s benchmarks -p test_confidence.py
```
