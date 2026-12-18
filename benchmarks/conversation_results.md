# Conversation evidence results

Keep the eight global hits. Automatically substituting nearby turns lost complete evidence on 44 public questions and gained it on seven. In the synthetic missing-answer cases it surfaced a plausible answer from the wrong month 12 times out of 12. This measures what a reader would see, not what the reader would claim.

## Where evidence went missing

Of 500 public LongMemEval-S questions, 438 had consistent turn and session labels and were answerable. With eight global results and a 256-token cap per turn, each question falls in exactly one category.

| Outcome | Questions |
| --- | ---: |
| Every supporting session represented by at least one complete marked turn | 293 |
| Every supporting session reached, but at least one lacked a marked turn in the results | 71 |
| At least one supporting session missing | 50 |
| All supporting sessions had a marked turn in the results, but clipping prevented full coverage | 24 |

The 71 wrong-turn cases are the strongest reason to investigate a second search inside an already retrieved conversation. For a fresh evaluation, retain the global hits, use an explicit conversational cue to identify one session, and compare one further query within it against an equal-cost global query. Measure extra tokens, version conflicts, and no-answer cases before any rollout.

## Frozen comparison

The [protocol](conversation_protocol.md) was committed at `e71c26b0`, the probes and ranking code at `6c8cb9a2`, and the scorer at `82b5b94b`. Each arm used eight unique source positions and a maximum of 2,048 text tokens. Actual usage varied. The primary outcome is full coverage as defined above.

| Policy | Complete / 438 | Gained vs global | Lost vs global | Mean tokens |
| --- | ---: | ---: | ---: | ---: |
| Global | 293 | 0 | 0 | 1,128 |
| Score order | 293 | 3 | 3 | 1,160 |
| Nearby | 256 | 7 | 44 | 1,170 |
| Wrong-day control | 261 | 3 | 35 | 1,100 |

Excluding histories with future dates left 373 cases and 244 global, 245 score, 216 nearby and 215 wrong-day completions. For temporal reasoning alone, global covered 76 of 107 and nearby covered 62. The control uses the day of a different ranked seed relative to its paired anchor. It does not know the true answer date.

The other 32 answerable cases lacked a marked turn in at least one labeled session. Global exposed at least one complete marked turn for 20, nearby for 15. Among the 30 abstention questions, seven global and six nearby showed residual marked turns. Those labels can describe partial support.

The 48 synthetic probes deliberately put short replies next to highly searchable questions. Nearby surfaced the requested decision on 36/36 answerable probes, compared with 0/36 globally. It also surfaced the competing version or wrong month on every probe. These 12 topics share templates and are stress tests, with no inference to natural prevalence.

## Exploratory context allocation

A separate follow-up reused the same ranked positions. It reserved up to 256 tokens per turn and distributed unused capacity among longer turns within the 2,048-token ceiling.

| Allocation on the same global results | Complete / 438 | Mean tokens |
| --- | ---: | ---: |
| Fixed | 293 | 1,128 |
| Shared equally among unfinished turns | 314 | 1,593 |
| Higher-ranked unfinished turns first | 317 | 1,593 |

The last method exposed every marked session already reachable in those eight hits. It used about 465 additional tokens per question. The fixed clipping rule is a benchmark condition. MCP does not impose this 256-token limit on recall results. This finding is exploratory, with no production change or independent validation.

## Reproduce

Use an isolated release Python binding built from engine `a22f00fe` and the public input specified in the protocol. This run used Python 3.13.5 and tiktoken 0.12.0. The synthetic data generator requires no model. The scoring scripts use cl100k_base token counts for turn content, excluding formatting, metadata, and prompts. The ranking cache uses original positional indices. A fresh index can break ties differently, so reuse the same cache across arms.

```sh
python benchmarks/conversation_rank.py longmemeval_s public-ranks.jsonl 4
python benchmarks/conversation_evidence.py longmemeval_s public-ranks.jsonl public-results.jsonl
python benchmarks/conversation_budget.py longmemeval_s public-ranks.jsonl
python benchmarks/conversation_probes.py probes.json
python benchmarks/conversation_rank.py probes.json probe-ranks.jsonl 3
python benchmarks/conversation_evidence.py probes.json probe-ranks.jsonl probe-results.jsonl
python -m unittest discover -s benchmarks -p test_conversation_evidence.py
```

The scripts create new output files for rankings and scores. Median search time was 8.4 ms on public histories with four workers, excluding ingest, embedding the question, context selection and model inference. This is a local diagnostic. No answer generation or online service was tested.
