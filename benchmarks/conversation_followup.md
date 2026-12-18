# Follow-up retrieval results

Keep automatic session narrowing off. For an unchanged query, the next four positions from the original 40-result ranking provided the most additional evidence. For a caller who explicitly asks to refine a search, the engine now removes seen IDs before final selection in local commit `ec09068b`.

## A second search inside a conversation

This exploratory replay used engine `a22f00fe`, the public histories and the [original evidence definition](conversation_protocol.md). Every arm kept the first eight results from the same query. Additional turns received up to 256 text tokens each. Neither gold dates nor answer labels were used for choosing a session. We treated the highest-ranked result's conversation as a candidate anchor. This tests automatic narrowing. A caller who identifies a particular session supplies a different signal.

The benchmark indexed each session occurrence under its own domain in isolated stores to apply an exact session filter. It ran a global and a filtered top-12 query in that order and took up to four unseen positions from each independently. Local fill used the remaining original ranking if the filtered query ran short. The cached control took positions 9 through 12 from the original pool, with no second search. Different top-k settings can change diversity selection.

| Policy | Complete / 438 | Recovered among 71 wrong-turn cases | Recovered among 50 missing-session cases | Mean text tokens |
| --- | ---: | ---: | ---: | ---: |
| Original eight | 293 | 0 | 0 | 1,128 |
| Global second search | 313 | 15 | 5 | 1,748 |
| Top session only | 310 | 17 | 0 | 1,729 |
| Top session with global fill | 310 | 17 | 0 | 1,763 |
| Original ranking through 12 | 323 | 22 | 8 | 1,723 |

Session narrowing surfaced the target in all 12 deliberately adjacent synthetic probes. It surfaced the competing version and missed the requested one in every revision and history probe. It exposed no wrong-month lure on the 12 missing-answer probes. Control scores reflect 12 repeated templates, not general accuracy. The second search took a median 4.00 ms scoped and 5.01 ms global, with a fixed order and no latency claim.

## Explicit refinement

A separate test used the same 500 public histories with unmodified application domains and release builds `2e64f7c5` and `ec09068b`. Each build returned the same first eight positions on every history. We repeated the original query embedding as the refinement and excluded those eight IDs, requesting four more results. This deliberately stresses overlap. It does not simulate how often users change the topic or wording.

| Outcome | Original | Patched |
| --- | ---: | ---: |
| Empty results reporting a match / 500 | 253 | 0 |
| Four distinct unseen results / 500 | 9 | 500 |
| Additional turns returned | 396 | 2,000 |
| Mean additional text tokens per question | 95 | 517 |
| Complete evidence, first eight plus refinement / 438 | 296 | 312 |
| Abstention questions exposing residual marked evidence / 30 | 8 | 8 |

Sixteen aligned cases gained complete evidence and none lost it. This is a retrieval measure. No answer model was tested. Additional returned text costs an average of about 423 more tokens per request with the benchmark clipping rule. The engine still has finite candidate budgets and cannot guarantee four unseen matches in arbitrary stores.

The baseline filled top-k and calculated confidence before discarding originals. The patched engine reserves bounded candidate room for seen IDs and removes them after the retrieval lanes combine. Final selection, coverage and confidence then use eligible rows. The MCP embedded tool was checked with a winner, an alternative and another namespace. With the winner excluded, the new binding returned the alternative. With both excluded it reported an empty scope. The HTTP adapter has its own separate fallback and does not run the engine's embedding blend remotely.

## Reproduce

Use the input, isolated release bindings and tokenizer from the [original run](conversation_results.md). Store the two refinement caches in separate files and use a fresh output path for every ranking run. For synthetic controls, substitute the generated probes for the public input.

```sh
python benchmarks/conversation_followup.py longmemeval_s scoped.jsonl
python benchmarks/conversation_followup_score.py longmemeval_s scoped.jsonl
# Run once in the baseline environment and once in the patched environment.
python benchmarks/conversation_followup.py longmemeval_s before.jsonl --refine
python benchmarks/conversation_followup.py longmemeval_s after.jsonl --refine
python benchmarks/conversation_refine_score.py longmemeval_s before.jsonl after.jsonl
python -m unittest discover -s benchmarks -p test_conversation_evidence.py
```
