# Can a second search recover missing conversational evidence?

Keep automatic session narrowing off. The scoped search recovered evidence in 17 questions and displaced it in two. For the same candidate count, looking farther down the existing global ranking recovered evidence in 27 questions and displaced it in two. Reranking all 40 global matches was strongest on coverage, with higher residual exposure on questions meant to go unanswered.

## Frozen comparison

[Protocol](widen_protocol.md) committed at 2283ffd4. The release binding was 0459724f with plan updates off. The scoring model was the cached MCP MiniLM-L6 int8 final cross-encoder from fe7878e, with 128-token pairs and window head 32. The experiment reranks positions offline. The actual MCP cascade, engine timeline handling and generated answers were outside this test.

All 500 LongMemEval-S questions used fresh ranks for the same snapshot. The table covers 438 answerable questions with consistent support labels. Complete evidence requires one fully shown marked turn in every supporting session. All policies show at most eight turns and 256 tokens per turn. Strict also limits text to the baseline spend for that question. Confirmation reuses the ID hash split on a previously studied dataset.

| Selection | Complete / 438 | Gained | Lost | Strict / 438 | Confirmation / 221 | No future turns / 374 | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global top eight | 266 | 0 | 0 | 266 | 135 | 244 | 1,133 |
| Protect six, search two conversations | 281 | 17 | 2 | 279 | 146 | 259 | 1,150 |
| Protect six, same number of extra global turns | 291 | 27 | 2 | 288 | 148 | 270 | 1,118 |
| Protect six, eight extra global turns | 292 | 28 | 2 | 289 | 148 | 271 | 1,114 |
| Rerank all 40 global matches | 307 | 46 | 5 | 302 | 155 | 285 | 1,067 |

Of 66 questions where the baseline reached each supporting conversation but missed at least one marked turn, scoped search recovered 17, matched global depth recovered 20, and full reranking recovered 32. Of 70 knowledge-update questions the methods in table order covered 58, 61, 61, 61 and 64. On the 30 abstention cases, visible residual evidence occurred on 4, 4, 5, 5 and 6 respectively. This measures exposure only. The remaining 32 questions had inconsistent labels and were excluded from those comparisons.

Absolute counts here are specific to the question-time cutoff, domain-labelled stores, 40-result global search and snapshot. Compare policies within this run. Older cached conversation positions correspond to another snapshot.

## Why the scoped search stalled

The two session searches added 3,648 candidates across the 500 questions, of which 1,195 were outside the first 40 global matches. In a post-hoc check, these extra candidates provided fully visible support for a previously uncovered supporting session on only seven aligned questions. Even with perfect labelled choices in the two available slots, scoped coverage could reach at most 294 of 438, compared with 307 using eight additional global candidates. The full 40 contained complete visible evidence in 339 cases. Labels were used for diagnosis after selection only.

Median global retrieval took 8.05 ms, and the extra scoped calls together took 7.23 ms. Scoring the union once took a median 159.07 ms. These local measurements exclude ingest, the initial question embedding and answer generation. Scoring cost is shared across experimental arms and cannot be attributed to a specific serving path.

## Short replies

All 36 requested synthetic replies were available in the scoped candidate pools and within the first 40 global hits. None reached the displayed eight in the main experiment. The scorer saw each turn in isolation, so a terse answer could have little overlap with the query. The 12 synthetic missing-answer cases exposed no designated lure.

A separate exploratory policy kept seven reranked positions and allocated the last one to the response to the top assistant question if it was a short user statement already in the 40 candidates. A guard skipped queries mentioning past versions. The guarded policy recovered all 12 adjacent answers and nine of 12 revisions. It still exposed three stale revisions. Unguarded pairing exposed all 12 wrong versions on historical questions. The guard removed those exposures but found none of the historical answers. Neither variant produced an improvement on the public benchmark. Both changed just two aligned result sets. These probes repeat templates across 12 topics.

## Reproduce

Use an isolated Python environment with tiktoken, the release binding and the MCP source and cached ONNX dependencies on PYTHONPATH. Set YANTRIKDB_PLAN_UPDATES=off. Run in a fresh output directory or use unused output paths. Replace INPUT with the public snapshot from the protocol or the generated synthetic JSON.

```sh
python benchmarks/conversation_probes.py synthetic.json
python benchmarks/widen_rank.py INPUT ranks.jsonl
python benchmarks/widen_select.py INPUT ranks.jsonl selected.jsonl
python benchmarks/widen_score.py INPUT selected.jsonl outcomes.jsonl
python benchmarks/widen_diagnose.py INPUT ranks.jsonl
python benchmarks/widen_reply.py INPUT ranks.jsonl selected.jsonl paired.jsonl paired-outcomes.jsonl
python -m unittest discover -s benchmarks -p test_widen.py
```

The saved caches hold positions and metrics, without conversation text. Selection checks the dataset hash before using saved positions. Replaying both public and synthetic caches produced byte-identical outcome files for the main comparison and reply experiment. New indexing runs can break ties differently.
