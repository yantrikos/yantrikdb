# Model choice and text limits in episode recall

The 256-dimensional model gave the best cross-session coverage in this comparison. Its advantage depends on available context. Keep the model choice explicit and use the existing model for existing stores unless a separate migration has been evaluated. All runs used new in-memory databases. No user database was re-embedded.

## Model comparison

The [plan](embedding_check.md) pinned the two local snapshots and the primary measure. The selector, timestamp probes, reference labels and eligibility rules match the [paired-turn study](turn_results.md). Complete means every required message fits in full under the display limits. The models choose different candidates. Each has the budget of its own first eight records, so the text spend is not identical.

| LoCoMo | Development / 230 | Comparison / 1,289 | Cross-session / 277 | Over 90 days / 714 | Any / 1,289 | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bundled 64 | 137 | 764 | 37 | 357 | 926 | 230.42 |
| Potion Base 8M, 256 | 140 | 778 | 44 | 367 | 936 | 237.96 |
| Potion Retrieval 32M, 512 | 136 | 747 | 37 | 353 | 908 | 227.94 |

On the eight comparison histories the 256-dimensional model gained 40 complete cases and lost 26 versus 64 dimensions. Among cross-session questions it gained eight and lost one. The number of cross-session questions with all evidence available before selection rose from 78 to 86. The number with at least one selected turn from every referenced session fell from 86 to 83. Cross-session reconstruction still misses most questions.

On LongMemEval S the same comparison improved from 38 to 39 complete cases on the first 60 and from 296 to 299 on the remaining 410. Across all 470 non-abstention questions the counts rose from 334 to 338. Among the 283 questions whose required turns span several sessions the counts rose from 204 to 206. Mean displayed tokens rose from 800.5 to 808.1. The 256-dimensional model in plain engine order completed 308. These counts concern reference retrieval, without a reader or an answer judge.

## Post-hoc budget checks

For each of the 1,289 LoCoMo comparison questions, run both models on the same conversation and clip each ranked list to a shared text limit. The minimum limit uses the smaller of the two lists' displayed token counts on each question. The 64 limit uses exactly what the bundled model spent. The union control appends unseen 64-dimensional hits to the 256-dimensional candidate list up to 80 before selection. It needs two independent searches and stores.

| Display limit | 64 | 256 | Union | Cross-session 64 | Cross-session 256 | Cross-session union |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight turns, 256 tokens each | 764 | 778 | 781 | 37 | 44 | 44 |
| Fixed 240 total | 726 | 735 | 737 | 29 | 31 | 30 |
| Per-question 64 limit | 764 | 739 | 744 | 37 | 38 | 37 |
| Per-question minimum | 742 | 739 | 743 | 35 | 38 | 36 |

At 240 tokens the 256-dimensional model gained 42 complete cases and lost 33. Under the per-question 64 limit it gained 23 and lost 48. This limit favors the model that determines the cutoff. The minimum limit and fixed cap are useful alternative views. The union showed only three additional complete cases at full length, and none across sessions, so the duplicate storage and search path remain experimental.

## Keeping whole messages

With the new optional max_text_tokens parameter, the API skips an oversized turn and continues down the selected list. It never slices a message. Under a fixed 240-token limit the 64-dimensional count improved from 726 to 728. The 256-dimensional count improved from 735 to 739, including one additional cross-session case. No previously complete question was lost to this display change in this comparison. The cap covers the sum of individual text encodings. Callers should reserve separate space for metadata and wrappers.

## Reproduction

Use the environment from the paired-turn study with Model2Vec 0.8.1 and the two pinned snapshots under a local Hugging Face hub cache. Use --cache to supply a different root. Scripts print only aggregate results.

```sh
python benchmarks/model_episode.py /path/to/locomo10.json base dev
python benchmarks/model_episode.py /path/to/locomo10.json base held
python benchmarks/model_episode.py /path/to/locomo10.json retrieval held
python benchmarks/model_episode.py /path/to/longmemeval_s_cleaned.json base transfer
python benchmarks/model_episode.py /path/to/longmemeval_s_cleaned.json base remainder
python benchmarks/paired_models.py /path/to/locomo10.json
```

The comparison split used two shards for each individual model, the LongMemEval remainder used five, and paired comparisons used four. For sharded runs add --shards N and --index I for every I from zero through N minus one, summing counts before computing averages. No model is selected automatically from these reused samples.
