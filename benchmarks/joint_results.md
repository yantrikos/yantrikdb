# Does a higher total score recover more evidence?

Keep the existing greedy selector. On the eight LoCoMo comparison histories, maximizing total score recovered 12 complete cases and lost 15. Across the LongMemEval S transfer it made no change to which questions had complete evidence.

The [plan](episode_budget.md) was committed before comparison. The experiment used the same timestamp probes, candidates and scores as the [paired-turn experiment](turn_results.md). Dynamic programming finds the highest total score at the original slot count and token budget. The joint selector protects the first three positions. A control protects only the first. The frozen score combines rank, author and term overlap, including cues from neighboring turns.

| Complete evidence | Questions | Greedy | Joint | Protect first only |
| --- | ---: | ---: | ---: | ---: |
| LoCoMo development | 230 | 137 | 141 | 140 |
| LoCoMo comparison | 1,289 | 764 | 761 | 761 |
| Comparison across sessions | 277 | 37 | 37 | 36 |
| LongMemEval initial sample | 60 | 38 | 38 | 39 |
| LongMemEval remainder | 410 | 296 | 296 | 298 |
| LongMemEval across sessions | 283 | 204 | 204 | 207 |

On the 1,289 comparison questions all three methods returned some required evidence 926 times. In table order, mean displayed tokens were 230.42, 230.32 and 230.78. The respective counts with any evidence on the 470 transfer questions were 408, 408 and 409. Relaxing the protected prefix changed the balance between datasets.

Median greedy and joint selection times in the two comparison shards were 2.78 vs 2.93 ms and 2.44 vs 2.54 ms. Selection times include scoring and exclude searches. These runs shared CPU with other work. Unit tests compare the algorithm with exhaustive enumeration on 240 small problems including ties, inadmissible turns and oversized records.

Run `python benchmarks/joint_episode.py /path/to/locomo10.json held` or use `dev`. For LongMemEval S supply its cleaned JSON and either `transfer` or `remainder`. The snapshot checks and exclusions match the original experiment. Results are exploratory retrieval counts.
