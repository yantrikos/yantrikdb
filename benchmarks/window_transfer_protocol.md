# Transfer checks for seven-day fusion

Registered separately before either transfer run. Keep the [primary protocol](window_fusion_protocol.md), selection, cutoffs, answer rules and decision gates unchanged. A positive result on these exploratory checks cannot reverse a primary failure.

## Recent replacements

Use seeds 1200–1211 with the held project vocabulary. For every queried subject with three versions move its two latest versions to six and one day ago, preserving sub-day offsets. The older version and the replacement must both be inside seven days. Run the same three dimensions and report exact answers and complete evidence, particularly on change and history. The threshold learned on development remains fixed.

## Longer public histories

Use [LongMemEval-M cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) SHA-256 `9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f`. Take the first six non-abstention knowledge-update and first six multi-session questions in file order with 1–8 labeled supporting turns, labels spanning exactly the reference sessions, all such turns available at question time. Freeze IDs by hash before scoring. Use only message text and session creation times, omitting future sessions. No labels in the index or query. Use the same candidate policies and eight full turns with the 64-dimensional bundled engine. Compare all marked turns and coverage of at least one marked turn in every required session. This additional transfer diagnostic does not claim reader accuracy or independence from the S questions. The longer distractor histories are new to these comparisons. Exact answer scoring remains confined to the template histories.

Freeze the code before scoring. Use fresh store copies and the same five repetitions as the primary experiment. Record both eligibility and dataset fingerprints. Do not commit any source dialogue.

Frozen compact sorted JSON fingerprints, computed before scoring with Python 3.12.

- Recent replacements `4ac6babcf1ba5d85a1e72e2b9d00cf1e91ef20e58b2f87af684a4f5fcdd7b597`
- Public slice `91064861190eab37ab3c1fb8480ea9583058fd1c77370fcbc29997568da8b45a`
