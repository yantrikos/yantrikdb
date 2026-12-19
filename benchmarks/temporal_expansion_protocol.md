# Does widening the calendar recover missing messages?

Freeze before ranking. Use the [LoCoMo public file](https://github.com/snap-research/locomo/blob/main/data/locomo10.json), SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`. Reserve the first two histories in file order for development and the remaining eight for a single held-out run. Pin the selector and tests before scoring the latter. Never include corpus text in the repository.

## Setup

Use the combined engine at a8b61d6c, its bundled 64-dimensional embedding and one in-memory database per conversation. Index each message once as speaker plus text, with session creation times shifted to put the latest session at query time. No images, summaries or answers enter the store. Use the same question embedding across searches, skip reinforcement, and keep engine order. Split dates use elapsed 24-hour days, independent of local time. Check every returned ID and timestamp. Treat session dates as save times. They do not establish when an event happened.

## Frozen comparisons

Show up to eight distinct messages per question and clip each to 256 cl100k_base tokens. Compare these policies.

- **Global** uses the first eight hits from one global top-40 call.
- **First full window** queries the last 7, 30 and 90 days in order, then global. Stop at the first pool with eight results. Use top 40 on each search.
- **Protected bands** is the primary experiment. Keep global ranks one through four. Search the four disjoint age bands up to 7, 30, 90 days and older, taking up to nine additional distinct messages per band in order. Use top 13 per band so four protected hits can be skipped. Fill remaining candidate slots in global order up to 40 candidates total. Choose the final four by a weighted lexical match, resolving ties by earlier global position then discovery order.
- **Global depth** applies identical protection and lexical matching over the original 40 without band searches. This controls for the benefit of rescoring. Both policies rerank at most 36 candidates. Report the extra calls separately.

Use distinct lowercase alphanumeric terms of length at least two. Sum 1 + ln((1 + message count) / (1 + document frequency)) over query terms present in the candidate, divided by the square root of 8 plus its distinct term count. Compute statistics once per conversation. Selection sees only the question, message text, time and retrieval order.

## Decision

Primary metric is the number of questions with **all** listed evidence IDs fully visible. Exclude category 5, empty or unresolved references and questions needing over eight distinct messages, reporting exclusions. Do not repair ambiguous labels. Report any evidence, original per-question global token budget, gains, losses, loss of the only evidence, and the subset needing at least one message older than 90 days. Show how often category 5 returns hits and overlaps its listed evidence as a diagnostic only. Retrieval cannot establish a correct answer or abstention.

For three planned comparisons of protected bands with each alternative, sum paired per-history differences in complete counts and enumerate every history sign flip. Report two-sided p-values with Bonferroni correction across three tests. The eight histories are the replication units. These comparisons are exploratory and rely on sign symmetry. Any proposal for a default needs improvement over both global controls at adjusted p < 0.05, an improvement at original token spend, no loss of the last visible evidence relative to Global and no regression on older questions. This run cannot by itself authorize a production change.
