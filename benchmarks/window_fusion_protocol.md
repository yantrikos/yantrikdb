# Seven-day search with a global fallback

This is an offline benchmark. It does not change recall. The earlier LoCoMo and LongMemEval runs have already informed the question, so neither is a new holdout. The comparator here is ordinary global search for unkeyed facts without a caller-supplied date. Explicit bounds and keyed state remain separate.

## Frozen before running

Use Python 3.12 and the engine 0.30.0 Windows wheel (release tag v0.30.0 at fbaffae9). Loaded native module SHA-256 must be `2db63b50d0550881037a0f8a9b9015de960c5928d3b2db30e2ec6aa8afcd3ce8` for the recorded experiment. Embed with bundled potion-base-2M (64), potion-base-8M (256), and all-MiniLM-L6-v2 (384, local ONNX via the MCP embedder at 48f9255). Record loaded code and native hashes. No plugin, external reader, or private records.

Freeze the generator and the following compact sorted JSON hashes before development scoring.

| Split | Seeds | Histories | SHA-256 |
| --- | --- | ---: | --- |
| Development | 600–605 | 6 | `65316194d13fd409d10af5895a2db2a6b210901c61775a95f5c22b4304e68dc6` |
| Held | 900–923 | 24 | `39baaf35231dead526c9ea1798d2e880e8aad16b3f4aef9e5efe18f4bfc2135e` |

Each history has 16 projects and 224 short messages, including recent planning distractors, single values, changes and returns to an earlier value. Project names do not overlap across splits. Ask two questions each about stable state, changed state, initial values and the latest values across two projects at distinct times. These histories share a grammar. This measures controlled retrieval and a deterministic reader's exact answers on these templates, not general conversational or LLM answer quality.

## Comparisons

Store creation times are relative to a fixed query instant per history. Use an identical file copy per arm and precompute embeddings. Search up to the query instant, never reinforce or expand entities. Show eight distinct, uncut messages. All selection uses only the query string and returned records. Rotate arm order each repetition and perform five timed repetitions, using the first for quality. Record the median per question and p95 over these medians plus p95 of paired differences. Include retrieval and reranking, exclude embedding, store setup and answer extraction. Measure process count and machine load where available.

- **Global** and **Repeat** use engine top eight. Report A/A answer, evidence and list disagreements.
- **Depth** reranks the global top 16. This controls for rescoring and the maximum pool size.
- **Fusion** takes the newest seven days' top eight and global top eight. Deduplicate in global-first order, then rerank once.
- **Gate** retrieves the recent eight first. Stop only if the best evidence score reaches the threshold. Otherwise add global top eight and use Fusion. No intent keywords or calendar inference.

Score = 0.65 times engine cosine similarity plus 0.35 times the fraction of distinct query terms present in the message (casefolded alphanumerics, minimum two characters). Descending, stable on ties. For each dimension, use the lowest cutoff in 0.30 to 1.00 inclusive in 0.05 steps with zero dev answer or complete-evidence losses against Fusion on early stops. If no safe stops, disable early exit. Freeze cutoffs and implementation before the single held run.

## Decision rule

Score ordered exact values with a fixed template parser using only returned text and timestamps plus the question's project names, requested attribute and earliest/latest instruction. Separately score full gold message coverage. A stale answer can coincide with a later restored value. Missing values count as wrong. Report paired question wins and losses, and exact two-sided sign tests on net win/loss per independent history, excluding ties.

For promotion require zero A/A answer or coverage disagreements, strictly more correct answers and complete evidence on **each** of state and change than both Global and Depth, and no new answer or evidence misses on history or multi for any dimension. Require pooled state + change exact-answer wins by history at p < 0.05/12 against both controls (two proposals × two controls × three dimensions). Gate also needs fewer calls than Fusion. Report failures without tuning or changing defaults.
