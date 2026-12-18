# When should reranking change an answer?

Freeze the rules before reading new scores. Reuse the previous study's question-time-bounded top 40 and its dataset hash. Score only those 40 positions with the cached MCP MiniLM-L6 int8 final model at 128 tokens and window head 32. Its document window depends on the other candidates. Report any difference from the prior study, which also put scoped candidates in the scoring batch.

## Controls

For each of the 438 aligned LongMemEval-S questions, make a second isolated store without any labelled supporting session. Keep original occurrence indices, question, dates and domain convention. Retrieve a fresh 40, then score them like the intact pool. Removal is an artificial stress test. There may still be unlabelled evidence. Keep both versions of a question together in the previous SHA-256 split. Use only the 217 development negatives to set thresholds. Do not fit on native abstention questions, answerable labels or confirmation outcomes.

A high-confidence trigger means a score strictly above the empirical 95th percentile (nearest rank) of the maximum model logit on those negative pools. Also measure using the engine maximum alone and an agreement rule where both maxima must clear their respective 80th percentile. These are empirical cutoffs for this specific model and pool, not probabilities. Score all 221 confirmation pairs, 30 native abstention questions and the 48 synthetic probes. Report activations with and without supporting sessions and paired uncertainty. No new defaults from this experiment.

## Eight displayed results

Compare the original eight with full reranking, equal reciprocal rank fusion (offset 60), full reranking triggered by each confidence rule, and two bounded substitutions. For bounded substitutions, protect the leader and compare the highest-scoring outsider to the weakest remaining incumbent. Allow up to two swaps in place only on a model score advantage of at least two logits. The stricter variant also requires each newcomer to clear the 95th-percentile threshold. Keep engine order on ties. Confidence rules fall back to the original results. They do not invent an empty answer.

Use complete evidence, original-spend coverage, and displacement under the previous eight-by-256-token protocol. Report the native abstention cases that gain or lose visible residual evidence individually as counts. These measures cannot establish generated-answer correctness. The primary candidate is the strict substitution rule. Advance only if it improves over original on confirmation at both budgets, retains at least half the full rerank net gain on confirmation, changes at most 5% of confirmation negatives, and adds no newly exposed native abstention or synthetic wrong-version case. Other arms are diagnostic. Any subsequent adaptation needs fresh evaluation.

