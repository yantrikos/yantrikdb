# Does a second turn add the missing evidence?

Keep the best MiniLM turn from the [confidence study](confidence_results.md). Compare two-turn selections, each with at most 256 cl100k_base tokens per turn. Reuse the intact 40-position caches for LongMemEval-S and the synthetic controls. Preserve the original question-time cutoff. Model-score ties follow the original engine order.

## Frozen selection

- **Next** takes rank two.
- **Different session** takes the first match in ranks two through eight from another conversation occurrence, falling back to Next.
- **Conditional diversity** does the same only on a question with a comparison, interval, total or plural-list cue.
- **Complement** is the primary experiment. On those same questions, look for content words in the query that the first turn did not cover. Prefer a second turn that covers more of those words. Score each distinct missing word by 1 + log((1 + n) / (1 + df)) over the leading eight visible turns. Break ties in favor of the earlier model rank. If no additional missing word is covered beyond rank two, retain rank two. Do not require a session change. All selectors see only visible text, query, candidate order and session occurrence indices. They never receive answer keys, roles, times or support labels.

## Outcomes

Primary outcome is complete marked evidence on the aligned cases under the previous clipping rule. Also report the ID-hash confirmation split, the subset with two supporting session IDs, one-session displacement, original text spend, gains and losses, native abstention exposure and designated synthetic lures. Show limits for questions with more than two supporting sessions. Recheck the marked-turn-removal pools for how often selection changes there. The primary policy must improve over Next and both diversity controls on aligned and confirmation coverage, preserve or improve baseline-spend coverage, and introduce no new abstention exposures or synthetic lures to merit further integration. Never change production based on this replay alone.

For a small qualitative check, revisit all nine questions whose intact first turn received a partial judgment in the [32-question audit](sufficiency_results.md). Compare Next and Complement in shuffled order with duplicates shown once. Use the existing rubric on both turns together, treating unsupported chronology or missing quantities as incomplete. Separately flag whether the added turn supplies useful evidence, repeats existing facts, conflicts or is unrelated. Lock the judgments before matching them to policies. The same AI reviewer has previously seen the questions. This is an exploratory review, not an independent sample. Keep the worksheet and all source text local.
