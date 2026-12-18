# Follow-up searches inside an eight-turn budget

Use the local LongMemEval-S snapshot with SHA-256 d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442. Earlier caches used a different snapshot. Regenerate all ranks using the embedded release build from 0459724f with experimental plan ranking off. Run the existing synthetic probes separately. No answer generator or production data.

## Decision

Test whether additional search inside strong conversations improves complete evidence beyond a rerank of the same number of global candidates. Keep automatic widening disabled unless the scoped policy improves both baseline and global control on aligned and confirmation cases, does not increase residual marked exposure on abstentions or competing-version exposure on synthetic probes, and does not lose coverage under the baseline text spend. Report gains and losses. The ID-hash confirmation split follows speaker_protocol.md. The corpus has been studied before. Treat this as exploratory.

## Retrieval and selection

- In each isolated store, give every session occurrence its own domain. Use the question time as an upper bound on all searches, with no reinforcement. Retrieve 40 global candidates. Preserve positions 1 through 6. The first eight are baseline.
- Search the first two distinct conversations represented in the six protected positions for up to eight hits each. Combine unseen hits in round-robin order and cap at eight new positions. Never infer session identity from time alone.
- Compare three pools for the last two slots. Each includes the original seventh and eighth positions. Add either up to eight unseen scoped turns, the same number of next global turns, or eight next global turns regardless of scoped availability.
- Score the union once with the cached final MCP cross-encoder alone, scoring each turn against the question without labels or speaker information. Choose two highest-scoring candidates in each pool, stable on ties. Separately measure reranking all 40 global candidates without protecting the head as a diagnostic.
- The main outcome requires at least one fully visible marked turn per supporting session. Each turn is clipped to 256 cl100k_base tokens. Repeat with total spend capped at that question's baseline spend, in display order. Report the subset where baseline reached all supporting sessions but missed a marked turn, and the subset with no future-dated sessions. Count residual evidence on abstentions and specific lure positions on synthetic controls. Exclude inconsistent support labels from primary results.

Follow-up selection sees question text, occurrence indices and ranked hits. Scoring of coverage is a separate step. Local session domains are a benchmark convention, not an instruction to overwrite application domains.

