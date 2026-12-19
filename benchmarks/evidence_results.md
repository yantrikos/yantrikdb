# Recall after overlapping transcript imports

Repeated writes can reduce retrieval quality even when no duplicate reaches the final eight. The opt-in Python `record_session` helper uses the engine's existing idempotency support to keep each original conversation position stable across retries. This change leaves search and ranking unchanged.

## Usage

```python
from yantrikdb.episode import record_session

turns = [("Jo", "Which exhibit?"), ("Maya", "I chose the river exhibit.")]
options = dict(namespace="team", created_at=1793514600.0)
ids = record_session(db, "art-72", turns, **options)
retry = record_session(db, "art-72", turns[1:], start_index=1, **options)
assert retry == ids[1:]
```

Use an immutable session ID and original zero-based positions. Each turn gets a key derived from the session ID and position. Keys are scoped to the writer and namespace. Repeat the original timestamp and payload. Different words, authors, timestamps or explicit embeddings at an existing position conflict. Repeating a forgotten write returns its prior ID without reviving the memory. A later correction needs its own write and correction history.

The native embedder path writes one keyed turn at a time. An interrupted chunk may be partly committed. Retry it with the original positions. For explicit embeddings, supply one vector per turn in `embeddings` and keep those exact vectors for any retry. This path uses `record_batch`. Python fallback embedders require explicit vectors for keyed writes. Do not switch embedding modes during an import. If each turn has its own timestamp, call the helper for each timestamp group with the correct start index. Existing unkeyed records are unaffected. Switching a previously imported transcript to keys cannot retroactively identify earlier writes.

## Stress test

The [comparison](evidence_replay.py) imports each history once and repeats the first and every fifth turn thereafter with separate physical record IDs. Either ID is credited for the same evidence, once. The [keyed replay](session_retry.py) imports contiguous chunks with explicit embeddings, then retries the same positions individually. It verifies that each retry returns the same ID, the active count stays equal to the original turn count and the ordered eight IDs for each question match before and after retry. Eleven LongMemEval S turns with empty bodies remain as distractors and are excluded from keyed retries because the helper requires text.

Complete means every reference turn fully visible within eight slots and up to 256 tokens per message. Any requires one fully visible reference. Each row shows clean, repeated unkeyed and repeated keyed counts in that order. These are synthetic retries on reused histories. These counts measure retrieval, without an answer model.

| Data | Questions | Turns | Keyed retries | Complete | Any | Across sessions complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo development | 230 | 788 | 158 | 140 / 129 / 140 | 165 / 154 / 165 | 5 / 5 / 5 |
| LoCoMo comparison | 1,289 | 5,094 | 1,021 | 778 / 755 / 778 | 936 / 912 / 936 | 44 / 44 / 44 |
| LongMemEval S | 470 | 231,606 | 46,505 | 338 / 332 / 338 | 415 / 410 / 415 | 206 / 202 / 206 |

Across 47,684 retries all 1,989 scored questions retained their ordered results. This measures protection against reimport. It does not improve the clean baseline. The separate unkeyed runs have different physical records, so differences between stores are aggregate counts.

## Ranking controls

The [protocol](evidence_protocol.md) separated a narrow copy swap from a general overlap penalty. On both clean and repeated histories, no output contained two copies of the same source turn. The copy swap never fired. The engine already filters near-identical vectors during diverse selection. The exact cause of each earlier retrieval loss was not isolated.

On clean histories, the overlap policy permits one exchange after selection. It penalizes overlapping non-query content from the same author using three times the Jaccard similarity, ignoring sets smaller than two terms. It preserves the first three results and the original eight-turn display allowance. The comparison below uses the development choice frozen at `92fb3e02`.

| Questions | Complete before / after | Gained / lost | Any before / after | Complete at 240 tokens |
| --- | ---: | ---: | ---: | ---: |
| LoCoMo comparison | 778 / 775 | 2 / 5 | 936 / 937 | 739 / 736 |
| Across sessions | 44 / 43 | 0 / 1 | 175 / 177 | 32 / 31 |
| LongMemEval S | 338 / 329 | 1 / 10 | 415 / 413 | 253 / 250 |
| Across sessions | 206 / 197 | 0 / 9 | 274 / 273 | 141 / 139 |

Keep both swaps in the benchmark only. Shared vocabulary can occur in separate pieces of required evidence. The final keyed replay used the original ranking without either intervention.

## Reproduction

Use the matching Python package with the pinned local 256-dimensional model from the [clue replay](clue_results.md). Use the same LoCoMo and non-abstention LongMemEval S splits.

```sh
python benchmarks/evidence_replay.py /path/to/locomo10.json held --policies overlap
python benchmarks/evidence_replay.py /path/to/locomo10.json held --repeat
python benchmarks/session_retry.py /path/to/locomo10.json held
```

For development replace held with dev and omit --policies overlap. Run all three commands with the LongMemEval S cleaned JSON for transfer and remainder and add the counts. The comparison used four shards for held and five for remainder. Pass --shards N with --index I from zero through N minus one.
