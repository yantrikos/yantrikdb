# Recalling a reply from a conversational clue

Use the timestamp of a relevant session to find the other half of an exchange. In the eight LoCoMo comparison histories this recovered complete evidence on **764 of 1,289 questions**, versus 700 with the previous episode selector. The improvement was positive across all eight histories. Most gains were on questions whose evidence was in one session.

## Opt-in Python use

The [episode module](../src/yantrikdb/episode.py) requires NLTK for English stemming. Supply a token counter for the text you display. The example uses tiktoken. The helpers leave standard engine recall and the existing select_episode_hits interface unchanged.

```python
import tiktoken
from yantrikdb.episode import recall_episode, session_records

records = session_records(
    "volunteer-planning-17",
    [("Rin", "Where will the exhibit be?"), ("Maya", "I booked Hall C.")],
    namespace="team", created_at=session_timestamp,
)
db.record_batch(records)

enc = tiktoken.get_encoding("cl100k_base")
hits = recall_episode(
    db, "Where is Maya holding the exhibit?", namespace="team",
    count_tokens=lambda text: len(enc.encode_ordinary(text)),
    search_session_times=True,
)
```

* Use trusted speaker names, a unique session ID within the namespace and the original zero-based turn index. For separate batches set start_index to the next original position. The importer rejects blank text. When skipping a blank or deleted turn, preserve its gap. The helper stores no neighbor text or derived factual claims.
* Set max_text_tokens to a positive integer to limit total returned text. Messages that do not fit are skipped without clipping, so even protected positions can be omitted at this final step. This limit excludes metadata and wrappers.
* With no optional flags, one search scores the original 40 using adjacent turns and first-person cues. Passing search_session_times=True on a full pool also probes up to two timestamps, in rank order, each with a limit of 40. This benefits imported conversations sharing a real session timestamp. Preserve distinct turn timestamps when known. The extra probes only match exact timestamps.
* Setting use_context=False disables borrowing terms from adjacent turns. The extra timestamp searches can still recover neighbors, which must then match the question directly to earn a slot. This setting preserved all previously complete cases in the LongMemEval transfer when paired with the timestamp probes. It performed worse on LoCoMo.
* All searches reuse the query embedding and apply the same namespace and relevance filters. Time probes narrow the original creation interval. These are separate reads, so a concurrent write may change eligibility between calls. Use a stable store when you require a consistent view. Ordinary recall, supersession and deletion remain authoritative. In particular, forgetting a replacement can make a retained predecessor eligible again under the store's existing policy.
* Only adjacent, unambiguous positions from different speakers in the same session can share query terms. The selector discounts this evidence. It preserves the first three positions, never adds a turn longer than 256 tokens, and fits within the original first eight turns' text budget. It returns original hit dictionaries. Scores from different calls are not comparable. Keep the returned slot order.
* Literal user and assistant roles assume first-person questions refer to the user. This does not identify the author of quoted text. With the [mixed-store update](session_depth_results.md), `recall_episode` keeps unlabelled notes in their original positions during selection. The older `select_episode_hits` helper still falls back to eligible engine order for the entire pool. Use this helper for current conversational evidence, not chronological or historical reads.

## Results

The [protocol](turn_pair_protocol.md) records the development choice and transfer extension. The frozen selector is at `2f26aef5`. This is retrieval with the bundled 64-dimensional model. A question is complete when all reference turns fit in full under the eight-slot, 256-token-per-turn display cap. Any counts questions with at least one fully visible reference. Multi is the subset whose reference turns span at least two sessions. These are exploratory results on reference coverage. No answer generation or judging was performed.

### LoCoMo

Two development histories gave 137 of 230 complete with both cues and time probes versus 125 for the previous selector. We then used the frozen policies on eight other histories previously used in earlier experiments. Of 1,682 questions, 375 adversarial cases, eight unresolved, eight with too many references and two empty were excluded.

| Method | Complete / 1,289 | Any | Multi / 277 | Older than 90 days / 714 | Mean displayed tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| First eight of 40 | 678 | 836 | 30 | 311 | 236.2 |
| Previous selector | 700 | 858 | 35 | 326 | 230.5 |
| First-person cues only | 698 | 864 | 36 | 327 | 231.1 |
| Paired terms only | 730 | 892 | 34 | 340 | 230.2 |
| Both, single call | 736 | 900 | 36 | 345 | 230.5 |
| Time probes and first-person cues | 696 | 862 | 36 | 327 | 231.1 |
| Time probes and paired terms | 754 | 915 | 34 | 352 | 229.9 |
| Time probes and both cues | 764 | 926 | 37 | 357 | 230.4 |

Against the previous selector, the primary variant gained 72 and lost eight complete results. Changes in dataset order were +14, +4, +10, +6, +10, +8, +5 and +7. The probes contributed 31 gains and three losses against using both cues in one call. Median initial search time was 11.51 ms. The two extra probes and neighbor collection together added a median 12.47 ms. These local timings exclude selection and tokenization and were measured alongside another job.

The main limitation remains evidence spread across sessions. The fraction of multi-session questions with every required turn available before ranking rose only from 74 to 78 of 277. Complete results rose from 35 to 37, while the number with at least one selected message from every referenced session fell from 91 to 86. Across all 1,289 questions, candidate coverage rose from 870 to 943.

### LongMemEval S

We kept every distractor session and evaluated all 470 non-abstention questions in the pinned snapshot. The first 60 were sampled evenly by type. After this check the unchanged policies ran on the remaining 410. There were no exclusions for missing or excessive reference counts. The 30 abstention questions remain untested. Of the 470, 29 had a reference too long to count as fully visible. Session coverage counts a selected message from each session containing a flagged evidence turn, regardless of message identity or clipping.

| Method | Initial 60 | Remaining 410 | Total 470 | Any | Multi / 283 | Session coverage | Mean displayed tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First eight of 40 | 34 | 262 | 296 | 393 | 177 | 409 | 1137.5 |
| Previous selector | 36 | 280 | 316 | 400 | 194 | 414 | 1060.3 |
| First-person cues only | 38 | 291 | 329 | 408 | 203 | 419 | 910.3 |
| Paired terms only | 35 | 284 | 319 | 399 | 194 | 410 | 1009.5 |
| Both, single call | 37 | 294 | 331 | 409 | 203 | 419 | 835.1 |
| Time probes and first-person cues | 39 | 293 | 332 | 409 | 205 | 419 | 908.2 |
| Time probes and paired terms | 36 | 284 | 320 | 401 | 194 | 404 | 987.2 |
| Time probes and both cues | 38 | 296 | 334 | 408 | 204 | 414 | 800.5 |

The primary method gained four and lost two on the first 60, then gained 27 and lost 11 on the remaining 410. The first-person variant with time probes gained 16 and lost zero across the two groups. The difference matters for deployments where replacing a previously successful result is costly. These are observed sample tradeoffs, without a guarantee for new histories.

## Verification

The [Python replay](turn_verify.py) checks the actual API against the frozen experiment on identical returned rows. It exercises three settings, including the one-call setting. Empty source messages are rejected by the importer. Eleven blank turns across six LongMemEval histories were skipped without renumbering later turns. None was a reference. The full transfer counts for the three settings remained unchanged. The original transfer replay included those records with only a speaker prefix.

A regression test catches a subtle ambiguity. A time search can uncover a second message at a position already in the initial 40. Dropping the additional row before pairing would make the original position look unique again. The API determines uniqueness across retrieved candidates before pruning and carries those relationships forward. A store may contain duplicates outside the retrieved pool, so callers must still provide stable positions.

Tests cover gaps, same-speaker turns, repeated positions, cross-session and cross-namespace matches, domain, source, certainty and event bounds, the protected prefix, supersession, legacy status handling and forgetting. The deletion check forgets the predecessor before the replacement. It does not claim that deleting a replacement invalidates its predecessor.

## Reproduction

Run from this branch with its Python package installed and the 64-dimensional bundled native binding available offline. The measured native build came from `5b605d8f`. Experiments used NLTK 3.9.2 and tiktoken 0.12.0 with cl100k_base. The loaders check dataset hashes. Only aggregate counts are printed.

```sh
python benchmarks/turn_replay.py /path/to/locomo10.json dev
python benchmarks/turn_replay.py /path/to/locomo10.json held
python benchmarks/turn_transfer.py /path/to/longmemeval_s_cleaned.json
python benchmarks/turn_transfer.py /path/to/longmemeval_s_cleaned.json --remainder
python benchmarks/turn_verify.py /path/to/locomo10.json held
python benchmarks/turn_verify.py /path/to/longmemeval_s_cleaned.json transfer
python benchmarks/turn_verify.py /path/to/longmemeval_s_cleaned.json remainder
python -m unittest discover -s benchmarks -p "test_*.py"
python -m pytest -q tests/test_episode_selection.py tests/test_episode_recall.py tests/test_engine_rerank.py tests/test_rerank.py tests/test_select_thread_evidence.py
```

The remainder experiment used six disjoint shards, selected by taking every sixth question starting at index zero through five. To reproduce individual shards add `--shards 6 --index N`. Sum raw counts across shards before dividing. Timing depends on machine load.
