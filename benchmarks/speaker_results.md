# Does speaker identity help find the right turn?

Keep automatic speaker weighting off. The cue-based policy recovered additional marked turns but failed the [frozen comparison](speaker_protocol.md) with a simpler control. The existing MCP reranker helped even without a speaker bonus.

## Results

Each method selected eight positions from exactly the same 40 engine candidates. The first count requires a fully visible marked turn in every supporting session under the eight-by-256-token limit. The second also caps total text at each question's original engine spend. The confirmation subset uses the predeclared question-ID hash split.

| Method | Complete / 438 | Original spend / 438 | Confirmation / 221 | Among 71 wrong-turn cases | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Engine | 293 | 293 | 152 | 0 | 1,128 |
| Engine with speaker cue | 303 | 303 | 158 | 7 | 1,015 |
| Engine always favoring user | 304 | 304 | 158 | 8 | 996 |
| MCP cascade | 313 | 308 | 160 | 23 | 1,187 |
| Cascade with speaker cue | 327 | 326 | 166 | 30 | 1,080 |
| Cascade always favoring user | 328 | 327 | 167 | 30 | 1,060 |
| Cascade with shuffled roles | 317 | 307 | 160 | 28 | 1,178 |

Relative to its own unadjusted cascade, the cue won 15 and lost one, including seven wins and one loss on confirmation. The gains do not establish general speaker understanding. Of 438 questions the heuristic classified 387 as user, 32 as assistant and 19 as neither. It lost one fully covered assistant question. It also exposed residual marked turns on eight of 30 abstention questions versus seven without the bonus. Exposure is not a generated answer.

None of the original 48 synthetic questions triggered the speaker cue. Those neutral prompts used “we” and did not discriminate between policies. None of the synthetic targets or competing versions entered the first eight under these policies. No safety conclusion follows from these probes. The split reuses a dataset studied previously. These are exploratory retrieval results.

## Run details

Ranking inputs were the original release engine cache at `a22f00fe` and the [conversation study](conversation_results.md) dataset. The comparison was frozen in `28ab23e9`, with scoring scripts in `47a478c5`. The MCP adapter at `c09574f` used the cached TinyBERT prescreen and MiniLM-L6 int8 final model, 128-token pairs, window head 32, keeping eight. Median cascade scoring time was 86.24 ms for this pool on this machine. It excludes the original retrieval. The adapter's model scoring was run on a fixed candidate list, separate from the production engine's pool creation and timeline handling.

Set PYTHONPATH to the MCP src directory for the cascade. Use the cached models and dependencies for the MCP ONNX extra. The scripts create new files.

```sh
python benchmarks/speaker_cascade.py longmemeval_s public-ranks.jsonl cascade.jsonl
python benchmarks/speaker_evidence.py longmemeval_s public-ranks.jsonl cascade.jsonl scored.jsonl
python -m unittest discover -s benchmarks -p test_speaker_evidence.py
```

The same commands accept the synthetic probe file and its corresponding cache. The output records only positions and metrics. No role, answer mark or supporting session ID is written to a live memory store.
