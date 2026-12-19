# Can one strong recent hit justify skipping older memories?

Keep global search when no date is specified. An audit of the 26 answers lost to early stopping found the same failure every time. The highest-ranked recent message asked to discuss the topic. The answer required at least one message more than a week old. Matching the topic was insufficient to establish that the window contained the answer. Neither merging seven days with global recall nor stopping on the best recent score met the [predeclared criteria](window_fusion_protocol.md). A request with explicit dates still calls for restricting the search before ranking. This test does not change the engine.

## Controlled holdout

Each cell below gives **exact answers / complete evidence** out of 48. The template reader chooses the earliest or latest matching value from the eight returned messages. Complete support requires the actual reference messages. An old value can coincide with a later restoration, so a correct answer can lack complete support. Stable state asks about an unchanged fact, change asks about a replaced fact, history asks for the first version, and multi asks for the latest values across two projects.

| Dimensions | Search | State | Change | History | Multi | Total / 192 |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | Global | 46/46 | 44/44 | 39/39 | 16/15 | 145/144 |
| 64 | Depth | 48/48 | 43/43 | 45/44 | 20/19 | 156/154 |
| 64 | Fusion or Gate | 46/46 | 45/45 | 40/39 | 20/18 | 151/148 |
| 256 | Global | 47/47 | 48/48 | 44/44 | 28/28 | 167/167 |
| 256 | Depth | 48/48 | 48/48 | 45/45 | 29/28 | 170/169 |
| 256 | Fusion or Gate | 47/47 | 48/48 | 44/44 | 32/31 | 171/170 |
| 384 | Global | 48/48 | 48/48 | 41/41 | 25/22 | 162/159 |
| 384 | Depth | 48/48 | 48/48 | 45/45 | 16/16 | 157/157 |
| 384 | Fusion | 48/48 | 48/48 | 41/41 | 25/22 | 162/159 |
| 384 | Gate | 47/47 | 30/30 | 37/37 | 22/20 | 136/134 |

Global returns eight. Depth reranks sixteen global candidates. Fusion reranks up to eight global and eight recent candidates. Gate skips global only for strong recent hits. The six development histories admitted no safe stops at 64 or 256 dimensions. The frozen cutoff of 2.0 disables early exit on those models. At 384 dimensions a cutoff of 0.70 saved 57 of 384 calls but lost 26 correct answers overall relative to Global. A/A repeated global retrieval had zero disagreements on lists, answers or complete coverage across all 576 comparisons.

State and change paired exact-answer gains and losses by question and by history, excluding ties in the two-sided sign tests. The threshold was 0.05/12. A significant loss fails the gate.

| Dimensions | Proposal | Against Global, questions | Histories | p | Against Depth, questions | Histories | p |
| --- | --- | --- | --- | ---: | --- | --- | ---: |
| 64 | Fusion or Gate | 2/1 | 2/1 | 1 | 3/3 | 3/3 | 1 |
| 256 | Fusion or Gate | 0/0 | 0/0 | 1 | 0/1 | 0/1 | 1 |
| 384 | Fusion | 0/0 | 0/0 | 1 | 0/0 | 0/0 | 1 |
| 384 | Gate | 0/19 | 0/14 | 0.000122 | 0/19 | 0/14 | 0.000122 |

Totals can hide regressions. At 256 dimensions, Fusion gained five multi answers over Global and lost one. At 384 it gained three and lost three. On history, Fusion lost five, one and four answers respectively against Depth. None is a safe replacement for both controls.

### Retrieval time

Median and p95 milliseconds over five-run question medians. Last column gives the p95 paired difference from Global for Depth, Fusion and Gate. The main run began with 892 processes and 74% reported processor load on Windows. This is a shared machine and the timings are descriptive. Query embedding, store setup and answer extraction are excluded.

| Dimensions | Global | Repeat | Depth | Fusion | Gate | Paired p95 increase |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 2.76/4.23 | 2.85/4.23 | 3.49/5.34 | 5.50/8.67 | 5.44/8.26 | 1.84 / 4.67 / 4.41 |
| 256 | 3.35/4.96 | 3.29/5.21 | 4.86/7.05 | 6.53/10.19 | 6.53/9.57 | 2.58 / 5.33 / 4.83 |
| 384 | 4.05/5.38 | 3.97/5.16 | 6.03/7.77 | 7.78/10.16 | 7.20/10.29 | 3.00 / 5.05 / 5.42 |

## Additional checks

[Transfer protocol](window_transfer_protocol.md). On twelve additional histories, the previous and current values were both inside seven days. A/A lists matched throughout. With 24 changed-value questions per model, Fusion versus Global scored 22 vs 23 at 64 dimensions and 24 vs 24 on both other models. Gate matched Fusion on that subset. Total exact answers out of 96 for Global / Depth / Fusion / Gate were 77/74/78/78, 82/80/83/83 and 82/81/82/82 respectively. The extra runs started on a busy machine with 897 processes and 82% reported processor load.

### LongMemEval-M transfer

Twelve held longer histories contained 58,904 eligible messages (4,730–5,054 each). All five arms on the 64-dimensional engine found every required session on 5 of 6 knowledge updates and all marked turns on 4 of 6. Differences came from the six multi-session questions. The two global repeats agreed on every ordered list.

| Method | All sessions / 12 | All marked turns / 12 | All turns on multi / 6 | Median / p95 ms | Paired p95 increase ms |
| --- | --- | --- | --- | --- | --- |
| Global | 8 | 7 | 3 | 49.24 / 65.88 | 0 |
| Repeat | 8 | 7 | 3 | 49.78 / 104.50 | 38.62 |
| Depth | 6 | 5 | 1 | 53.05 / 115.85 | 65.01 |
| Fusion | 7 | 6 | 2 | 84.29 / 189.75 | 131.15 |
| Gate | 7 | 6 | 2 | 86.98 / 159.69 | 101.09 |

On both evidence measures, Fusion and Gate each gained zero and lost one versus Global, and gained two and lost one versus Depth (two-sided p = 1 in each comparison). Both used 24 calls to Global's 12. The slice is small. Its p95 is the largest observation and repeat latency varied even with identical lists. This diagnostic measures evidence, not answer accuracy.

## Reproduction

Use Python 3.12, the engine wheel and model dependencies from the protocol and a local copy of the public data. The 384-dimensional adapter is from `yantrikdb-mcp[onnx]` at 48f9255. The native module hash matched the protocol in every run. The adapter file SHA-256 was `124ddb37e4408b39eca808c6125d7b1b9487f4e83b42cd8aee353e078727932a`. Set Hugging Face offline mode after caching the models. Use new output paths. Only the public run needs the actual dataset. Do not commit the dataset or question text.

```sh
cd benchmarks
python -m unittest test_window_fusion test_temporal_expansion
python window_histories.py
python window_fusion.py dev dev.jsonl
python window_fusion.py held held.jsonl
python window_transfer.py "$LME_M"
python window_transfer.py "$LME_M" --run recent --expected 4ac6babcf1ba5d85a1e72e2b9d00cf1e91ef20e58b2f87af684a4f5fcdd7b597 --output recent.jsonl
python window_transfer.py "$LME_M" --run public --expected 91064861190eab37ab3c1fb8480ea9583058fd1c77370fcbc29997568da8b45a --output public.jsonl
python window_fusion_score.py held.jsonl recent.jsonl public.jsonl
```

The main protocol was committed at bb41c295, and held selector and cutoffs at e8243fcd. Transfer fingerprints were committed at de7c4c6a. The first public attempt stopped on a dimension mismatch before any question was scored. Commit 1ffd3fd4 passes verified 64-dimensional embeddings to the file-backed store. The policies and sample did not change. All 17 unit checks passed. Four deliberate changes (a strict boundary, stopping on count, omitting global hits and ignoring coverage in calibration) each failed a focused test. Template results do not measure general language understanding or BEAM. The public slice tests longer distractor histories and shares question material with the previously evaluated LongMemEval-S.
