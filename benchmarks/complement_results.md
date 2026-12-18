# Can another conversation supply the missing evidence?

The [predefined missing-word selector](complement_protocol.md) failed its acceptance criteria. It completed 10 additional cases and lost 13. Choosing a different conversation on comparison, interval, total or list cues helped more, but sometimes removed the only visible evidence. Production ranking is unchanged.

## Two messages per question

The [confidence study](confidence_results.md) supplied the same time-bounded global candidates and cached MiniLM scores. Each method keeps the best result and looks within the first eight. Each message is clipped at 256 cl100k_base tokens. Complete coverage requires an entire marked message from each required session ID. Any coverage requires at least one entire marked message. These are retrieval measures. We did not generate answers.

Of 500 LongMemEval-S questions, 438 had aligned labels, 32 had inconsistent labels and 30 were abstentions. Gains and losses compare each method to Next. The original budget column caps each question at the number of tokens Next actually used. The 221-question confirmation split has been used in earlier studies.

| Method | Complete / 438 | Gained | Lost | Original budget | Any / 438 | Mean tokens | Confirmation / 221 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Next | 164 | 0 | 0 | 164 | 323 | 228.8 | 83 |
| Different session | 179 | 26 | 11 | 173 | 304 | 210.9 | 88 |
| Conditional diversity | 180 | 19 | 3 | 179 | 311 | 216.0 | 90 |
| Complement | 161 | 10 | 13 | 160 | 312 | 234.1 | 78 |

The paired 95% bootstrap interval for Complement minus Next was −3.0 to +1.4 percentage points. Against conditional diversity it was −6.6 to −2.1 points. All 19 gains for conditional diversity came from the 217 questions with two supporting session IDs (53 to 72 complete). All three losses came from the 170 with one supporting session (111 to 108). The remaining 51 needed more sessions than two messages could cover. Conditional diversity gained the first marked message on six questions and lost the last one on 18.

All methods exposed residual marked evidence on the same five of 30 abstentions. None selected a designated lure in 48 synthetic controls. No synthetic selection changed, so this gives little information about stale or misleading evidence. With marked turns removed on the 221 confirmation questions, the second pick differed from Next on 103 for Different session, 57 for Conditional diversity and 69 for Complement.

## Blinded review of nine partial answers

The same AI reviewer revisited all nine intact partial cases from the [single-message audit](sufficiency_results.md). Next and Complement selected identical pairs eight times, yielding ten distinct items. Judgments were locked at `79d06a47` before identifying policies. Next completed four answers, repeated evidence four times and added unrelated text once. Complement completed five, repeated evidence three times and added unrelated text once. No conflicts were observed. The sole gain depended on accepting an approximate sum under the benchmark rubric. Overlap between the groups remained unknown. This small review did not assess either diversity control.

## Exploratory check with the first three results protected

After seeing the displacement at rank two, we tested a later insertion. On the same query cues, if the first four results all come from one conversation occurrence, move the earliest result from another occurrence in ranks five through eight into fourth place. Preserve the order of all other results. Leave the order alone if an occurrence needed for the decision is unknown.

| Results shown | Changed sets | Original complete | Fourth-slot complete | Original budget | Complete gained / lost | Lost last marked message |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 164 | 164 | 164 | 0 / 0 | 0 |
| 3 | 0 | 220 | 220 | 220 | 0 / 0 | 0 |
| 4 | 44 | 252 | 258 | 257 | 6 / 0 | 1 |
| 5 | 30 | 278 | 281 | 281 | 3 / 0 | 1 |
| 6 | 19 | 292 | 292 | 292 | 0 / 0 | 0 |
| 7 | 4 | 301 | 301 | 301 | 0 / 0 | 0 |
| 8 | 0 | 309 | 309 | 309 | 0 / 0 | 0 |

At four results, confirmation coverage rose from 127 to 130. Across all aligned questions the original budget allowed five gains and zero losses of complete coverage. No new abstention cases exposed marked evidence. The first three results and the set of eight were verified for every question.

The benchmark supplies conversation occurrence indices. Live memory records may lack session IDs, and timestamps alone cannot identify a conversation. Before changing the engine or either server, validate on fresh histories with actual session metadata, missing IDs, stale facts and a fixed token budget. Check answer quality on the displaced cases and include questions that need only one conversation.

## Reproduce

Use the [confidence study](confidence_results.md) snapshot and caches with the original global rankings. Run from the repository root with a new output path. The two-message replay produced byte-identical per-question metrics on a second run. The review command checks the worksheet fingerprint before scoring. Keep worksheets and source texts local.

```sh
python benchmarks/complement_score.py INPUT public-scores.jsonl hard-scores.jsonl synthetic.json synthetic-scores.jsonl outcomes.jsonl
python benchmarks/complement_prefix.py INPUT public-scores.jsonl
python benchmarks/complement_review.py INPUT public-scores.jsonl negative-scores.jsonl hard-scores.jsonl --labels benchmarks/complement_labels.txt
python -m unittest discover -s benchmarks -p 'test_*.py'
```
