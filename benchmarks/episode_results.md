# Single-search episode selection

On eight comparison histories, **700 of 1,289 questions** had every required message visible in the first eight slots, up from **678** with the original order. The selector recovered 40 and lost 18. It kept the first three hits and never exceeded the original text token count on any question. This is an opt-in English conversation experiment. It does not change default recall.

## Using the Python helper

Store each turn with trusted `metadata={"speaker": author_name}` and a body or a single `Name: body` string. Use the same spelling for the prefix and metadata. Use one current, single-namespace search with full text and no chronological ordering. The example needs the optional packages `nltk` and `tiktoken`. No NLTK corpus download is needed.

```python
import tiktoken
from yantrikdb.episode import select_episode_hits

enc = tiktoken.get_encoding("cl100k_base")
query = "What murals did Maya paint?"
hits = db.recall(query=query, query_embedding=db.embed(query), namespace="team",
                 top_k=40, skip_reinforce=True, expand_entities=False)
selected = select_episode_hits(query, hits, count_tokens=lambda s: len(enc.encode_ordinary(s)))
```

The helper uses only those hits. It removes superseded records, rejects duplicate IDs or mixed namespaces, and preserves eligible order when speaker labels are missing. It returns original dictionaries with their engine scores. Never sort them again by score if you want the selected order. It performs no further reads or reinforcement.

The selector removes known speaker names from the query, stems the remaining content words and weights matches by their rarity within the returned pool. It favors messages authored by a named speaker and discounts questions. Up to five swaps improve the suffix while conserving token credit. It never inserts a turn longer than 256 tokens. Existing long turns are left intact when retained. Token accounting covers text only, excluding wrappers, metadata and other prompt overhead.

## Comparison

The [protocol](episode_protocol.md) and [frozen implementation](https://github.com/yantrikos/yantrikdb/commit/4668e4a2) precede the eight-history comparison. We had previously used these LoCoMo histories in other experiments. This is exploratory evidence. We scored retrieval of complete evidence, without an answer model, images, or a judge.

The two development histories contained 230 eligible questions. Original order completed 120. The single-search version completed 125, compared with 122 when we rewarded additional terms and sessions. Both extra-search variants completed 127. We chose single search without the extra reward as the primary comparison before evaluating the other eight histories.

Of 1,682 remaining questions, 375 adversarial questions, eight with unresolved references, eight requiring more than eight turns and two with missing references were excluded. Complete requires every cited message in full under the 256-token per-turn display cap. Any requires at least one. Multi covers the 277 questions with references in several sessions. Older covers 714 with evidence over 90 days old. Pool counts questions with all reference IDs available before selection.

| Method | Pool | Complete | Gained / lost vs original | Any | Multi complete | Older complete | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First eight of 40 | 870 | 678 | 0 / 0 | 836 | 30 | 311 | 236.17 |
| Single search | 870 | 700 | 40 / 18 | 858 | 35 | 326 | 230.53 |
| Single without author bonus | 870 | 689 | 32 / 21 | 843 | 36 | 317 | 230.96 |
| Extra depth | 956 | 698 | 41 / 21 | 859 | 36 | 326 | 230.87 |
| Split question | 930 | 698 | 42 / 22 | 856 | 36 | 326 | 231.01 |
| Single with coverage reward | 870 | 671 | 27 / 34 | 826 | 33 | 310 | 230.45 |
| Extra depth with reward | 956 | 668 | 29 / 39 | 823 | 34 | 312 | 230.77 |
| Split with reward | 930 | 667 | 25 / 36 | 821 | 34 | 311 | 230.86 |
| Reward without author bonus | 870 | 664 | 26 / 40 | 815 | 32 | 303 | 230.64 |

The change in complete cases by history was −2, +5, +5, +5, +4, +3, +1 and +1 in dataset order. Single search gained seven multi-session cases and lost two. It gained 46 any-reference cases and lost 24 overall. It changed the selected list on 1,024 questions. The gain on older memories was 23 wins against eight losses. The author bonus helped overall, though the variant without it completed one more multi-session question.

Extra depth requested 80 after the initial 40 and retained the original eight in the candidate pool. Split used up to two additional 20-result queries, alternating distinct topic words between them. Against the single-search selector, depth gained seven and lost nine, while split gained six and lost eight. Each gained one multi-session case. With message features prepared in advance, median search and selection times were 8.73 ms for single, 22.31 ms for depth and 17.98 ms for split. These measurements exclude database population and pool construction. Additional searches did not justify their cost here.

## Verification and limitations

A separate replay populated speaker metadata and ran the Python helper on actual hits. It matched the frozen reference's ordered selections on all 1,519 eligible questions across both splits. In the first verification run on the eight comparison histories, median recall time was 9.06 ms and median total time including parsing, stemming and tokenization was 11.58 ms. Local timings vary with machine load. In a synthetic current-only store, every query path returned the corrected room and excluded the superseded and foreign rooms.

The reference stores have two named speakers per conversation. Testing in a different domain, with ambiguous names, noisy labels and corrections, is still needed. The selector cannot recover turns absent from its input. In the eight histories just 74 of 277 multi-session questions had all their evidence in the initial 40. The results do not establish answer accuracy or a BEAM score.

## Reproduction

Build the Python package from this branch using the bundled 64-dimensional model offline. The measured native binding was built from `5b605d8f`. The pure Python helper is on the integration branch. The scripts check the same LoCoMo snapshot hash as `temporal_expansion.py`. Tested with NLTK 3.9.2 and tiktoken 0.12.0 with the cl100k_base encoding available locally. Run each replay for both `dev` and `held`. The latter is the eight-history comparison split.

```sh
python benchmarks/episode_replay.py /path/to/locomo10.json held
python benchmarks/episode_verify.py /path/to/locomo10.json held
python -m unittest discover -s benchmarks -p "test_*.py"
python -m pytest -q tests/test_episode_selection.py tests/test_engine_rerank.py tests/test_rerank.py tests/test_select_thread_evidence.py
```
