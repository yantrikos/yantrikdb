# Can one conversation lead to another?

Keep the full adaptive result, including its order, under the same eight slots and 304 text tokens. Choose the highest-scoring visible turn with an eligible topic match or adjacent clue. A follow-up may use its text, speaker and session ID. Reference messages and source calendar days participate only in scoring the experiment.

Run one extra top-40 search over the original time range. Keep active, unsuperseded messages outside the anchor session and outside the original pool. The comparison shares duplicate queries. Each policy gets at most one extra read and one extra local embedding. Distinguish all-query diagnostics from the number of reads needed with open slots.

* Topic uses the question stripped of speaker names and stop words.
* Expansion adds up to three content stems from the anchor absent from the question. Select words occurring in at least two of the first 40 results, preferring the least frequent and breaking ties by position. Use their original surface forms.
* Remaining searches only topic terms absent from the anchor. If none remain it uses the topic query. Expansion likewise falls back to topic when no term qualifies.
* Compare with using only the existing pool. This separates gains from filling spare capacity from gains requiring a new search.

Select additions from outside the anchor session in descending conversation score against the original question, with a rank bonus of 2 / (1 + r / 8) for new results at zero-based search rank r. Only eligible turns can be added. Keep the original adaptive result even if a new candidate has a higher score. Count missing evidence recovered in the pool, complete and any evidence in eight, added text, and complete gains requiring evidence outside the original pool. Report results separately on questions spanning calendar days. As a diagnostic, also measure a separate page of up to four additional turns at 256 total additional text tokens. Keep this page out of the main metric.

Use the same two development LoCoMo histories, eight comparison histories and 470 non-abstention LongMemEval S questions as the adaptive benchmark. Compare both forms of chaining across both datasets. Require more complete results than both controls overall and across days in both comparison sets, including cases recovering absent evidence, before offering an opt-in search. Reusing these histories makes the results exploratory.
