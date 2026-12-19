# Spending extra text on strong missing clues

The ordinary session selection produces at most eight turns. Pack it at 240 text tokens. Preserve that whole ordered prefix. When a slot is open, consider additional eligible turns from the same pool in descending conversation score, breaking ties by pool position. Skip turns that do not fit. Cap the combined text at 304 tokens, retain the eight-slot limit and use no additional searches. A high-scoring turn already present still counts when setting the threshold. Selection cannot see reference labels, the correct day or evaluation categories.

Compare with the existing prefix-preserving widening at 272 and 304, which only revisits the original eight. Also test both larger caps with all eligible candidates in score order followed by the original turns. These controls distinguish expanding the candidate set from choosing when to stop. Count complete and any visible evidence, paired complete gains and losses, multi-day and multi-session completion, added text, number of expanded responses and number of added turns cited. Use actual text token counts, excluding metadata, with the previous pinned Model2Vec and tokenizer. These are reused histories. The results are exploratory retrieval measures.

On the 230 development questions, compare the first 1 through 6 or 8 eligible candidates, minimum absolute scores of 4, 6 or 8 and fractions 0.5, 0.67, 0.8 or 1 of the strongest eligible score. Carry two choices forward.

* Economical requires 80% of the strongest score. It completed 137 of 230 with 8.29 mean additional tokens, best completion under the 272 control's mean cost and the lowest cost at that completion.
* Wider requires 67%. It completed 138 with 14.95 mean additional tokens, the least spent at the highest completion among the adaptive candidates.

The development baseline completed 131. Preserving it at 272 and 304 completed 133 and 139, using 12.76 and 23.99 extra tokens on average. Evaluate both choices on the eight other LoCoMo histories and all 470 LongMemEval S questions. To offer a mode, require at least as many complete and multi-day results as the 272 control on each dataset and less extra text than the 304 control on each. Require all baseline turns to remain in order. Prefer the cheaper choice if both qualify. Keep existing defaults.
