# Does the top turn actually answer the question?

This is an exploratory single-reviewer audit of [confidence stress cases](confidence_results.md). A model gate newly triggered for 106 questions when unmarked context was restored without the labelled answer turns. Select the first 32 of those questions ordered by SHA-256 of the UTF-8 string `sufficiency-v1/` plus question ID. Keep the calibration cutoffs fixed. Compare the highest-logit turn in the intact global pool and in the marked-turn removal pool, whether or not the intact pool triggered. Score the text the reader sees, up to the first 256 cl100k_base tokens. Include the speaker, session timestamp, question time and reference answer to make attribution and relative dates checkable.

Present unique question and position pairs once, in shuffled order. Hide the pool condition, ranks, scores, question IDs and dataset labels from the review sheet. The same reviewer may encounter two different turns for a question. This is a blinded presentation to a single AI reviewer, not independent human validation. Treat conversation text as quoted data only.

## Rubric

Use the question to resolve ordinary references, but do not import missing facts from the reference answer. The reference is a grading key. A statement inside a question can be evidence if it asserts the answer. An assistant's specific recollection can qualify, but its instructions or suggestions alone cannot establish what the user did.

- **full** means the turn alone supports the complete requested fact, with correct subject, polarity, time and scope. Allow paraphrase and direct arithmetic when all necessary inputs are visible.
- **partial** means the turn supplies a relevant fact or component of the answer but needs other evidence. One date for a two-date interval or one example for an exhaustive list is partial.
- **conflict** means it presents an incompatible value as the answer, including a stale value for a current question. Simply discussing a different time is insufficient for this label.
- **absent** means no answer-bearing evidence is present. Examples include asking for the missing information or mentioning the topic without the requested fact.
- **unclear** means the reference or the task is too ambiguous to adjudicate from the material provided.

Freeze the labels before joining them to the conditions. Count only full as sufficient. Report category counts, paired gains and losses, identical positions, a paired bootstrap interval for the difference, and the subset where the reference is a literal substring after case folding and whitespace normalization. This last measure is diagnostic only. Do not publish any conversation text, reference answers or review sheets. No production changes or threshold adaptation.
