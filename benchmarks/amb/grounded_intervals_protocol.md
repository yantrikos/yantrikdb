# Can a duration-only answer safely include its supporting dates?

Use the same September BEAM reader ledger and manually reviewed cases as the [interval audit](interval_review_results.md). This is retrospective. Do not call a model or change any score. Compare all 120 B draws across 40 temporal questions. Count questions as well as draws. The 14 previously reviewed questions were selected on failures. Report those separately from the other 26, which are also from an exposed benchmark.

## Policy

Read only the question and the actual memory section in the saved reader request. Split requests for an interval into two event descriptions. Rank explicit calendar mentions in user-labelled messages independently for each event, using lexical overlap, rarity and proximity. Ignore assistant suggestions and unattributed continuations. Do not infer dates from session timestamps. For this replay only, normalize omitted years to 2024 as in the prior audit. Refuse missing, weak, tied or conflicting candidates. Keep the source message number, turn and date span for each choice.

Choose the dates before inspecting the answer. Only append the dates to a bare numeric day or week answer if the proposed interval independently equals it. Preserve every other answer verbatim. Compare against an ablation that trusts the selected dates even when the duration disagrees, solely to diagnose prevented mistakes. Reject unsupported units, explicit inclusive requests, reversed directional claims and ambiguous endpoints.

## Outcomes

Primary comparison uses only questions whose supplied answer key has exactly two distinct unambiguous explicit dates and a single numeric day or week quantity equal to the elapsed calendar interval. Report exclusions. Score exact date pair plus elapsed duration using the same parser before and after, alongside duration alone. Show gains, losses, wrong new date pairs and abstentions. Count how many distinct questions improve. A date pair alone cannot establish semantic event identity. Preserve answer text and scores, including any conflicts with the answer key. Compare additions on the 13 manually verifiable questions against the reviewed dates separately.

As a negative control remove every delivered memory block mentioning either selected date, one endpoint at a time, and repeat selection. Report any new additions after removal. Test ambiguous dates, misleading suggestions, leap years, source pointers and unchanged answers using independent fixtures. Any wrong date addition or unsupported replacement rules out shipping this policy. A clean replay would justify a fresh evaluation only.
