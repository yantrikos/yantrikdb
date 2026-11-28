# Changelog

All notable changes to YantrikDB. The repository had no changelog file; this
one starts with the changes that are currently under review, so a release note
can be written from it. Format: [Keep a Changelog](https://keepachangelog.com/).

## Unreleased

### Changed — pattern mining (`run_pattern_mining`)

Pattern mining is off by default; the entries below only affect hosts that opt
in.

- **Evidence decides confirmation.** `occurrence_count` and `last_confirmed` no
  longer count a run. A pattern is confirmed only when new evidence appears
  (a mention not seen before), decays when evidence is lost, and is *touched*
  when the same evidence is seen again. `entity_bridge` carries the true
  mention count as `context.mentions`; the capped `evidence_rids` list is what
  is shown, not what is counted.
- **Evidence comes from one namespace.** Triggers whose rids span namespaces
  are dropped downstream, so the sample is drawn from the namespace that
  mentions the entity most. Ties break on the namespace name, which keeps two
  runs over the same store identical.
- **Bridge `context` keys changed.** `bridge_score`, `entropy` and `idf` are
  out; `balance`, `support`, `breadth`, `mentions` and `idf` (bounded to
  `[0, 1]`) are in. `confidence` is capped at 0.99 instead of clipping to
  1.0, so rows written by the old formula can be told apart and re-scored.
- **`entity_bridge_min_confidence` / `entity_bridge_max`** are new knobs: a
  floor under the persisted confidence and the number of *new* bridges a run
  takes in.

### Added

- `PatternConfig` is `#[non_exhaustive]`. It is a public knobs struct that
  gains fields as miners are added; without the attribute every addition broke
  callers that build it with a struct literal.
