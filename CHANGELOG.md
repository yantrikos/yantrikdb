# Changelog

All notable changes to YantrikDB, starting with 0.25. Earlier releases are
described in the [GitHub release notes](https://github.com/yantrikos/yantrikdb/releases).
Format: [Keep a Changelog](https://keepachangelog.com/). The maintainers keep
this file up to date; contributors are welcome to add an entry under
`Unreleased`, but it is not required.

## Unreleased

### Added

- Chunking with a Python-side embedder: the detected embedder window now
  survives a restart when the embedder object declares a `fingerprint` or
  `digest` string attribute (the same attribute `check_embedder_identity`
  reads; it is trimmed and an empty or whitespace-only value counts as not
  declared). While such an embedder is attached, its declared identity keys the
  persisted window and outranks the engine's own digest — a `with_default()`
  store with a Python embedder no longer files that window under the bundled
  model. An embedder that declares nothing stays in-process only:
  `detect_embedder_window()` raises a `UserWarning` (worded separately when an
  identity is declared but the metadata write failed), and `stats()` gains
  `embedder_window_persisted` (`bool`) — set when a probe saves the window and
  when a reopen adopts it, cleared whenever the window is reset. Rust:
  `YantrikDB::set_runtime_embedder_identity(digest)` (empty/whitespace-only
  means "not declared"). Nothing here writes `meta.embedder_digest` or changes
  pack trust (#317, #406).
- **`derived_support(rid)` read-only traversal (#88).** Returns typed rows of
  `(class, derived_id, support_total, support_surviving)` for derived objects
  resting on a support memory: `consolidation` (`consolidation_members`),
  `claim` (`claims.source_memory_rid`), `pattern` (bounded `pattern_evidence`
  sample, <= 64), `synthesis` (direct sources + flattened leaves),
  `derived_link` (`record_links` `derived_from`; derived = `source_rid`,
  support = `target_rid`). Support survives when the memory exists and is not
  tombstoned; mounted-pack targets count as lost. Rows for derived objects
  that are themselves tombstoned or invalidated are dropped; a synthesis
  written to both `consolidation_members` and `synthesis_dependencies` is
  reported once, as `synthesis` (D5), and `superseded` syntheses are left out
  (D6). Claims closed by `correct()` stay listed (the row records support
  history); `forget()` removes a memory's claims completely (#467), so they
  disappear from the result rather than showing as 0 surviving
  (`forget_keep_text()` leaves them with `support_surviving = 0`).
  `DerivedSupportClass` is `#[non_exhaustive]`. Not covered: move DAG,
  `rules.source_evidence_rids`, `claims.source_lineage` (#323), triggers.
  Strictly read-only: no delete cascade, no status transition, no min_support
  policy.

## 0.32.1 — 2027-01-01

Fixes around deleting: text that stayed after `forget()`, and memories that one
namespace could delete in another.

### Upgrade notes

- The database format does not change (schema 58).
- **The first start erases summaries that could still hold the text of a
  forgotten memory**, and brings their other sources back (#485, #487 below).
  That includes summaries someone corrected. If you forgot one of the sources of
  a corrected summary with 0.31 or 0.32 and need what the correction said, save
  it as a memory of its own before you upgrade.
- Upgrade all stores that sync with each other.
- Coming from 0.30.0 or earlier, read the notes for 0.31.0 below first.

### Fixed

- **A conflict no longer joins two namespaces (#483).** Facts about the same
  subject in different namespaces ("Alice works at ...") were recorded as one
  conflict. It showed one namespace what the other says, and resolving it with
  `keep_a`, `keep_b` or `merge` deleted a memory of the other namespace. The
  maintenance cycle did the same with conflicts of type `minor` that versions
  before 0.15.1 had recorded. Now:
  - both conflict scans stay inside one namespace, and `create_conflict` refuses
    two sides from different ones;
  - open conflicts between two namespaces are dismissed at the next scan or
    maintenance cycle, and until then they can only be dismissed or resolved
    with `keep_both`. If one side is a claim without a memory, only the store
    that recorded the conflict dismisses it, and only when no claim of the same
    content is in the namespace of the other side;
  - `resolve_conflict` refuses a `winner_rid` from another namespace.

  A `relate()` edge has no namespace of its own and counts as `default`. So a
  `relate()` fact is no longer compared with facts stated in another namespace.
  Stores that replicate need this version on every peer: an older one can still
  delete across namespaces and pass the deletion on. Memories that were already
  deleted this way stay deleted.
- The scan that ends an older fact when a newer one replaces it (`valid_to`)
  also ended the same fact in other namespaces.
- Dismissing a conflict that is not open writes nothing to the replication log.
- **`forget()` left the text in some summaries (#485, #487).** A summary or
  synthesis made from a forgotten memory now always goes, and its other sources
  come back:
  - also when it was made on another store that had not heard of the forget yet.
    Before, every store kept it, with the text;
  - also when someone had corrected it. Before, a corrected summary stayed if it
    no longer repeated the memory, but its history, its operations and the file
    still held the first text. **What the correction said goes with it**, so
    record a correction that is worth keeping as a memory of its own before you
    forget one of the sources.

  The first open erases what earlier versions left behind.

## 0.32.0 — 2027-01-01

### Upgrade notes

- The database format does not change (schema 58), and there is nothing to do
  on the first start.
- Coming from 0.30.0 or earlier, read the notes for 0.31.0 below first: that
  step erases forgotten memories for good.
- New entities get the type `person` much more rarely (#434, below). Code that
  looks for `person` entities will find fewer new ones; existing ones keep
  their type.
- An existing store can have the better keyword search that comes with this now:
  set `YANTRIKDB_PERSON_FILTER=off`. Its old labels otherwise still drop the
  words of names wrongly taken for people from the search. With a cross-encoder
  re-ranking the results, try it on your own searches first: short keyword
  queries got slightly worse there in our test, whole questions did not.
- Rust: `ThinkConfig` gains the public field `consolidation_namespace` and
  `MaintenanceCycleReport` the public field `observer_timestamps_pruned`. Code
  that builds them with a full struct literal must set them.

### Added

- The copy of the key that an unlocked vault holds is kept out of swap (Linux,
  macOS, Windows) and out of core dumps (Linux), as far as the system allows
  it. An unlock never fails over it. Rust: `vault::key_protection()` says what
  was granted. Not covered: the copies made while the key is in use, a program
  that can read the process's memory, and hibernation.
- Rust: `vault::wrap_for`, `opens_for` and `unlock_for`. A program that holds
  a key of its own can open a protected vault with it, beside the passphrase.
  Changing or removing the passphrase removes every such key, and one left
  behind by an older engine opens nothing.
- `think()` takes `consolidation_namespace`, `consolidate()` in Python takes
  `namespace`, and Rust gains `consolidate_in()`: merging similar memories can
  be limited to one namespace, with its own scan position and
  `min_active_memories` count (#462). Every other phase of `think()` still
  covers the whole store.
- The maintenance cycle removes expired observer timestamps from idle
  namespaces and reports the count as `observer_timestamps_pruned` (#381).

### Changed

- **Entity typing: no `person` from name shape alone (#434).** `classify_entity_type`
  no longer types a two-word Title-Case name as `person` — on a production store
  96–97 % of the entities typed that way were project, tool or phrase names
  (`Recovery State`, `Json Snapshot`). `classify_with_relationship` types an
  endpoint `person` only through a person-person relation, and only when that
  endpoint is name-shaped (`is_name_shaped`: one or two capitalised words the
  tech/prefix blocklists do not claim). Home-place, employment, project and
  concept relations keep their destination type but no longer force the
  subject to `person`. Forward-only: existing entity labels are unchanged (no
  re-typing, no migration).

### Fixed

- The first use of a downloaded embedder, `with_default()` included, no longer
  waits forever on a silent connection, or for a very long time on a crawling
  one. A crawling download is started again on a fresh connection, up to three
  times; after that there is no speed limit, so being slow never costs a new
  store the model.
- An event kind that goes quiet no longer keeps its expired timestamps in the
  observer state while other kinds in the namespace stay active (#381).

## 0.31.0 — 2026-12-25

### Upgrade notes

**Back up the store before the first start.** That start cannot be undone:

- The schema goes from 56 to 58. The content of every memory forgotten before
  the upgrade is erased for good and the file is rewritten once.
- Do not open the store with an older engine afterwards. 0.30.0 and earlier do
  not refuse it, but what they forget keeps its text, and no later start erases
  that.
- If other processes have the store open, the file rewrite may have to wait.
  `stats()["erase_scrub_pending"]` stays true until a later start or
  `scrub_erased()` finishes it. Upgrade all processes that share a store
  together.
- Rust: `MaintenanceCycleConfig` and `TickConfig` gain the public field
  `run_consolidation`. Code that builds them with a full struct literal must
  set it.

What behaves differently:

- **`think()` no longer merges similar memories unless you ask.**
  `run_consolidation` is now off by default, in `think()`, the maintenance
  cycle, the cognitive tick, the REST `/think` route and the bundled MCP
  tool. An automatic merge joined up to ten texts into one memory and took
  the originals out of recall, and since `forget` now erases for good,
  forgetting such a summary would take all of them.
  - **To get the old behaviour:** `think({"run_consolidation": True})`,
    `run_maintenance_cycle(run_consolidation=True)`, or in Rust the field of
    the same name on `ThinkConfig`, `MaintenanceCycleConfig` and `TickConfig`
    (new on the last two).
  - `consolidate()` and `consolidate_cluster()` work as before.
  - Existing summaries stay. `restore_from_consolidation(db, summary_rid)`
    brings the originals of one back; after that, forgetting the summary
    leaves them alone.
  - `think()` raises the `consolidation_ready` trigger only when merging is
    on. `redundancy` triggers still point out near-duplicates.
- Recall scores and order change only on queries where the selective-match
  rule fires (see Changed); on every other query the rule changes nothing.
  `YANTRIKDB_SELECTIVE_MATCH=off` restores 0.30.0 scoring at the next
  process start. The rule needs no schema change and no new API parameter.
- New stored state: when the rule raises a row, that row's impression is
  written with `weight_generation = -1`, a marker the ranking learner skips.
  0.30.0's learner does not know the marker, so before downgrading to
  0.30.0 or earlier, delete those rows:
  `DELETE FROM recall_impressions WHERE weight_generation = -1;`
  (run it with no engine open on the store).
- On queries where the rule fires, also:
  - rows whose score the rule raised carry the `why_retrieved` tag
    `selective_and_match`. An AND row it left unchanged is not tagged and
    behaves like any other row;
  - a raised row's recall impression is written with `weight_generation`
    -1. Feedback and caller-used labels on that row bind to the recall that
    served it, and the ranking learner never trains or validates on it
    (its score is not a function of the stored features). Real generations
    start at 0;
  - the confidence in `recall_with_response` and the demand ledger read
    differently: confidence uses the first row's similarity, which is lower
    when a low-cosine exact match leads, and demand records the best score,
    which can be higher;
  - the Python binding's `min_score_ratio` sets its cut from untagged
    (not raised) rows only, and does not trim a result made only of tagged
    rows.
- `recall_explained` reports a `selective_match` lane on every call while
  the rule is on, and the tuning fingerprint gains `selective=(...)` and
  `pfilter=...`.

- **`forget` now erases the content for good (#467).** It used to hide the
  memory from recall and leave its text in the store file, in the search index
  and in the operation log, from where stores that synced later received it.
  - **What goes:** text, metadata, vectors, revisions, extracted names and
    claims no other memory has, and the memory's content in the operation log,
    triggers, conflicts and patterns. The bytes are zeroed in the file. The rid
    stays as an empty tombstone with its reason, so do not put the content in
    the reason.
  - **What goes with it:** forgetting a consolidated summary also forgets the
    memories behind it; a synthesis goes with any of its sources.
  - **A summary of a forgotten memory** goes too, because it may repeat it, and
    the other memories it was made from come back to recall with the importance
    they had. A summary that someone corrected goes only if it repeats
    something of the forgotten memory.
  - **What does not:** recall query logs, the conversation ring, session
    summaries, exported packs and backups.
  - **To keep the text:** `forget(rid, erase=False)` and
    `forget_with_reason(rid, reason, erase=False)` in Python,
    `forget_keep_text` in Rust. Settling a conflict keeps the text of the
    memory that lost.
  - **On other stores:** they erase it when the forget reaches them, if they
    run this version. A store on an older one keeps its copy until it is
    upgraded.
  - **Upgrade (schema 58), cannot be undone:** the first open erases every
    memory forgotten before the upgrade, with the summaries made from it, and
    rewrites the file once. This needs
    as much free disk space again as the file and took 13 s for 490 MB.
    `YANTRIKDB_DEFER_ERASE_SCRUB=1` leaves the rewrite to `scrub_erased()`. The
    losing side of a settled conflict, and the memories behind a summary that
    was forgotten earlier, are left as they are.
  - SQLite older than 3.42 can no longer read the search index of the store
    file. This concerns other programs that open it, not the engine.
  - `forget` takes about 14 ms instead of 0.3 ms; writing and recall are
    unchanged. New in `stats()`: `erased_memories`, `tombstoned_with_text`,
    `erase_scrub_pending`, `erase_wal_pending`.

### Added

- `YANTRIKDB_PERSON_FILTER` (default `on`, today's behaviour). `off` keeps
  the user's full FTS keyword list instead of dropping words of entities
  typed `person`. Measured and kept on: turning it off cost literal lookups
  on bundled-64 stores.
- `YANTRIKDB_SELECTIVE_MATCH` (`floor` | `off` | `lift`) and
  `YANTRIKDB_SELECTIVE_MATCH_RHO` (defaults 1.30 for `floor`, 1.05 for
  `lift`; values above 3.0 are clamped to 3.0), both in the tuning
  fingerprint.
- The `why_retrieved` tag `selective_and_match` on every row whose score
  the rule raised, and a `selective_match` lane in `recall_explained`:
  mode, AND count, trigger or abstention reason, rows matched, the
  reference score, each raised row's score delta, and AND rows it left
  unchanged (listed as `unchanged`).
- `forget_with_reason`: `YantrikDB::forget_with_reason(rid, reason:
  Option<&str>)` in the Rust core and `YantrikDB.forget_with_reason(rid,
  reason)` in the Python binding forget a memory and record the reason
  on its tombstone (`memories.tombstone_reason`). The reason is stored
  trimmed, the first recorded reason wins, and a blank reason is
  rejected. `forget()` now delegates to `forget_with_reason(rid, None)`,
  and replicated forget ops carry the reason to peers: applying a
  forget op now writes `tombstone_reason` on the receiving store.

### Changed

- **Recall's selective-match floor.** When the user's own keyword groups
  (two or more) match 1 to 4 records together, those records, if already
  candidates, are floored relative to the query's top score: their
  relevance is raised toward 1.30 times the best eligible similarity,
  in proportion to their keyword strength, and their score becomes the
  larger of the old score and the composite at that relevance. At most
  four rows per query move, none moves down, and no candidate is added.
  When the person-name filter has shortened the keyword list, the rule
  uses one extra AND query over every word the user typed. On by default;
  `YANTRIKDB_SELECTIVE_MATCH=off` turns it off, and `lift` selects the
  alternative form for experiments (it failed a labelled-question gate on
  bundled-64 stores). Measured on a copy of a production store, 600
  literal-lookup probes per store, hit@1:
  - MiniLM-384: 0.9317 -> 0.9783;
  - potion-8M-256: 0.910 -> 0.975;
  - bundled potion-2M-64: 0.792 -> 0.980.

  Labelled questions, paraphrases, the reranked path and LongMemEval-S were
  neutral within their gates (the largest change was labelled MRR@10
  -0.0010 on bundled-64). Recall latency stayed within 1% (p50 +0.89%,
  p95 +0.12%).

  A local-model judge read the rows the floor promoted into the top 10 of
  triggered labelled and paraphrase questions, and the rows they displaced.
  Share judged to answer the question, promoted vs displaced: 0.42 vs 0.60
  (MiniLM-384), 0.43 vs 0.60 (potion-8M-256), 0.36 vs 0.21 (bundled-64),
  with 5, 5 and 14 displaced rows. So on natural questions at 384 and 256
  the floor displaced answering rows more often than it promoted them; the
  samples are small. The gain is on literal and identifier lookups.

- `tuning_fingerprint()` now also records the keyword-boost override, the
  lane quotas and the phase 2.5 switch, so runs with different settings no
  longer share a fingerprint.
- Comments that said the keyword boost had been removed are corrected; the
  boost is live and its weight is documented with the dose curve behind it.

### Fixed

- A consolidated summary that lost a conflict took every memory behind it out
  of recall, also those the conflict was not about (#472). Now only the
  memories that state the losing claim go with it, and the others come back
  with the importance they had. Those the winning summary was made from too
  stay behind it. A summary made from a memory that loses is undone in the
  same way, because it would go on repeating it. The upgrade brings back what
  was hidden like this before. Memories that lose a conflict now have the
  tombstone reason `conflict_lost`; it was empty.
- Syncing into a store that already holds a lot is much faster (#466). After
  every batch of synced changes, every known entity name was split and
  compared against every active memory, and every existing link was written
  again. Names are now looked up by their first word and only missing links
  are written, with the same links as before. On a store of about 9,500
  memories and 11,200 entities the step took 0.5 s instead of 29 s.
  `backfill_memory_entities` and maintenance use the same code.
- Sync no longer skips changes that arrive late (#465). A peer's position
  was a time, and a change keeps the time it was made, so one that reached a
  hub after newer changes was never passed on, with no error. The same could
  happen on one store with two writers. Changes are now handed out in the
  order they arrived. `extract_ops_since` with an op id does this too, so
  existing callers are fixed once the store they read from is upgraded.
  - New calls that also cover filtered pages: `extract_ops_page`,
    `get_peer_cursor`, `set_peer_cursor`, `reset_peer_cursors`.
  - **Upgrade (schema 57):** existing changes are numbered once, and stored
    peer positions are cleared. The next sync reads each peer from the
    beginning, skips what is already there and brings in what was missed.
    Upgrade the stores others read from first; if you did not, call
    `reset_peer_cursors()` once after they are upgraded.
  - `sync_bidirectional` and `SyncClient` refuse two stores with the same
    actor id (a copied file): each would silently ignore the other's changes.
  - `sync_bidirectional` on encrypted stores sent empty changes that the peer
    then counted as done. It now sends their contents.
  - `SyncClient` only ever sent a store's first 1,000 changes, and failed on
    a correction that carries a new vector. Both are fixed, also towards a
    peer on 0.30.0.
- Synced changes now have the same effect whatever order they arrive in.
  They can arrive out of order when a peer was offline while others synced
  through a hub, or when a store fills a gap left by an earlier sync.
  Before this:
  - a forgotten memory came back, with its text, when its record arrived
    after the forget; the losing side of a resolved conflict came back too;
  - a correction that arrived before its memory was lost for good, and an
    older correction that arrived last replaced the newer text;
  - a memory merged into a summary showed up again beside it, and a
    summary could land in the `default` namespace;
  - an unlink, a conflict resolution or a trigger step that arrived before
    the thing it changes was lost, and an old unlink removed a newer link.

  A store that syncs a forget for a memory it never received now keeps an
  empty tombstoned row for it. Forget ops carry the memory's namespace.
- The credential vault no longer replaces its key when the key cannot be
  read (#460). A failed read counted as "no key yet", so
  `vault_encryption` and `set_passphrase` could write a new key over the
  old one and leave every stored credential unreadable. They now return the
  error and change nothing. Also fixed:
  - `set_passphrase` and `remove_pin` write all their rows or none; stopping
    halfway through a passphrase change left a vault no passphrase opened;
  - two programs opening a new vault at the same moment get the same key;
  - `is_protected` and `has_pin` report true, and `verify_pin` false, when
    the wrapped key is there but cannot be read.
- **Explain pool rows carry their score and its breakdown (#430).** A
  pool row in `recall_text(..., explain=True)` / `recall_explained`
  exposed only the quantized `score_q` and no contributions, so the
  score read as absent under its own name and nothing said why a
  candidate sat at its pool position. Each row now also carries
  `score` (the final composite at full precision), `contributions`
  (the same `ScoreContributions` the row's returned hit reports, one
  object, so the two cannot disagree), and every factor that produced
  the score, stamped where the pipeline applied it: the policy and
  query-valence factors inside the composite, the valence, rescue or
  pack trust factor the row was admitted with, the additive keyword
  boost, the graph and agreement multipliers, what the selective-match
  rule and keyword slot reservation each added, and the synthesis
  representation preference. Composing those factors in pipeline order
  lands on `score`, and the row says whether it does:
  `contributions_complete` is computed at the snapshot rather than
  asserted, with `unitemized_lanes` naming a lane that moved the score
  without a factor when the snapshot knows it. That flag exists
  because the first cut of this surface missed the reserve, the rescue
  lift and the selective rule, which between them moved about a fifth
  of returned hits on a LongMemEval check while the breakdown still
  read as complete.
- `recall_refine` now removes previously seen records before selecting
  the final results. Other eligible matches can fill those slots, and
  confidence, coverage and hints reflect the unseen results.

- Historical recall checks creation dates and supersession links before
  selecting the final results. A later plan or a plan already replaced at
  the cutoff can no longer take the last result slot.

- **Recall no longer scores a keyword-lane record twice.** The phase 2.5
  per-keyword anchor scan took its "already seen" set as a snapshot and
  never updated it, so a record that matched two anchor groups and was not
  found by the vector lane entered the candidate pool twice. The scan now
  keeps a running seen-set and deduplicates what it admits. Measured on a
  copy of a production store across three embedders, the labelled
  questions, LongMemEval-S and 900 literal and identifier probes, it changed
  no final result. `YANTRIKDB_PHASE25_DEDUP=off` restores the old behaviour.
- Global recall with a narrow creation-time window can now recover a
  matching memory that stronger out-of-window vectors pushed past the
  candidate cap. This applies when the complete window fits the candidate
  budget. Results can change even near the limit. In a 9,999-row tail
  window, one of 24 text queries gained a valid keyword hit at rank seven.
  Diagnostics distinguish the requested parent budget from the number
  of live parents fetched. Only the fallback can report a binding cap.
  Named namespaces and event-time bounds retain their existing paths.
- **`relationship_insight` finds hubs it used to miss (#431, #432).** It
  limited its candidate query to 10 rows before filtering entities, so ten
  id-like hubs could hide a real one ranked below them.
### Behaviour changes (provenance port follow-up)

- **Consolidation no longer writes `Supersedes` edges.** A summary is not a
  newer value of its sources. Destructive consolidation now writes a
  `DerivedFrom` lineage edge (summary → source) through the engine-internal
  link path, in the same pass as the `consolidation_members` rows: no
  single-successor gate and no `caller_used` ranking labels. Previously, a
  source that already had a successor made consolidation fail mid-commit
  with `SupersedeConflict` after the summary row had landed, leaving an
  orphan summary with no membership rows on every pass; and the
  `Supersedes` edge hid consolidated sources from
  `recall(include_consolidated=true)`. Lineage remains available in
  `consolidation_members` and `metadata.consolidated_from`.
- **Consolidation opt-out is one documented key:**
  `metadata.consolidation = "never"` excludes a record from the automatic
  similarity scan (`consolidate()` / `think()`), as seed and as member.
  There is no alias: no `record_class` value and no `metadata.source`
  value opts a record out. Explicit calls (`consolidate_cluster`,
  `summarize_cluster`, `record_synthesis`) do **not** honour the opt-out —
  they merge the rids they are handed.
- **`source_provenance` is out of the Consolidation idempotency digest.**
  The engine stamps each source's stored `source` into summary metadata
  under `source_provenance`; being engine-derived, it is excluded from the
  tag-3 payload digest (#330's rule), so keyed summaries and
  `record_synthesis` evidence claims written before the stamp existed
  replay on an honest retry instead of failing with `IdempotencyConflict`.
  The key remains in the stored metadata.
- **`memories.origin_actor` is stamped on every write path** with the
  writing engine's actor id — `record`, `record_text`, `record_batch`,
  `record_queued`, and `record_with_rid` (pack import / cluster apply,
  which previously left it NULL). Replication carries the stamp: a
  follower's row keeps the leader's `origin_actor`.

## 0.30.0 — 2026-12-15

### Upgrade notes

- Schema unchanged (v56). Rolling back to 0.29.0 opens the same store.
- Rust API:
  - `YantrikDbError` gains `LinkedRecordDeferredDuringReembed`, so an
    exhaustive `match` needs a new arm.
  - `SubstitutionCategory` gains the public fields `effective_mode` and
    `mode_source`; code that builds it with a struct literal must set them.
  - New: `fact_keys`, `FactKeyListing`, `FactKeyHeads`, `FactKeyHead`,
    `FACT_KEYS_MAX_LIMIT`, `fact_key::normalize_fact_key_prefix`.
- Behaviour: `record_with_links` is now all-or-nothing; a refused link no
  longer leaves its record behind.

### Fixed

- **`record_with_links` commits the record and its links in one transaction
  (#423, #424).** It used to commit the record, then insert each link
  separately, so a link the engine refused (for example a `supersedes` link to
  a record that already has an active successor) raised an error but left the
  new record behind as a second current version of its fact, surviving a
  reopen. The links, their oplog entries and the entity work now go in the
  record's own transaction: if any link fails, nothing is committed and the
  reserved vector slot is released. Contributed by @anesthetised with a
  forced-failure test that checks every table, the vector index, pending work
  and fact heads.
  - During a re-embedding cutover, a call with links now returns the new
    non-retryable `LinkedRecordDeferredDuringReembed` instead of queueing a
    record that would land without its links. A call with no links behaves as
    `record()` does.
  - `record_with_links_partial` keeps its contract (the record commits first,
    then per-link outcomes).
- **`fact_key_heads` no longer walks the whole namespace (#425).** Its
  `ORDER BY created_at` led SQLite to use `idx_memories_source_turn`
  (namespace, created_at, …) and scan every row of the namespace instead of
  the v56 `idx_memories_fact_key` partial index, so a named-fact lookup
  slowed as the store grew: 46-52 ms at 6,300 records against 0.03 ms
  through the right index, measured on a synthetic store with engine 0.28.0.
  The statement now pins the index (`INDEXED BY`), and the plan test plans
  the exact statement the engine runs; the old test planned a shorter query
  without the `ORDER BY` and could not see the problem.
- **`substitution_categories()` reports the mode the conflict scan applies
  (#312).** Since 0.29.0 (#417) the relation registry decides each seeded
  category's mode, so the eight seeds conflict only under a relation
  (`relational`) while the stored `conflict_mode` column still says
  `exclusive`. The listing showed only the column, so it reported a mode that
  was not the one running. Each category now also carries `effective_mode`
  (`exclusive`, `relational`, or `multi` for never) and `mode_source`
  (`registry` or `stored`). One function decides the mode for both the scan
  and the listing, so they cannot disagree. `conflict_mode` keeps its
  meaning (the stored value). Rust: `SubstitutionCategory` gains two public
  fields.

### Added

- **`fact_keys(namespace, prefix, limit)`: enumerate named facts by key
  prefix (#427).** Read-only. Returns every named fact in the namespace whose key
  starts with `prefix`, in ascending key order, each with its current
  version(s) as `fact_key_heads` defines them (active, not the target of a
  selected active `supersedes` link), newest first, and each head's rid,
  `created_at`, text and metadata, so a caller can render values without a
  read per key. More than one head means two writers raced. One statement
  (one snapshot) walks the `idx_memories_fact_key` partial index as a range
  from the prefix and stops after `limit` keys (1 to 1,000);
  `truncated` says more keys matched, and a key is never split across the
  limit. The prefix is lowercased and uses the key alphabet; the empty
  prefix matches every key. Python: `db.fact_keys(prefix="",
  namespace="default", limit=100)` returns `{"keys": [{"key", "heads":
  [{"rid", "created_at", "text", "metadata"}]}], "truncated"}` and raises
  `ValueError` for a bad prefix or limit. Rust: `FactKeyListing`,
  `FactKeyHeads`, `FactKeyHead`, `FACT_KEYS_MAX_LIMIT`,
  `fact_key::normalize_fact_key_prefix`. A plan test plans the exact
  statement: a statement ordered by `created_at` (the shape #425 fixed in
  `fact_key_heads`) plans as `SEARCH m USING INDEX idx_memories_source_turn
  (namespace=?)` and fails it. Built for the working-set capsule in the MCP
  server, which renders current state from the heads under `work/`.

## 0.29.0 — 2026-12-14

### Upgrade notes

- **Upgrade from 0.28.0 promptly**: 0.28.0 can hang in `stats()` and
  `think()` (#416, under Fixed).
- Schema unchanged (v56). Rolling back to 0.28.0 opens the same store.
- Rust API: `YantrikDbError` gains `WriteExceedsDeltaCapacity`, so an
  exhaustive `match` on it needs a new arm; `recall_profiled`,
  `RecallTimings`, `RecallProfiledResult` and the `profiling` feature are
  removed (use the explain report's `stage_ms`).
- A batch with more new records than the delta holds (`YANTRIKDB_DELTA_MAX`,
  default 256) now fails at once with `WriteExceedsDeltaCapacity` instead of
  `Backpressure` forever. Split such batches.
- In the default `refuse` foreign-SQLite mode, an engine whose commit hook
  cannot be registered now fails to open instead of opening without it.

### Fixed

- **`stats()` and `think()` could hang forever (#416).** `stats()` read the graph
  index count and edge count with two `graph_index.read()` calls inside one
  struct literal, so the first read guard was still held when the second
  was requested. `parking_lot`'s `RwLock` is task-fair: once a writer is
  waiting, new readers block, even on a thread that already holds a read
  guard. A materializer thread linking entities (`graph_index.write()`)
  that queued between the two reads waited on the first guard, and the
  second read waited on the materializer. Both blocked for good, and every
  other materializer queued behind them. `think()` calls `stats()` twice
  per cycle (the consolidation trigger and phase 3), so the hang mostly
  showed up there. Native stacks of a stalled process show the main thread
  in `think` → `check_consolidation_triggers` → `stats` →
  `RawRwLock::lock_shared_slow`, and materializers in
  `apply_pending_ops_once` → `lock_exclusive_slow`/`wait_for_readers`.
  The same literal also held its `scoring_cache.read()` guard through the
  stuck read, so when `stats()` ran on another thread, the next write hung
  too: `record` holds the write connection and waits in `cache_insert` for
  `scoring_cache.write()`, and the materializers then wait for the
  connection. `stats()` now takes each in-memory lock in its own statement
  and holds no guard while acquiring another.
  - Stress, 24 processes running the LongMemEval `record_text` +
    `think()` loop for 40 minutes: 0.28.0 stalled 24 times in 230
    questions; the fix stalled 0 times in 349 questions.
  - `record_text` on one thread with `stats()` polled from another,
    6 processes for 5 minutes: 0.28.0 hung in all 6; the fix in none.
- **A write that can never fit is refused instead of retried forever
  (#415, #421).** A `record_batch` reserves one delta slot per new item, all at
  once, before it commits. Reserved entries cannot be compacted, so the most
  one write can ever get is an empty delta: `delta_max` slots
  (`YANTRIKDB_DELTA_MAX`, default 256). A batch of 257 or more new records
  got `Backpressure` ("ingest queue full ... retry after 50ms") on every
  attempt, and a caller that obeyed the hint looped forever. Such a write now
  fails at once, writing and reserving nothing, with the new non-retryable
  `WriteExceedsDeltaCapacity { op, needed, max }`; split the batch into
  writes of at most `max` items. Python raises
  `yantrikdb.WriteExceedsDeltaCapacity` (a `RuntimeError`, deliberately not a
  `Backpressure`).
  - Only fresh slots count: idempotent hits and in-batch aliases reserve
    nothing. Exactly `delta_max` new items still fits an empty delta.
  - A batch that fits an empty delta but not the current one is still
    `Backpressure`, and the retry succeeds once the compactor drains it.
  - The same check covers the other writes that reserve several slots at
    once: `record` and `correct` of a chunked text (one slot per window plus
    one), and a replicated correction. These can only exceed a delta set
    below 17 slots. A delta of 0 now refuses every vector write the same way
    instead of answering `Backpressure` forever.
  - The bench seeders (`bench_utils`, `engine_bench`) wrote 500- and
    1,000-record batches and hung; they now write in parts of `delta_max`.
- **Fail closed when the commit hook cannot be registered (#401).** The
  result of registering the foreign-write commit hook was dropped, so if
  registration failed the engine opened without the guarantee that a
  foreign SQLite write is refused. In the default `ForeignSqliteMode::Refuse`
  the error now fails `open()` (reusing `Error::Database`); `Warn` and `Off`
  log it at error level and continue.
- **The WAL file is bounded (#403, part of #299).** A passive checkpoint
  resets the WAL's write offset but never shrinks the file, so one growth
  episode (for example a long-held read snapshot) left the `-wal` file at
  its high-water mark for the life of the process: 76 MB beside a 12 MB
  database in one reproduction. The write connection now sets
  `PRAGMA journal_size_limit=4194304`, one autocheckpoint band. The file
  can still grow while a reader pins a snapshot, and returns to 4 MB once a
  checkpoint completes and writes resume.
- **The adaptive score reads the runtime tuning (#409).** `YANTRIKDB_PW_*`
  and `YANTRIKDB_POLICY_BUDGET` changed the late multipliers but not the base
  score, which read compile-time constants, so an operator tuned half the
  formula. `adaptive_composite_score_with` and `adaptive_contributions_with`
  take a `&Tuning`; the existing functions delegate with the process tuning.
  At the defaults the score is bit-identical to before (a test pins it), and
  `explain` contributions come from the same source as the score.

### Changed

- **The importance fallback lane is bounded (#420; route A of the 2026-12
  perf plan).** Above 5,000 records the lane admitted `importance >= 0.5`, the
  default importance, so every record qualified and recall read the
  embedding of every record the vector search had not returned, from
  SQLite, on every call: 54 to 71% of recall time in the profile, and the
  HNSW decided nothing. Now:
  - above 5,000 records only importance strictly above 0.5 qualifies
    (`YANTRIKDB_FALLBACK_STRICT`, default on; off restores `>= 0.5`);
  - at most `YANTRIKDB_FALLBACK_CAP` records (default 256), highest
    importance first, rid breaking ties (0 turns the lane off);
  - the lane and the valid-time universe lane read vectors from the live
    index in RAM, with the same cosine as before. SQLite is read only for
    a rid the index does not hold (a follower before vector sync).
  - Guarded by a new test: a store above 5,000 records, 300 near
    distractors (more than the 200-row vector pool), one important anchor
    with moderate similarity and no keyword route. The anchor must reach
    the top 10 through the lane. It does with the old lane and with this
    one, and does not with the lane off.
- **Namespace-aware candidate generation (#414, #420).** A scoped recall drew its
  vector candidates from the whole store's index and filtered by namespace
  afterwards, so a small namespace beside a large one could get none.
  Above 5,000 records the unbounded fallback lane hid this; below, nothing
  did. When the vector pool yields fewer than half of `fetch_k` eligible
  rows, the new namespace lane scores every eligible row of the namespace
  exactly from RAM vectors and admits the most similar `fetch_k` as vector
  candidates, with the vector lane's similarity formula
  (`YANTRIKDB_NAMESPACE_LANE_MAX`, default 100,000 rows; 0 turns it off).
  A namespace that fills the vector pool by itself skips the scan.
  - Explain reports it as lane `namespace` (scoped recalls only) and the
    stage timers as `namespace_lane`.
  - Test: a 40-record namespace beside a 600-record one returned 0 results
    before; it now returns 10, ranked exactly as the same records rank
    alone in a store (#414's own measure).
  - Not addressed here: keyword (BM25) statistics are still store-wide.
- Measured on public LongMemEval-S stores against main, same machine and
  session (Windows, heavily loaded; main ran 2 times slower than in the
  plan's profile), p50 / p95 ms:

  | Store | Call | main | this branch |
  |---|---|---|---|
  | 5,500 | vector-only | 154 / 320 | 7 / 23 |
  | 5,500 | full | 280 / 659 | 43 / 140 |
  | 5,500 | one namespace | 89 / 293 | 43 / 155 |
  | 20,000 | vector-only | 685 / 1,416 | 10 / 27 |
  | 20,000 | full | 984 / 2,126 | 127 / 322 |
  | 20,000 | one namespace | 324 / 989 | 110 / 224 |

  This branch includes the SQLite cache. Top-10 sets were identical to
  main's on every question unscoped (36 of 36 at 20,000 records, 10 of 10
  at 5,500, and 22 of 22 on a 12,000-record store with importance spread
  over 0.2 to 0.9). Scoped to the gold session's namespace, hit@1/5/10
  were unchanged and top-10 sets matched on 31 of 36 and 8 of 10; main
  returned a short list once, this branch never.
- **Entity names are indexed, so ingest no longer slows as the store
  grows (#419).** Every write matched the new record against every known entity
  name, re-tokenizing each name each time (`record.rs`, and the
  materializer in `stats.rs` for single writes). Entities grow about 2.4
  per record, so batch ingest fell from 264 to 9.5 records/s between 500
  and 30,000 records on public LongMemEval-S data. `GraphIndex` now
  tokenizes each name once, when it is minted, and indexes it by its
  first token; a text is matched with one probe per token.
  - Write paths use `GraphIndex::known_entities_in(tokens)`. Recall's
    `entity_matches_query` (up to three calls per query, plus the claims
    lane) uses the same index.
  - Same predicate as `graph::entity_matches_text`, same results, same
    order (entity id order). Checked against the full scan on adversarial
    names and 2,000 random texts in the unit tests, and end to end:
    1,000 LongMemEval-S turns batch-written into copies of a 5,500-record
    store got identical entity links on 1,000 of 1,000 records (38,653
    links each).
  - The same 1,000 records ingested at 33.4 records/s against 12.4 before
    (batches of 200, Windows, loaded machine). Building a store from empty
    in batches of 200, records/s per 5,000-record segment: 158, 99, 78, 66,
    60, 60, 55, 55, 43 and 31 up to 50,000 (the shipped engine: 67, 41, 23,
    26, 17, 9.5 and 9.9 up to 35,000, in the plan's profile). Not flat yet:
    what remains is file I/O.
  - Recall at 20,000 records, on top of the bounded fallback lane and the
    SQLite cache, full recall p50 81 -> 48 ms (one run each).
  - `record_batch` still matches a batch against one snapshot of the
    known entities: the heuristic pass runs first, then the index is read
    under a single read guard (no connection lock is taken while it is
    held).
- **Text substitution conflicts need a relation (#417).** The eight seeded
  substitution categories (roles, cloud providers, languages and the rest)
  are now `relational`: a token swap is a conflict only when it is the
  object of the same single-valued relation cue. "We use Python" beside "we
  also use Rust" no longer conflicts. Learned and unknown categories keep
  their stored mode. On LongMemEval-S stores ingested the way the Hermes
  plugin does (500 stores, no LLM), false conflict flags fell from 3.35 to
  0.02 per store; in a hand-labelled sample of 30 old flags, none was true.
  True changed-fact detection is unchanged (0 of 70), which is the job of
  named facts written by the caller.
- **pyo3 0.29.3 (#400).** Clears RUSTSEC-2026-0176 and RUSTSEC-2026-0177 in
  0.28.3. No change to the Python API.

### Added

- **Per-stage timers in the one recall pipeline (#418).** `recall_inner` marks
  each stage boundary (vector search, cache scoring, importance fallback,
  valid-time universe, FTS, claims, valence, lexical rescue, graph, packs,
  superseded check, ranking, explain, selection, hydration, snippets, side
  effects, stamps). The stages tile the call, so their sum is the call's
  wall time. One `Instant::now()` per boundary; no allocation unless an
  explain report is requested.
  - The explain report (`recall_explained`, `recall_text_explained`,
    Python `recall_text(..., explain=True)`) carries `stage_ms`: this
    call's milliseconds per stage, plus `total`.
  - `stats()` carries `recall_stage_ms_since_boot` (cumulative ms per
    stage) and `recall_stage_calls_since_boot` (successful recalls; a
    discarded seqlock attempt is not counted).
- **SQLite page cache and memory-mapped I/O are sized (#418)** on the write
  connection and on every read-pool connection. The engine set neither, so
  SQLite's 2 MB default cache served stores of 75 MB to 1 GB.
  - `YANTRIKDB_SQLITE_CACHE_MB`: page cache per connection, default 64
    (five connections with the default pool, so 320 MB at most). 0 keeps
    SQLite's default.
  - `YANTRIKDB_SQLITE_MMAP_MB`: memory-mapped window per connection,
    default 256, **0 on Windows**. On Windows a mapped file cannot be
    truncated while another connection maps it, so the VACUUM that erases
    freed pages after the oplog-seal migration left the plaintext in the
    file's tail: `encryption_canary::migration_erases_freed_pages_not_merely_live_rows`
    fails there with mapping on. It passes on Linux (checked under WSL2).
  - In-memory databases are left alone. A pragma that fails is logged and
    never fails the open. Neither setting changes a result.
  - Measured on public LongMemEval-S stores (Windows, heavily loaded
    machine, same binary, full recall p50): 20,000 records 1,799 ms with
    neither, 644 ms with the 64 MB cache, 559 ms with a 256 MB map, 528 ms
    with both; 5,500 records 257, 119, 163 and 175 ms. The cache alone
    takes most of the gain, which is why mapping can stay off on Windows.
- **A pluggable relation registry (#417).** `knowledge/relation_registry.rs`
  with a built-in default (`relations.default.json`) that is exactly the old
  functional-relation list, so the claims layer behaves as before; a test
  pins it. Domain registries load from JSON: `load_relation_registry(path)`,
  `load_relation_registry_json(json)`, `reset_relation_registry()` and the
  `functional_relations()` probe, in Rust and Python. A definition carries
  `name` and `cardinality` (`single`/`multi`), which take effect, and
  aliases, text cues, `change_cues`, `inverse`, `transitive` and `maps_to`
  (schema.org, FOAF or PROV-O ids), which are parsed and stored for later
  use. Unknown relations behave as before.
- **Relation-change conflicts (#417).** Two texts giving different values for
  the same single-valued relation ("live in Denver" then "moved to Austin")
  are flagged, older record as A and newer as B, with the newer value and
  whether a change cue was used in the reason. It needs an "I"/"we" or a
  repeated proper-name subject and a capitalised or numeric object, and
  stays out of the way when both records already carry claims.
- **`WriteExceedsDeltaCapacity` (#421)**, a new `YantrikDbError` variant and
  Python exception; see Fixed.

### Removed

- **`recall_profiled`, `RecallTimings`, `RecallProfiledResult` and the
  `profiling` cargo feature (#418).** The profiled recall was a second copy of
  the pipeline. It received fixes only when someone remembered, shipped
  uncompilable once, and reported the importance fallback and the FTS
  lanes as one number. The stage timers above replace it; the
  `profile_recall` example now reads them from the explain report and
  builds without a feature flag.

## 0.28.0 — 2026-12-10

### Added

- **Named facts (schema v56).** A writer can name the fact a record is a
  version of, in metadata: `{"fact_key": "ct128/engine-version"}`. Names
  are lowercase letters, digits and `. _ / -`, 3 to 128 characters,
  starting with a letter or digit; input is lowercased, and an invalid
  name is refused before anything is written. Every write path (single,
  batch, `record_with_rid`, the queued-during-reembed drain, both
  `correct()` paths and replication) mirrors the name into the new
  `memories.fact_key` column. `fact_key_heads(key, namespace="default")`
  returns the active versions nothing supersedes, newest first, through a
  partial index. Versions are still joined by ordinary `supersedes`
  links, so recall, history and as-of queries are unchanged. The name is
  plaintext on encrypted stores, like `namespace` and `domain`.
  - **Upgrade:** opening a store adds the column and index. Existing
    records have no name. Upgrade followers before a leader writes names,
    or their lookups miss records whose op they applied before the
    upgrade (a re-delivered op fills the column).

- **Namespace-scoped pending triggers (#389).**
  - Rust: `YantrikDB::get_pending_triggers_in(namespace, limit)` and
    `triggers::get_pending_triggers_in`.
  - Python: `get_pending_triggers(limit=10, namespace=None)`.
  - With a namespace, only triggers built from that namespace's records are
    listed. Source-less, store-wide triggers (`conflict_escalation` and the
    like) are left out. This is the scope the namespaced session digest
    already used, and both now share one predicate.
  - `namespace=None`, the default, is the existing unscoped list, so current
    callers see no change.

- **A long `record()` through a Python embedder is chunked when it is
  written (#276, #278, by @Huy3ko).** With an embedder attached through
  `set_embedder(obj)`, `record()` stored only the head vector, so the tail
  of a record longer than the probed window was in no vector until
  `rechunk_long_records()` ran. The wrapper now embeds the text's windows
  next to the record's own vector, under the engine's geometry, so a write
  and a later backfill mint the same windows.
  - New Rust API for a caller that embeds outside the engine:
    `YantrikDB::chunk_window()`, `YantrikDB::chunk_ranges_for_window()` and
    `record_with_idempotency_and_chunks(..., chunks, chunk_window)`.
    Malformed window vectors are refused. A window set laid out for other
    geometry (a re-probed window, a different window count, or text the
    ingest sanitizer changed) is dropped and the record is written
    head-only, so the backfill mints its windows.
  - During a reembed cutover the record is queued and the windows are
    dropped, as the cutover drops every chunk row; this is now stated in
    the code and logged at debug level.
  - An explicit `embedding=` is still written without windows.

- **`maintain_confidence_basis_backfill(batch=10000)` (Rust and Python,
  #319).** Stamps `confidence_basis` on rows written before the fix below,
  from the basis each row's own metadata declares, decrypting it on an
  encrypted store. A row that declares no valid basis keeps NULL: the
  backfill never invents one. It does not run on open. Call it until the
  result's `complete` is true; an interrupted run resumes where it stopped,
  and a re-run changes nothing.

### Fixed

- **Encrypted stores: records written by three apply paths were stored in
  plaintext and could not be read back (#398).** The queued-during-reembed
  drain, the replicated record apply and the replicated consolidation
  apply stored the payload's text and metadata as received. Payloads are
  plaintext, so on an encrypted store those rows sat on disk unencrypted,
  and `get` failed on them with `Encryption("base64 decode: ...")`. All
  three now seal text and metadata with the store's key, as every other
  write path does.
  - **Upgrade:** the first open of an encrypted store scans `memories`
    once for fields holding a character no ciphertext can contain. It
    seals each one in place, then runs `VACUUM` and a WAL truncate so no
    copy of the plaintext stays in the file. A `meta` marker
    (`memory_seal_repair_398`) records that the scan ran.
    `memory_plaintext_rows()` (Rust and Python) reports any plaintext
    field at any time.
    Damaged ciphertext (base64 that fails to decrypt) is left alone.

- **A record too long for 16 windows is findable by its tail (#277, by
  @Huy3ko).** When a text needed more than `MAX_CHUNKS` (16) windows, the
  engine embedded the first 16 consecutive ones, so everything past them
  was in no vector: a 272,000-char record under a 7,473-char window had
  36% of its text embedded. The 16 windows are now spread over the whole
  text, the last one ending at its end. Records that fit in 16 windows
  are unchanged.
  - **Upgrade:** chunk rows store no offsets, and snippets index the
    stored window number into ranges recomputed from the text, so rows
    minted under the old layout would point snippets at the wrong text.
    On the first open, the engine drops the window vectors of every
    record with 16 windows, in one transaction, and records the new
    layout in `meta` (`chunk_geometry_version` = 2; no schema change).
    Those records are head-only, with correct snippets from the text
    scan, until `rechunk_long_records()` rebuilds them. Each node does
    this for its own rows (window vectors are not replicated). Mounted
    packs are read-only and keep old windows; pack search never uses a
    window's number, so their snippets are unaffected.
  - The window spacing no longer overflows on 32-bit targets (wasm) for
    texts over about 286 MB.

- **Standing-instruction facets work on an encrypted store (#387).**
  `extract_standing_instructions` judged `memories.text` as stored, which on
  an encrypted store is ciphertext, so every directive was counted as
  `rejected_non_directive` and no facet was ever written. The scan now
  decrypts each candidate first. `recall_facets` decrypts the facet text
  before it merges repeated directives and returns them; it used to return
  ciphertext. The facet itself is still written through the sealed path.

- **A consolidation summary no longer becomes a standing instruction
  (#388).** A plain consolidation summary is stored with `source = 'user'`,
  although its text is written by the consolidating caller, often an LLM. A
  summary that started with "Always ..." was therefore extracted as the
  user's own standing instruction, even when every record it summarised was
  `inference`. The facet scan now skips every row a consolidation wrote
  (replacing or additive), and `recall_facets` no longer serves a facet
  whose evidence is a summary, which covers facets already built this way.
  New summaries are also stamped `inference` now; see Changed.

- **`confidence_basis` is stamped on every write (#319, #352, by
  @jgray-gcs3).** The v37 `memories.confidence_basis` column was never
  written, so it was NULL on every row, even when the metadata declared a
  basis. Every insert path (single, batch, `record_with_rid`, the
  queued-during-reembed drain), both `correct()` paths and replication now
  store the canonical basis the write gate validated, or NULL when the
  record declares none. A `correct()` whose metadata merge changes the
  declared basis updates the column.
  - Rows written before this keep NULL until
    `maintain_confidence_basis_backfill` runs; see Added.

### Changed

- **Consolidation summaries are stamped `source = 'inference'` (#388).** A
  summary's text comes from whoever consolidated, often an LLM, not from the
  user, but plain summaries were stored as `user`. Typed syntheses were
  already `inference`. Every consolidation path now writes `inference`:
  replacing (`consolidate_cluster`, `think()`'s consolidation), additive
  (`summarize_cluster`), and keyed (`summarize_cluster_with_key`). A replica
  stores the same value, both from the record op and from the consolidate
  op's own insert. A replica's scoring cache now takes the stored row's source
  instead of a hard-coded `user`.
  - **Existing summaries are not migrated.** Rows already stored keep
    `user`, so a store can hold both. The facet filters from the entry above
    cover the old rows.
  - `recall(source="user")` no longer returns new summaries, and
    `recall(source="inference")` now does. Unfiltered recall is unchanged.
  - `stats()` counts new summaries under `inference`, and they no longer
    count toward `unverified_user_source_records`.
  - A retry of a keyed summary that was written before this change still
    replays to the same rid. The source is part of the idempotency digest,
    so the retry reuses the source of the row already stored rather than
    raising `IdempotencyConflict`.

- **Forgetting a record expires the pending triggers built from it (#389).**
  `forget` did not touch `trigger_log`, so a pending trigger whose sources
  included a forgotten record stayed pending. `get_pending_triggers` kept
  returning it, and with it the forgotten text in `context` (`text_a`,
  `text_b`, `snippet_a`, `snippet_b`). Only the TTL retired it. Now every
  pending trigger that names the forgotten record among its sources is set
  to `expired` in the same transaction as the tombstone. Any one source is
  enough, since a pairing trigger carries both records' text. This happens
  on the local forget path and when a replica applies a replicated forget.
  The row is kept, like a trigger `prune_triggers` expires: it stays in
  `get_trigger_history` with its context unchanged.

The store schema moves to v56 (named facts). There are no breaking
changes to the Rust API.

## 0.27.0 — 2026-12-08

### Security

- **Bundled SQLite 3.54 (RUSTSEC-2026-0459, CVE-2026-119375).** `rusqlite`
  0.37 → 0.43, which bundles `libsqlite3-sys` 0.40. SQLite before 3.54.0 can
  return uninitialised page-cache memory when it opens a database together
  with a crafted `-wal` file of a different page size.
  - **Breaking for Rust dependents:** the engine's public API takes and returns
    `rusqlite` types (`YantrikDB::conn()`, the `vault` functions), and a
    process can link only one `libsqlite3-sys`. A crate that depends on the
    engine and on `rusqlite` directly must move to `rusqlite` 0.43 in the
    same change. Python users are not affected.
  - The engine enables `rusqlite`'s `fallible_uint` feature, which keeps
    `usize`/`u64` parameters working as before: a value above `i64::MAX` is an
    error, not a silent cast.
  - The engine turns off `rusqlite`'s default features and re-enables `cache`.
    The other default, `ffi-sqlite-wasm-rs`, would move the
    `wasm32-unknown-unknown` build from `libsqlite3-sys` to `sqlite-wasm-rs`;
    the browser build keeps the SQLite it was made for.
- **`ed25519-dalek` 2 → 3 (RUSTSEC-2026-0620).** This resolves
  `curve25519-dalek` 5.1. The advisory concerns its AVX-512 backend, which
  version 4.1.3 selects only on nightly builds. Signatures are unchanged: a
  new test pins signing and verification to the RFC 8032 test vectors.
  `generate_pack_keypair()` now draws the 32 secret-key bytes from the OS RNG
  directly instead of through `ed25519-dalek`'s `rand_core` integration.

### Fixed

- **A forgotten record no longer breaks standing-instruction extraction
  (#385).** `extract_standing_instructions` filtered candidates on a status
  the engine never writes (`forgotten`; `forget` sets `tombstoned`), so a
  forgotten "Always ..." record was still a candidate: the dry-run audit
  counted it in `would_write`, and the live run failed for the whole
  namespace when the write path refused it. A `consolidated` record failed
  the same way. Candidates are now active records only; a skipped record
  is not counted anywhere in the audit.
- **Generic tokens no longer become bridge or hub patterns (#324).** Pattern
  mining no longer builds an `entity_bridge` or `entity_hub` pattern on a
  record id, on a name that entity admission refuses (`PROCEDURE`, `2026`), or
  on a generic token from a short built-in list (`json`, `api`, `url`, language
  literals such as `true` and `null`, and stream and argument names). Matching
  is whole-name and case-insensitive. The entity itself, its links, claims and
  recall behaviour are unchanged; only the pattern is refused.
  - Each mining run retires active bridge and hub patterns on a refused name:
    status `stale`, with `context.retired_reason` (`stopword`, `inadmissible`
    or `record_id`). Nothing is deleted. If the name is allowed again, the same
    row comes back with its history, and without the retirement note.
  - Refused names no longer use up the ten hub slots or the bridge slots, so a
    store with junk on top now reports its full quota of real patterns.
- **A stale pattern found again is revived, not duplicated (#324, #382).**
- **A re-persisted cognitive node keeps its `created_at` and its tombstone
  (#359, #371, @nsknojj).** Persisting a cognitive node rewrote `created_at`
  to the current time and reset `tombstoned` to 0, so writing back a stale
  in-memory copy revived a tombstoned node. The three `INSERT OR REPLACE`
  sites in `engine/graph_state.rs` now share one upsert that leaves both
  columns alone on an existing row; attributes, `hlc` and `origin_actor` are
  still updated.
- **The ranking learner counts only evidence it can train on (#363, #375).**
  - The rid-diversity gate counted every label in the store; it now counts
    the rids in training pairs, after the train/validation split.
  - A record could be paired against itself (two labels on one rid), which
    has zero gradient and counted as "no worse" in validation. Two labels of
    the same record are never paired, and an episode left without a pair is
    dropped before any gate counts it.
  - New `LearningReport.conflicting_labels`: `(episode_id, rid)` pairs
    labelled with both polarities. Both labels stay in storage.
- **A redundancy-scan error names the namespace (#377).** `check_redundancy`
  keeps its fail-fast contract, but its error is now
  `YantrikDbError::NamespaceScanFailed { namespace, source }`, with the
  original error as `source`.

### Added

- **Per-store pattern stopwords.** `set_pattern_entity_stopwords(add, keep)`
  and `pattern_entity_stopwords()` (Rust and Python). `add` extends the
  built-in list for this store; `keep` exempts entries from it, for a store
  where, say, `json` is a real subject. Stored in `meta`, so every caller of
  `think()` sees the same list. The getter reports `builtin`, `add`, `keep`
  and `effective`.
- **Namespaced observer intake and a reader for autonomous beliefs (#376,
  belief chain slice 1).**
  - Python: `observe_batch(events, namespace="default")`,
    `observer_start_session(namespace)`, `observer_summary(namespace)` and
    `autonomous_beliefs(namespace)`, and the exception
    `ObserverNamespaceLimit` (a `RuntimeError`).
  - Rust: `*_for(namespace)`, `observe_in` and `observe_batch_in` variants of
    the observer methods; the existing unscoped methods use `default`.
  - Buffers, state and counters are kept per namespace. A write that would
    create a namespace beyond `ObserverConfig::max_namespaces` (read from the
    store-wide config only) is refused and writes nothing; `default` is
    always admitted and its slot is part of the count.
- **Redundancy scans that report their coverage (#377).** `scan_redundancy`
  (strict: the first unreadable namespace fails the call) and
  `scan_redundancy_lenient` return `RedundancyScan { triggers, skipped,
  namespaces_scanned }`. Both structs are `#[non_exhaustive]`.

### Performance

- `recall` with a large `top_k` is much faster. The MMR diversity step
  recomputed every candidate's similarity to every pick on every step, which
  is cubic in `top_k` (its pool is `10 * top_k`). It now keeps each
  candidate's running maximum. On a 9.5k-record store a plain `top_k=100`
  recall went from 3.9 s to 0.4 s, and a reranked recall at pool 100 from
  5.0 s to 1.7 s. Results are unchanged.

### Breaking (Rust API)

Besides the `rusqlite` 0.43 requirement above:

- `YantrikDbError` gains `ObserverNamespaceLimit` and `NamespaceScanFailed`.
  The enum is not `#[non_exhaustive]`, so an exhaustive `match` needs an arm.
- `ObserverConfig` gains `max_namespaces` and `engine::learning::LearningReport`
  gains `conflicting_labels`. A struct literal needs the new field or
  `..Default::default()`; both types implement `Default`.
- `check_redundancy` errors arrive wrapped in `NamespaceScanFailed`.

The store schema is unchanged (v55).

## 0.26.0 — 2026-12-02

### Added

- **Opt-in rerank stage for recall.** Attach a reranker (a cross-encoder, or
  anything that scores `(query, document)` pairs) and recall lets it reorder
  the engine's own candidate pool.
  - Rust: the `Reranker` trait, `set_reranker`, `has_reranker`,
    `recall_reranked` and `recall_with_response_reranked`.
  - Python: `db.set_reranker(obj)`, where `obj` has `score(query, docs) ->
    list[float]`, then `recall(..., rerank=True)` or
    `recall_with_response(..., rerank=True)`.
  - Every filter and status rule still decides what is eligible, so the
    reranker can only reorder records plain recall would admit.
  - Reinforcement and impressions land only on the records returned.
  - If the reranker fails, the result is exactly what plain recall returns,
    and the fallback is reported.
  - Results carry `rerank_score` and `pre_rerank_rank`; the response carries
    a `rerank` report.
  - Tuning: `YANTRIKDB_RERANK_POOL` (default 50) and
    `YANTRIKDB_RERANK_DOC_CHARS` (default 2000). At most `RERANK_MAX_SCORED`
    (200) records are scored per recall.
  - Measured on a 10.7k-record production store with ms-marco-MiniLM-L6-v2
    at pool 50, against plain recall:
    - 100 hand-labeled questions: 9 wins and 1 loss, then 11 wins and 1 loss
      on an independent holdout set.
    - Exact-wording self-retrieval: MRR@10 0.958 → 0.998.
    - Cost: about 1.7 s per recall on a desktop CPU.
- **Timeline rule in the rerank stage.** When a reranked query asks for the
  current state, the first five results are put newest first.
  - The trigger is one of a fixed list of English words and phrases, matched
    as whole words: "current", "currently", "latest", "newest", "now", "right
    now", "these days", "at the moment", "today", "still", "anymore", "this
    week", "presently".
  - It only reorders the returned results: the same records come back, with
    the same side effects.
  - Pack rows keep their positions, so a pack row never passes one of your
    own rows.
  - It runs only when the reranker decided the order and `order` is
    relevance, so plain recall and fallbacks are unchanged.
  - The rerank report has a `timeline` field (`{trigger, window, moved}`, or
    `None` when the rule did not fire), and each moved result says why in
    `why_retrieved`.
  - On by default with rerank. Turn it off with `YANTRIKDB_RERANK_TIMELINE=off`.
  - Measured on a blind 160-question holdout over a 10.7k-record production
    store. The trigger fired on 17 questions. Against the same reranker
    without the rule:
    - ms-marco-MiniLM-L6 (int8, pool 100): 4 wins, 0 losses.
    - The same model at 512 tokens: 3 wins, 0 losses.
    - ColBERT GTE: 3 wins, 0 losses.
  - Applied to every question instead of only triggered ones, it lost 13.
    On plain recall it changed nothing.

### Changed

- The demand ledger records the best engine score among a recall's results,
  not the first row's. With `order="recency"` (or `certainty`,
  `first_mention`) the first row is not the best match, so those recalls
  under-reported how well the query was answered.
- `yantrikdb.recall_reranked` (the Python helper) is deprecated in favour of
  `set_reranker` plus `recall(..., rerank=True)`. The helper reinforces its
  whole candidate pool; the engine stage reinforces only what it returns.

### Breaking (Rust API)

- `RecallResponse` gains a `rerank: Option<RerankReport>` field. Code that
  builds `RecallResponse` with a struct literal must add `rerank: None`.

## 0.25.0 — 2026-11-29

### Breaking (Rust API)

- `Evidence`, `BeliefPayload` and `EvidenceEntry` are `#[non_exhaustive]`. Build
  them with `Evidence::new(..)` (plus `.with_observation_id(..)` and
  `.with_propagation()`), `BeliefPayload::new(..)` and `EvidenceEntry::new(..)`
  instead of struct literals (#313).
- `recall_with_response` and `recall_with_seq` take a new trailing
  `include_superseded: bool`; pass `false` for the previous behaviour. The Python
  `recall_with_response` keeps it as an optional keyword (default `False`), so
  Python callers are unaffected (#354).
- `PatternConfig` is `#[non_exhaustive]`; it gains fields as miners are
  added, and each addition used to break struct-literal callers (#343).

### Fixed

- A short-lived foreign SQLite connection in the same process could unlink the
  store's `-shm` between guard scans; the next `record()` returned a rid and
  wrote nothing. The guard now records the shm identity at open and refuses the
  write (#340, fixes #339).
- `think()` could run for minutes or never return on namespaces with many entity
  mentions per record (three quadratic loops in the redundancy scan). It now
  completes in under a second on the reporter's 24k-record store (#342).
- `recall(top_k=1)` could return a keyword-matched record instead of the best
  match: the keyword reserve evicted the only slot (#351, fixes #126).
- `reinforce_procedural` moved `certainty` from `importance`; it now moves each
  from itself (#346, fixes #89).
- `what_changed_since()` reported a record created and superseded in the same
  window as `active` in `new_records`; it now reports its chain status (#310).
- Claims: modality and span are carried through the cooperative path, and
  qualifier collisions are refused (#318).
- Belief evidence: stable evidence identity, one vote per observation, and
  time-based decay (#313).
- Temporal pattern labels were three weekdays off (the Unix epoch is a
  Thursday); they now name the real UTC weekday (#326).
- An honest retry of `record_synthesis` / keyed `summarize_cluster` after a
  recall, an importance recalibration or a `correct()` is accepted as the same
  payload instead of being rejected (#332, fixes #330).
- `resolve_conflict(strategy="merge")` could create the merged record twice
  (after a crash, or with two concurrent callers); it now writes it once (#335).
- A record id is never admitted as a graph entity; `reextract_entities()`
  drops existing phantom entity rows while keeping their claims (#331, refs
  #322 and #56).

### Added

- `resolve_conflict` leaves a trace: `keep_a`/`keep_b` write
  `supersedes(winner → loser)`, `merge` writes `derived_from(merged → source)`
  (#336).
- `broken_links(rid, direction)` reads edges whose target was forgotten, without
  changing the active view (#337).
- `get_patterns` reports evidence support counts, including how much of it is
  still live (#327).
- `contradicts` links now appear in recall's `disputed_with`, capped at three per
  hit together with the conflict ledger, and only within the hit's namespace
  (#347, fixes #110).
- Triggers declare their scope: aggregate triggers carry
  `context.scope = "store_wide"`, namespace-scoped ones carry
  `context.scope = "namespace"` and `context.namespace` (#350, refs #262).
- `recall_with_response` / `recall_with_seq` accept `include_superseded`, like
  `recall` (#354, fixes #109).

### Changed — pattern mining (`run_pattern_mining`, #343)

Pattern mining is off by default; the entries below only affect hosts that opt
in.

- **Evidence decides confirmation.** `occurrence_count` and `last_confirmed` no
  longer count a run. A pattern is confirmed only when new evidence appears
  (a mention not seen before), decays when evidence is lost, and is *touched*
  when the same evidence is seen again. Every miner records the true
  observation count as `context.mentions`; the capped `evidence_rids` list is
  what is shown, not what is counted.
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

### Changed

- Pattern rendering: `co_occurrence` labels name entities instead of record
  ids, record ids are skipped as hub/bridge subjects, and a re-mined pattern
  refreshes its description in place (#328).

### Known issues

- After a foreign SQLite connection has unlinked the `-shm`, the tainted engine
  can still crash with `SIGBUS` when it next touches the mapping (seen on
  aarch64). The guard refuses the write, so this is a crash, not a silent loss;
  reopen the engine after a `ForeignSqliteInstance` error (#345).

### Internal

- `keyword_lane_boost` is split into a pure formula and the weight resolution,
  so the lexical tests no longer depend on `YANTRIKDB_KEYWORD_BOOST` in the
  environment (#349, fixes #348).
- The foreign-SQLite scenario tests record the stage a child process reached; a
  #345 `SIGBUS` between the foreign close and an accepted write is an `xfail`
  (#353).
