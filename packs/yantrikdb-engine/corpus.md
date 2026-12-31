# yantrikdb-engine corpus

Every fact below is checked against the source tree at schema v38
(v0.10.1). Each `## ` block becomes one record. Blocks are written to
stand alone, because retrieval serves one record at a time.

## YantrikDB deletion erases the content and keeps an empty tombstone row

`forget(rid)` in YantrikDB does not remove the row. Since 0.31 it erases
the content for good (text, metadata, vectors, revisions, and names and
claims only that memory had) and there is no undo;
`forget(rid, erase=False)` keeps the text, as every version before 0.31
did. Either way it sets
`consolidation_status = 'tombstoned'`, removes the rid from the vector
index, unlinks it from the graph index, drops it from the scoring cache,
and marks any record_links as `broken_source_forgotten` or
`broken_target_forgotten`. There is no hard `DELETE` of a memory row
anywhere in the engine: the empty row stays as the record that the memory
was forgotten, so that syncing cannot bring it back.

_cite: crates/yantrikdb-core/src/engine/lifecycle.rs:555-645_

## YantrikDB has no bulk delete and no delete-by-namespace

Deletion is per-rid only: `forget(rid)` and the cluster-deterministic
`tombstone_with_rid`. There is no `forget_by_namespace`, no
`forget_by_origin`, and no way to purge a whole namespace in one call.

## A YantrikDB database is a single SQLite file

The whole store — memories, embeddings, FTS index, graph claims, oplog,
sessions, meta — lives in one SQLite file opened in WAL mode. The `-wal`
and `-shm` sidecars are checkpoint-transient and vanish on clean close.
There is no separate vector-index file.

## The YantrikDB vector index is in RAM and rebuilt on every open

The HNSW index is never persisted. It is rebuilt from
`SELECT rid, embedding FROM memories` at every `open()`, ordered by rid
so the graph is deterministic across reopens. Opening a large database
therefore costs an O(rows) index build.

_cite: crates/yantrikdb-core/src/engine/indices.rs:10-53_

## YantrikDB namespaces are a plain column, not a registry

`namespace` is a `TEXT NOT NULL DEFAULT 'default'` column on `memories`
and about fifteen other tables. There is no namespaces table, no
`create_namespace`, no `drop_namespace`, and no `list_namespaces`. A
namespace exists exactly when some row carries the string. Blank or
whitespace namespaces are coerced to `'default'`.

## YantrikDB recall filters one namespace or all namespaces, never a set

Every recall entry point takes `namespace: Option<&str>`. `Some(ns)` is
exact string equality; `None` means all namespaces. There is no list, no
`IN (...)`, and no prefix or glob matching. Querying several namespaces
means several calls plus a caller-side merge.

## The YantrikDB vector index is global, so namespace filtering happens after search

There is one HNSW index per database covering every namespace. Namespace
filtering is applied to the approximate-nearest-neighbour results after
the search, not as an index restriction. A namespace holding one percent
of the rows still competes for the same candidate slots as everything
else.

## YantrikDB recall fetches twenty times top_k as candidates, capped at 500

The candidate pool is `fetch_k = (top_k * 20).min(500)`. That wide pool
exists so diverse, high-quality candidates survive the later MMR
diversity stage.

_cite: crates/yantrikdb-core/src/engine/recall.rs:298_

## The YantrikDB relevance score is 0.50 similarity, 0.20 decay, 0.30 recency

The base relevance is `W_SIM * similarity + W_DECAY * decay +
W_RECENCY * recency` with `W_SIM = 0.50`, `W_DECAY = 0.20`, and
`W_RECENCY = 0.30`. These are defaults; each database can learn its own
weights.

_cite: crates/yantrikdb-core/src/base/scoring.rs:208_

## YantrikDB gates the importance boost behind a similarity sigmoid

The final score is `base_rel * (1 + gate * ALPHA_IMP * importance) *
valence_boost`, where `gate = sigmoid(GATE_K * (similarity - GATE_TAU))`
with `GATE_K = 12.0` and `GATE_TAU = 0.25`. The gate stops a very
important but irrelevant memory from outranking a relevant one.

## YantrikDB decay is exponential in half-life, recency in a seven-day constant

`decay = importance * 2^(-elapsed / half_life)` and
`recency = exp(-age / 7 days)`. Decay uses the record's own half_life;
recency uses a fixed one-week constant.

## YantrikDB uses MMR with lambda 0.7 for result diversity

Maximal Marginal Relevance runs with `LAMBDA = 0.7`, skipping
near-duplicates above cosine 0.98. It only engages when the candidate
pool is at least `max(top_k * 3, 20)` — below that there is nothing to
diversify.

_cite: crates/yantrikdb-core/src/engine/recall.rs:1943_

## YantrikDB reserves three recall slots for keyword matches

Up to `KEYWORD_RESERVE_SLOTS = 3` result slots are reserved for FTS
keyword matches with similarity at least 0.25 that would otherwise rank
below the cutoff. They are boosted just past the cutoff and are exempt
from the MMR diversity penalty, so topic-relevant but low-importance
matches survive.

## YantrikDB write-time importance calibration deflates saturated namespaces

Per-namespace calibration tracks an EWMA of importance. Once a namespace
passes `MIN_COUNT = 8` writes with a mean above
`SATURATION_THRESHOLD = 0.80`, further high marks are compressed into
`[HIGH_FLOOR = 0.70, ceiling]` where the ceiling falls toward
`MIN_CEILING = 0.75`. Writing everything at importance 1.0 therefore
ranks your ninth critical fact *below* your first eight.

_cite: crates/yantrikdb-core/src/engine/importance.rs:47-56_

## YantrikDB namespace write counters never decrement on forget

`namespace_importance_stats.count` is a cumulative write counter used for
importance calibration. It never decreases when a memory is forgotten, so
bulk-loading and then deleting a large body of records permanently shifts
that namespace's calibration.

## YantrikDB's bundled embedder is potion-base-2M at 64 dimensions

The default embedder is `potion-base-2M`, compiled into the binary via
`include_bytes!`, producing 64-dimensional vectors. `BUNDLED_EMBEDDER_DIM`
is 64. No network access is needed at install or at runtime.

## YantrikDB records embedder identity in the meta table

A database stores `embedder_name`, `embedder_digest`, and `embedder_dim`
in its `meta` table. The identity is stamped when the engine itself
produces a vector, not when an embedder is attached — attaching says what
the engine can encode, not what built the vectors already stored.
`adopt_embedder_identity()` is the explicit operator assertion for
databases holding externally-computed vectors.

## Changing a YantrikDB embedder at the same dimension is refused, not accepted

`set_embedder` returns `ChangeEmbedderDigestRequiresReembed` when the
candidate's fingerprint differs from the one that built the index, even
though the dimensions match. Same-dimension-different-model is the
silent-corruption case: queries encode in one space, stored vectors live
in another, nothing panics and results are quietly wrong. The correct
path is `reembed()`.

## YantrikDB HNSW defaults are M=16, ef_construction=200, ef_search=50

These are the parameters the engine constructs its initial SearchState
with. They are carried on SearchState rather than only on the index so a
re-embed can preserve or override them independently.

## YantrikDB read connections come from a pool of four by default

The engine opens a pool of read connections against the same file, sized
by the `YANTRIKDB_READ_POOL` environment variable, defaulting to 4.
Setting it to 0 routes reads through the write connection. In-memory
databases skip the pool entirely, because each `:memory:` open would be a
different database.

## The YantrikDB provenance gate has three modes and fails closed

`GateMode` is `Off`, `Warn`, or `Enforce`. Fresh installs default to
`enforce`; databases migrated from older versions default to `warn`. A
malformed persisted mode is a typed error rather than a silent `Off`.

## The YantrikDB provenance gate blocks inference laundering itself as fact

The gate refuses a write whose declared provenance is internally
inconsistent — for example `source=inference` claiming `kind=fact`
without a confirmation or verification basis. It catches *declared*
contradictions only: a caller that lies about its source is undetectable.

## YantrikDB idempotency claims are keyed by origin, namespace and key

The `idempotency_claims` table has primary key
`(origin_actor, namespace, idempotency_key)`, and an
`INSERT ... ON CONFLICT DO NOTHING` on that key is the serialization
point. Keys must be non-empty after trimming and at most 512 bytes.

## Reusing a YantrikDB idempotency key with different content is a typed error

Same key plus identical payload returns the original rid with nothing
re-written. Same key plus a *different* payload raises
`IdempotencyConflict` — the first write's content stands, and the fix is
to change the key or the payload. In a batch, one conflict fails the
whole batch; batches stay all-or-nothing.

## YantrikDB idempotency claims are not reaped by forget

Nothing updates or deletes a claim row. Retrying a key whose record was
since forgotten returns the tombstoned rid, which is the honest answer:
the write happened exactly once and forgetting it was a separate later
act. Re-recording forgotten content requires a new key.

## memories.origin_actor in YantrikDB is an idempotency scope, not a provenance field

Despite the name, `memories.origin_actor` is only written for writes that
carry an idempotency key, and it is hardcoded to the local actor — a
caller cannot supply a foreign origin. `record_with_rid` does not write it
at all. It shares a name with the oplog's genuine provenance column but
not its meaning.

## The YantrikDB WriteAdmission enum has exactly two variants: Origin and Admitted

Name both variants of the `WriteAdmission` enum and they are `Origin`
and `Admitted`. There is no third variant and no default.

`WriteAdmission` is `Origin` or `Admitted`. `Origin` means a fresh write
that must run the provenance gate; `Admitted` means a consensus-committed
operation being re-applied, which must *not* be re-gated — re-gating a
committed entry would wedge a cluster. It is a required argument, so an
origin caller who forgets gets a compile error rather than a silent
bypass.

## The YantrikDB substitution-category member evidence ladder, ranked strongest to weakest

The three source values, ranked from strongest to weakest, are `seed`,
then `user_confirmed`, then `llm_suggested`. That is the whole ranking:
strongest is `seed`, weakest is `llm_suggested`.

The member evidence ladder is `seed` (3) > `user_confirmed` (2) >
`llm_suggested` (1), with unknown runtime sources treated as 2. Only
`llm_suggested` lands a member as `pending`, which makes it invisible to
lookups. Promotion never demotes.

## YantrikDB recall ranking ignores certainty and source

The scoring function uses similarity, decay, recency, importance and
valence. It does not use certainty, provenance source, correction
lineage, or confirmation history. "Trusted facts outrank untrusted ones"
is true of YantrikDB's write path and false of its retrieval path.

## YantrikDB excludes superseded records from recall by default

When the status read policy is active, records superseded by a newer
revision leave the candidate pool before slot reservation and MMR, so a
stale fact can never outrank or crowd out its own successor.
`include_superseded = true` re-admits them for history queries.

## Use chain_head, not recall, for the current value of a changing fact

Similarity search returns the most *similar* record, which for a value
that changed over time is often a stale revision. `memory(action=
"chain_head", namespace=...)` returns the actual current value of a
chain-shaped namespace.

## YantrikDB full-text search is disabled on encrypted databases

Lexical FTS5 matching over `memories_fts` is skipped entirely when the
database is encrypted, because the stored text is ciphertext. Encrypted
databases fall back to vector similarity alone.

## YantrikDB cold-tier embeddings are zstd-compressed in the same column

Archiving moves a memory from hot to cold storage by compressing its
embedding in place in the `embedding` column and removing it from the
vector index. Compressed blobs are detected by a four-byte magic check
rather than by the tier column, so tier drift cannot corrupt an index
rebuild.

## YantrikDB procedural memory is ordinary rows with type='procedural'

There is no separate skills table. `record_procedural` writes a normal
`memories` row with `memory_type = "procedural"`, importance set from the
effectiveness score, and a four-week half-life.
`surface_procedural` is literally `recall()` filtered to
`memory_type = "procedural"` — same ranking, same miss risk.

## YantrikDB has no pinned or always-inject recall tier

Every retrieval path is top_k similarity. There is no engine primitive
that guarantees a specific memory is surfaced, which means a
hard-constraint rule can be stored correctly and still never reach the
model. Callers needing guaranteed constraints must load them
unconditionally themselves.

## A YantrikDB pack is a sealed single file mounted read-only

`seal_pack` produces a `.ydbpack`: a `VACUUM INTO` copy scoped to one
namespace, with tombstones dropped, host-private tables scrubbed, a
manifest and blake3 content digest written into its own `meta` table, and
`journal_mode=DELETE` so it has no WAL sidecar and opens read-only from
anywhere.

## Mounting a YantrikDB pack does not modify the host database

`mount_pack` opens the pack read-only and builds its own HNSW index and
scoring cache. `unmount_pack` drops that handle. The host file is
byte-identical before and after, which is why mounting is reversible in a
way that importing rows and later deleting them is not.

## Why would a pack refuse to mount

A pack will not mount when its vectors are not provably in the host
database's embedding space. That is the usual reason a mount fails:
`mount_pack` raises `PackEmbedderMismatch`. The other reasons are a
tampered file (the content digest is re-verified at mount and will not
match), an invalid signature, and a pack that is already mounted.

The query is encoded once, by the host's embedder, and searched against
both indexes — so a pack built by a different model returns confident
nonsense rather than an error. `mount_pack` raises
`PackEmbedderMismatch` unless it can prove the spaces match. Dimension
mismatch is always fatal.

## YantrikDB's allow_unverified_embedder covers unproven, never proven-wrong

The mount override applies when compatibility is *unknown* — a legacy
host with no recorded embedder identity, or a manifest with no declared
digest. When both sides declare identities and they disagree, the mount
stays fatal: a flag that buys a known-bad mount is not a safety valve.

## YantrikDB pack results are ranked below host results by a trust tier

Pack candidates are scored with the host's learned weights and then
multiplied by a trust tier — 0.85 signed, 0.75 unsigned, 0.60 unverified
— while host rows keep 1.0. A pack fact must be meaningfully more similar
than one of yours to outrank it.

## A YantrikDB host record can supersede a pack record

Linking a host record to a pack rid with `supersedes` removes that pack
row from the candidate pool. The edge outlives the mount: it dangles
harmlessly while the pack is unmounted and re-applies on remount, so user
corrections survive detach and pack upgrades.

## YantrikDB pack rows reach recall through vector similarity only

A mounted pack contributes candidates from its own HNSW index. Pack rows
do not currently participate in FTS keyword matching, and graph expansion
does not cross the mount boundary.

## YantrikDB pack manifests live in the pack's own meta table

The manifest is stored as JSON under the `meta` key `pack_manifest`,
which makes the file self-describing. The content digest is blake3 over
each `(rid, text)` pair in rid order, length-prefixed, and is
re-verified at mount — a pack edited after sealing is refused.

## A sealed pack cannot be edited, and seal_pack refuses to overwrite an existing file

A pack is read-only once sealed. There is no edit-in-place: changing one
requires re-sealing from source at a new version, because the content
digest is recomputed and re-verified at every mount, so any edit to the
bytes is detected and the mount is refused.

Sealing to a path that already exists raises `PackDestinationExists`, so
a mounted pack can never be rewritten underneath its own reader.

## The current YantrikDB schema version is 38

`SCHEMA_VERSION` is 38 as of v0.10.1. Version 37 added the
`origin_actor`, `idempotency_key` and `confidence_basis` columns to
`memories` plus the `idempotency_claims` table; version 38 was an oplog
index fix.

## Starting and ending a YantrikDB session, and what session_end gives back

`session_start(namespace, client_id="default", metadata=None)` returns a
session id string. `session_end(session_id, summary=None)` needs that id
back — it does not end "the current session" implicitly, and calling it
with no argument is a `TypeError`.

```python
sid = db.session_start(namespace="ops")
report = db.session_end(sid, "shipped the pack")
# {"session_id": ..., "duration_secs": 0.0009, "memory_count": 0,
#  "avg_valence": 0.0, "topics": []}
```

`session_end` returns a summary dict, not a bool: duration, how many
memories were written during the session, average valence and the topics
it touched.

## active_session takes a namespace, and returns None once the session has ended

`active_session(namespace="default")` returns the open session for THAT
namespace as a dict, or `None` if there is not one. The namespace
argument is the part that surprises people: a session started in `ops` is
not visible to `active_session()` with no arguments, because that asks
about the `default` namespace and correctly answers `None`.

After `session_end`, `active_session` for the same namespace returns
`None` — the session moves to `session_history`.

## Reading past YantrikDB sessions with session_history

`session_history(namespace="default", client_id="default", limit=10)`
returns ended sessions as dicts, newest first, each carrying
`status="ended"`, `started_at`, `ended_at` and the `summary` string that
was passed to `session_end`.

This is where a session goes after it ends. `active_session` deliberately
returns only the open one.

## Conversation turns are a ring buffer, verbatim and not embedded

`record_turn(namespace, role, content, max_turns=10)` appends a raw
conversation turn to the namespace working-memory ring buffer and prunes
it to the last `max_turns`. The text is stored **verbatim and is not
embedded**, so turns are not reachable by `recall` — they are recent
context to prepend to a prompt, not memories.

It returns an **integer sequence number** (1, 2, 3 and so on), not a
UUID. Every other write in the engine returns a UUID string, so code that
assumes a rid here is wrong.

## recent_turns takes the namespace FIRST, not a limit

`recent_turns(namespace, limit=10)` returns the last turns for a
namespace, **oldest-first**, ready to prepend to a prompt.

The first positional argument is the namespace. `recent_turns(5)` raises
`TypeError: argument 'namespace': 'int' object is not an instance of
'str'` — it is not a limit, and the mistake fails loudly rather than
silently returning turns from the wrong namespace.

Oldest-first is also deliberate: the list is meant to be concatenated
into a prompt in reading order, not reversed by the caller.

## Turns are not memories, and clearing them is separate

Working-memory turns and memories are different stores. Turns are
verbatim, unembedded, capped by `max_turns` and cleared with
`clear_turns`; memories are embedded, ranked, tombstoned with `forget`
and never dropped by a ring buffer.

If something in a conversation matters beyond the current exchange it has
to be written with `record_text`. Leaving it in the ring buffer means it
disappears after `max_turns` more turns, with no tombstone and no trace.

## Creating a YantrikDB task, and why namespace comes first

`task_add(namespace, title, priority="medium", parent_id=None)` returns
the new task id. The namespace is the first positional argument, before
the title, which reads backwards if you expect `task_add("ship it")` —
that call is a `TypeError` for a missing `title`.

`parent_id` makes the task a subtask of another.

```python
tid = db.task_add("ops", "ship the pack", "high")
```

## Listing and filtering YantrikDB tasks

`task_list(namespace, status=None)` requires the namespace — there is no
list-everything call — and returns tasks priority-ordered as dicts with
`id`, `namespace`, `title`, `status`, `priority`, `parent_id`,
`created_at` and `updated_at`.

A new task has status `"open"`. Passing `status="done"` filters to the
completed ones.

## Updating a YantrikDB task returns whether it existed

`task_update(id, status=None, priority=None)` returns a **bool**: `True`
if a task with that id was found and updated, `False` if it was not.

That return value is the only signal. There is no exception for a missing
id, so a caller that ignores the bool will silently do nothing when the
id is wrong.

## upcoming() answers what is due, where task_list answers what exists

`upcoming()` returns tasks and reminders that are due, across
namespaces. It is the read for "what should I be working on", where
`task_list(namespace)` is the read for "what is in this namespace".

An empty list is the normal answer on a fresh database — it means nothing
is scheduled, not that the call failed.

## YantrikDB personality traits are a fixed vocabulary, and an unknown one silently returns False

`set_personality_trait(name, score)` returns a **bool**, and it returns
`False` when `name` is not one of the engine known traits.

```python
db.set_personality_trait("terse", 0.8)   # -> False. Nothing was stored.
```

There is no exception and no warning. The known traits are the ones
`get_personality()` already lists — `attentiveness`, `depth`, `warmth`
and their siblings — so read that list first, and treat a `False` return
as "that trait does not exist", never as "it was set".

## get_personality returns every trait, including ones never observed

`get_personality()` returns `{"traits": [...]}` where each entry has
`trait_name`, `score`, `confidence`, `sample_count` and `updated_at`.

On a fresh database every trait is present with `score` 0.5,
`confidence` 0.0 and `sample_count` 0. A trait appearing in the output
therefore does NOT mean it has been observed — `confidence` and
`sample_count` are what separate a measured trait from a default one.

## derive_personality recomputes traits from stored memories

`derive_personality()` derives trait scores from what is actually in the
database rather than from what was set by hand, and returns the same
shape as `get_personality()` with updated `confidence` and
`sample_count`.

Use it when the traits should reflect the corpus; use
`set_personality_trait` when a human is asserting one directly.

## run_maintenance_cycle is the sleep cycle, and the engine does not schedule it

`run_maintenance_cycle()` runs one hygiene pass and returns a JSON
**string** summarising what it did — conflicts found, triggers expired,
entities linked, relations upserted, and consolidations if asked for.

The engine owns no timer. A host schedules this; nothing runs it
automatically, so a database that is never maintained simply accumulates.

The heavier corpus-rewriting passes are opt-in and off by default:
`split_oversized=False` and `repair_artifacts=False`. So is merging
similar memories, `run_consolidation=False` since 0.31, here and in
`think()`. Everything else —
think, conflict burn-down, trigger pruning, importance recalibration,
entity backfill, auto-relate — runs unless switched off.

## learned_weights exposes the ranking weights currently in use

`learned_weights()` returns the live scoring parameters:

```python
{"w_sim": 0.5, "w_decay": 0.2, "w_recency": 0.3,
 "gate_tau": 0.25, "alpha_imp": 0.8, "keyword_boost": 0.31,
 "generation": 0}
```

`generation` counts how many times learning has updated them; `0` means
these are the shipped defaults and nothing has been learned yet. This is
the read that answers "why did that rank where it did" without guessing.

## YantrikDB ships seeded substitution categories

`substitution_categories()` is not empty on a fresh database. The engine
seeds categories such as `seed_cloud_providers` and `seed_databases`,
each with a `conflict_mode` of `"exclusive"`, a `status` of `"active"`
and a `member_count`.

`exclusive` is what makes them useful: members of an exclusive category
are treated as alternatives to one another, so a new memory naming one
can be recognised as contradicting a stored memory naming another.

## Category members are ranked by evidence, and llm_suggested lands as pending

`substitution_members(category_id)` lists a category members.
`learn_category_members` adds members observed at runtime, and
`reset_category_to_seed` discards everything learned and restores the
shipped set.

Members carry a source, ranked `seed` above `user_confirmed` above
`llm_suggested`. Only `llm_suggested` lands a member as `pending`, which
makes it invisible to lookups until it is promoted — so a category can
contain a member that is not yet acting on anything.

## Finding contradictions with scan_conflicts, and reading them with get_conflicts

`scan_conflicts()` looks for contradictions and returns what it found;
`get_conflicts()` reads the currently open ones. Both return `[]` on a
database with no contradictions, which is the normal answer and not an
error.

`get_conflict(conflict_id)` reads one. `stats()` carries
`open_conflicts` and `resolved_conflicts` counts if all that is needed is
whether any exist at all.

## Resolving a YantrikDB conflict requires naming a strategy

`resolve_conflict(conflict_id, strategy, winner_rid=None, new_text=None,
resolution_note=None)` needs a strategy — there is no default
resolution. `winner_rid` names which side survives, `new_text` replaces
both with a merged statement, and `resolution_note` records why.

`dismiss_conflict` closes one without picking a winner,
`reclassify_conflict` changes what kind of conflict it is, and
`auto_resolve_conflicts` applies the automatic rules in bulk — which is
also what `run_maintenance_cycle` calls during conflict burn-down.

## Trigger lifecycle: pending, delivered, acknowledged or dismissed

`get_pending_triggers()` returns triggers waiting to fire, and `[]` when
none are. A trigger is then `deliver_trigger(trigger_id)` when shown to
the user, `acknowledge_trigger` when they respond, `act_on_trigger` when
it causes something, and `dismiss_trigger` when it should stop.

`prune_triggers` clears expired ones — `run_maintenance_cycle` does this
too, bounded by `max_pending_triggers=64`. `get_trigger_history` reads
the ones already handled.

## stats() is the one call that answers what is in this database

`stats()` returns counts in a single dict rather than requiring a call
per subsystem:

```python
{"active_memories": 2, "consolidated_memories": 0,
 "tombstoned_memories": 0, "archived_memories": 0,
 "edges": 1, "entities": 2, "operations": 6,
 "open_conflicts": 0, "resolved_conflicts": 0,
 "pending_triggers": 0}
```

`active_memories` excludes tombstoned and archived rows, so it is the
number that matches what recall can return — not the row count of the
memories table.

## is_encrypted is a property, not a method

`db.is_encrypted` is a **property**. Calling it as `db.is_encrypted()`
raises `TypeError: 'bool' object is not callable`, because the property
has already evaluated to a bool by the time the parentheses are applied.

`has_embedder()` sitting next to it IS a method and does need its
parentheses, so the two cannot be used the same way.

## The YantrikDB provenance gate defaults to enforce

`provenance_gate_mode()` returns the current mode, and on a fresh
database it is `"enforce"` — the gate is on by default rather than
opt-in. `set_provenance_gate_mode(mode)` changes it.

`audit_leak_candidates(max_rids=100)` reports records that look like
inference laundered as fact, which is the condition the gate exists to
block.

## How do I install YantrikDB

```bash
pip install yantrikdb
```

That is the whole installation for the Python library. It needs
**Python 3.10 or newer**, and it is about 10 MB because the embedder is
compiled into the wheel — there is no `sentence-transformers` install,
no first-run model download and no ONNX runtime to set up.

If you are wiring YantrikDB into an AI agent rather than writing Python,
install the MCP server instead — see the record on installing it for
Claude, Cursor, Windsurf or Copilot.

## How do I use YantrikDB with Claude, Cursor, Windsurf or Copilot

To use it with Claude, to connect Claude to YantrikDB, or to set
YantrikDB up inside Cursor, Windsurf or Copilot, you install the MCP
server. It is a separate package from the Python library:

```bash
pip install yantrikdb-mcp
```

Then add it to your MCP client configuration:

```json
{
  "mcpServers": {
    "yantrikdb": {
      "command": "yantrikdb-mcp"
    }
  }
}
```

That is the whole setup. The agent then recalls context, records
decisions and detects contradictions without being prompted to.

Note the two package names: `yantrikdb` is the library you import in
Python, `yantrikdb-mcp` is the server an agent talks to. Installing the
first does not give you the second.

## Getting started with YantrikDB: your first database

```python
import yantrikdb

db = yantrikdb.YantrikDB.with_default("memory.db")

db.record("Alice is the engineering lead", importance=0.8, domain="people")
db.record("Project deadline is March 30", importance=0.9, domain="work")

results = db.recall("who leads the team?", top_k=3)
# -> [{"text": "Alice is the engineering lead", "score": 1.0}, ...]

db.close()
```

`with_default()` opens a database using the bundled embedder at 64
dimensions, which is the path that needs no configuration. The file is
created if it does not exist.

Always `close()` when finished — the vector index lives in memory and a
clean close is what checkpoints the WAL sidecars away.

## What YantrikDB requires to run

Python **3.10 or newer**. Nothing else: no external database server, no
vector service, no embedding API, no network access at install time or
at runtime. A YantrikDB database is a single SQLite file on local disk.

The default dependency set is deliberately tiny — the wheel plus two
small utility packages. The heavy scientific stack is only pulled in if
you explicitly opt into the bring-your-own-embedder path.

## Optional YantrikDB installs: bigger embedders and bring-your-own

The default install is all most callers need. Three opt-ins exist:

- **A larger bundled embedder.** `db.set_embedder_named("potion-base-8M")`
  or `"potion-base-32M"` downloads on first call and caches under your
  user data directory, self-hosted rather than from HuggingFace.
- **Your own embedder.** `pip install yantrikdb[sentence-transformers]`
  pulls in sentence-transformers and its torch/transformers closure —
  roughly 2 GB of disk, which is exactly why it is not the default.
- **A slim build with no bundled embedder**, for deployments where the
  ~7 MB bundle is unacceptable. You must then set an embedder yourself.

## Using YantrikDB from Rust

```toml
yantrikdb = "0.11"
```

The Rust crate is the same engine the Python wheel wraps. Two feature
flags matter: `embedder-download` enables `set_embedder_named()` for
runtime model upgrades, and `default-features = false` gives the slim
build with no bundled embedder and no network code path.
