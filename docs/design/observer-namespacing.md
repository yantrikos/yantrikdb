# Observer namespacing — design note (belief chain, slice 1)

Status: **accepted** (review 6169879249) and implemented in this PR, except
where §9 lists a decision that belongs to the maintainers. §10.2–4 describe what
is now in the tree; slice 2 (formation) is still not started.

Scope: how the passive observer's buffer, state and configuration become
namespace-scoped end to end, so that belief formation can later fill
`AutonomousBelief.namespace` honestly. Non-goals: belief formation, lesson
beliefs, and any move of beliefs into the `CognitiveNode` graph.

## 1. What mixes across scopes today

Verified in `crates/yantrikdb-core/src/`:

| Surface | Fact | Consequence |
|---|---|---|
| Persistence | one state key, one buffer key, one config key (`engine/observer.rs:17-22`) | every scope shares one buffer and one set of counters |
| Rate limit | `max_events_per_sec` on a sliding window in `EventCounters` (`cognition/observer.rs:639`) | one noisy scope spends another scope's budget, and the drop is attributed to whoever writes next |
| Ring | `buffer_capacity` with FIFO eviction (`:366-372`) | a burst in one scope evicts another scope's history |
| Filter | `disabled_kinds` is a single list | a scope cannot silence a kind without silencing it everywhere |
| Statistics | counters and circadian histogram are cumulative per store | they cannot be separated after the fact; a summary is one scope's numbers plus everyone else's |
| Formation input | `engine/flywheel.rs:87-98` reads the single buffer | a per-belief namespace written today would be a guess, not a fact |

This is the same class as the lesson reader that selected `domain = 'experience'`
across the whole store: a scoped field on the output and an unscoped read on the
input.

## 2. Partitioning: keys, and what "default" means

Key layout (meta table):

- `event_observer_buffer` → the buffer for `default` (the legacy key, unchanged)
- `event_observer_buffer:{ns}` → any other namespace
- `event_observer_state` → state for `default` (legacy key, unchanged)
- `event_observer_state:{ns}` → any other namespace
- `event_observer_config` → the **default policy for all scopes** (legacy key)
- `event_observer_config:{ns}` → an override for one scope

Two deliberate choices, both worth disagreeing with if you see it differently:

**`default` keeps the unsuffixed keys.** No store is rewritten, no migration
step, no window in which a store has two sources of truth. Existing Rust
signatures keep their meaning; `load_observer_state()` is the `default` scope's
loader and gains a `_for(ns)` sibling rather than changing its own meaning.

**Config is policy, not tenant data — so the unsuffixed config key is the
default for *every* scope, not only for `default`.** Buffers and state partition;
policy has a store-wide default with optional per-namespace override. Otherwise
an operator who tunes `buffer_capacity` on an existing store would silently tune
only one namespace, and every other scope would keep the compiled-in default.

Effective config = `config:{ns}` if present, else `config`. The per-scope
`buffer_capacity` is the stored bound; §3 has the store-wide arithmetic.

Normalisation: the engine rule is that blank means `default`
(`normalize_namespace` in `record.rs`). It applies on **both** sides — intake and
reader — and to whitespace-only namespaces. A namespace is stored normalised,
never as given.

## 3. Bounded storage

A buffer is a persisted ring. What this section bounds is **stored data**: the
number of scopes that own observer storage, and the number of events in each
scope's persisted buffer. It does not bound working memory during a call, and it
does not bound the store-wide event rate — both are named at the end of this
section as follow-ups.

- `max_namespaces` (default **32**): how many namespaces may own observer
  storage in one store. `default` is always admitted, and **its slot is part of
  the count**, so at most `max_namespaces - 1` other scopes can exist.
- Per-scope capacity keeps its meaning: `default` keeps **10,000** events
  (unchanged), any other scope gets **2,000** (`min(buffer_capacity,
  non_default_buffer_capacity)`). The store-wide figure is therefore
  `10,000 + (max_namespaces - 1) × 2,000` events **under the store-wide
  config**. It is not a bound on a store that carries per-scope overrides: a
  `config:{ns}` override of `buffer_capacity` or `non_default_buffer_capacity`
  raises that scope's capacity (`observer_capacity_for("cfg1") == 100000` with
  an override of 100,000), because capacity is a per-scope knob by design.
  Clamping per-scope capacity to the store-wide config would make the figure
  exact again; that decision is open and is with the maintainer, so this note
  states the condition instead of claiming a bound the code does not enforce.
- `max_buffer_events_total` is **removed**. Under refusal it could only work by
  letting one scope's fullness block another scope's writes, and it was never
  implemented as written: the note claimed the effective capacity was
  `min(config, remaining budget)`, which `capacity_for` never did.

**A scope beyond the ceiling is refused, not evicted.** A write that would
create a new scope while the store is at `max_namespaces` fails with
`YantrikDbError::ObserverNamespaceLimit` and writes **nothing** — no buffer, no
state, no registry entry. Python raises a typed
`yantrikdb.ObserverNamespaceLimit` (a `RuntimeError`, deliberately not a
`ValueError`: the batch is valid, the store is at capacity). The message names
the knob. No scope's data is ever deleted to make room for another's.

**An explicit reset is the one place that deletes.** `observer_reset_for` on a
non-default scope removes that scope's buffer, state and `config:{ns}` documents
and unregisters it, freeing its slot. Nothing of the old scope outlives the
reset, so a re-created scope starts from the store-wide policy instead of
inheriting its previous disabled kinds — and the cap keeps bounding storage,
because no config row can stay behind after its scope is gone. On `default` a
reset clears what the scope holds and keeps its slot and its config: the
unsuffixed config is the policy key every scope inherits and is never deleted.
Nothing else in this surface removes a scope.

**The registry is the truth about which scopes exist.** Intake, session start,
prune, reset and the config writers go through the same guarded transaction, so
a scope cannot be created without an entry — or be counted without storage. A
prune of a namespace that owns nothing writes nothing and registers nothing, and
a config write for a new scope is admitted like any other write. A reset removes
the whole scope — buffer, state and `config:{ns}` — together with its registry
entry, so no document outlives it. The store-wide
ceiling is read from the unsuffixed config only; a `config:{ns}` override must
not change a global limit depending on who is writing.

Precision, because these four numbers are not interchangeable and have been
mistaken for each other:

1. **events in one scope's persisted buffer** — bounded by that scope's capacity;
2. **bytes of a persisted buffer document** — the JSON cost of (1), which is
   what the store actually holds;
3. **working memory during one call** — transient, proportional to the scope
   being written, and **not measured or bounded** by slice 1;
4. **store-wide event rate** — events per second across every scope,
   **not bounded or measured** by slice 1.

Two known follow-ups, separate from this slice:

- a store-wide event-rate limit (only the per-scope `max_events_per_sec` exists);
- trimming `recent_timestamps` for idle scopes — the state document trims them
  only when that scope records again, so an idle scope can hold up to
  `max_events_per_sec × rate_window_secs` timestamps (30,000 at the defaults).
  This predates the namespacing work.

## 4. Atomicity: no lost updates

Today `observe_batch` loads, mutates and saves across separate lock
acquisitions (`engine/observer.rs:147-164`), and the binding runs it detached.
Two threads lose one of the two batches.

The rule for the scoped version:

1. **One transaction per call.** `BEGIN IMMEDIATE` (via `SavepointGuard`, which
   nests as a savepoint when a transaction is already open), read the scoped
   keys, apply the whole batch in memory, write the scoped keys, commit. No
   load/save pair across a lock boundary, no `detached` around a
   read-modify-write.
   **Measured, not assumed:** an in-process guard alone lost **4 of 50** batches
   when two engines were opened on the same file, because each instance
   serialises only its own callers. With the transaction, the multi-instance
   regression test passes. Single-instance concurrency was never the whole
   contract, and a thread test inside one instance would have proved nothing
   about it.
2. **The batch is all-or-nothing.** A rejected element leaves the observer
   exactly as it was, including counters (already true and tested).
3. **No last-writer-wins across scopes.** Because the keys are per scope, a
   concurrent write in `alpha` cannot overwrite `beta`'s state at all; within
   one scope the transaction is the serialisation point.
4. **Idempotence is caller-supplied via `event_id`.** Each event carries a
   caller-supplied opaque `event_id`; the claim is scoped by
   `(origin_actor, namespace)` and written in the same savepoint as the
   buffer/state update. Replaying the same id with the same payload is
   accepted once (accepted=0); the same id with a changed payload raises
   `IdempotencyConflict`; filtered/rate-limited events are not claimed, so a
   retry can succeed. A late outcome is a new observation with its own id.

## 5. Python surface (frozen names and shapes for slice 1)

```python
observe_batch(events: list[dict], namespace: str = "default") -> int
observer_summary(namespace: str = "default") -> dict
autonomous_beliefs(namespace: str = "default") -> list[dict]   # experimental
```

- `events` is a list of **plain dicts**:
  `{"event_id": "evt-1", "kind": "app_opened", "timestamp": 1.7e9, ...fields}`.
  Kind and field names use the `as_str` wire names, never the serde variant
  names (`AppOpened`, `Established`). `event_id` is a required non-empty
  caller-supplied string of at most 512 bytes; it is opaque and scoped by
  `(origin_actor, namespace)`.
- Validation, all-or-nothing: unknown `kind`, unknown key, missing `data`
  payload, non-finite timestamp, missing/blank/oversized `event_id`, or a bad
  element mid-list raises `ValueError` naming the **index**. A replayed id
  with the same payload contributes 0; the same id with a changed payload
  raises `IdempotencyConflict` and rejects the whole batch. Blank `namespace`
  means `default`.
- `observer_summary` returns a fixed key set: `namespace`, `total_events`,
  `buffer_size`, `total_dropped`, `current_rate`, `most_active_kind` (`as_str`
  or `None`), `session_duration_secs`, `pending_batch_count`, `kind_totals`
  (`dict[str, int]`). A capacity refusal is `ObserverNamespaceLimit` (a
  `RuntimeError`), never a `ValueError`. An aggregate reader over all
  scopes, if wanted, is a **separate** function that says so in its name and its
  docstring.
- `autonomous_beliefs` docstring states it is experimental and returns `[]`
  until formation writes non-default namespaces. Nothing in slice 1 does.
- These three names and their keyword names are the stable surface; additions
  arrive as new functions.

## 6. Belief identity is structural

Identity is the tuple **`(namespace, key)`**, not a string prefix.

- Drop `in_namespace` as an identity mechanism. It builds identity by prefixing
  a string, leaves `default` unprefixed, and stacks if called twice — three
  properties a `NodeId`-based reader could never reproduce.
- `dedup_key` is **not exported**. Exporting it freezes a serialisation format.
- Persisted beliefs carry `namespace` and `key` as separate fields.
- Lookup, dedup and merge take the tuple. Two scopes that see the same pattern
  are two beliefs by construction, not by string comparison.

When beliefs move into `CognitiveNode`, the tuple becomes a node attribute and
the identity survives the storage change; only the index changes.

## 7. Observation, evidence, formation are three layers

The chain's value is that each step can be audited separately. Mixing them is
what produced the two evidence defects we already paid for.

**Observation** — raw events, per namespace. No inference, no derived signal is
written back into the buffer.

**Evidence** — what a detector can say about a window: a method, a namespace, a
window `[from, to]`, a distinct-event count, and a provenance tag. Evidence is
not a belief and is not counted as one; it is the only thing formation may read
besides the config.

**Formation** — turns evidence into beliefs under explicit thresholds, and
records what it was formed from (`formed_from: {method, window, event_count}`).

Four rules, each from a defect we measured:

1. **Thresholds count the population that is actually used.** The learning
   gates counted explicit labels that sat on self-pairs and were then dropped —
   the gate was reading a set the fit never trained on. Here: formation counts
   distinct events **inside the window it uses**, not store-wide totals.
2. **No re-fit on the same evidence.** `run_learning` needed its evidence
   watermark; formation gets the same: a belief is not updated again until new
   evidence exists beyond `formed_from.window`.
3. **No circular evidence.** Personality derived a trait from inputs that
   already contained it. Here: a belief, a derived signal, or a forecast is
   never an input to its own evidence; detectors that read the observer read
   **events**, never beliefs.
4. **Abundance is not support.** A 10,000-event ring is not 10,000 observations
   of a pattern. Formation requires distinct sessions or days as well as a
   count, so a single burst cannot establish a belief.

Slice 1 does none of this. It makes the input side honest enough that slice 2
can be argued about with real numbers instead of a guess.

## 8. Backward compatibility

| Store state | Read result |
|---|---|
| only the legacy keys | `default` scope sees exactly today's buffer, state and config |
| blob without `namespace` on a belief | deserialises to `default`, stays readable |
| `config:{ns}` absent | scope inherits the unsuffixed config |
| `state:{ns}` absent | empty state, counters start at 0 (not inherited) |
| namespace `""` or `"  "` | normalised to `default` on intake and on read |

Nothing is rewritten on read. The first write to a non-default scope creates its
keys; `default` keeps writing the legacy keys it always wrote, so an older engine
build can still read a store that only ever used `default`.

## 9. Open decisions (for you, not for me to pre-empt)

1. **`max_events_per_sec`: per scope or store-wide with fair shares?**
   **Direction agreed (Hugo):** per-namespace rate limits **plus** an additional
   global resource limit — a scope cannot spend another scope's budget, and the
   global ceiling protects the store against a namespace explosion. A fair-share
   limiter is still a different mechanism and stays out of this change.
2. **Do non-default scopes need their own `disabled_kinds`?**
   **Direction agreed (Hugo):** global config defaults with per-namespace
   overrides, which is what §2 already proposes — `config:{ns}` overrides the
   unsuffixed policy key.
3. **The two cap values** (`max_namespaces` 32, non-default capacity 2,000) are
   first guesses, not measurements. Your call; they are config, so changing them
   later is not a breaking change. `max_buffer_events_total` is gone: under
   refusal it could only let one scope's fullness block another's writes.
4. **The minimum evidence for formation** — distinct events, distinct days, cap
   on confidence — stays open until slice 2, deliberately.

## 10. Order of work

1. This note.
2. Scoped keys and the scoped loader/saver in Rust, with the legacy
   `default` path byte-identical.
3. `observe_batch` / `observer_summary` in Python with the validation above,
   plus the atomicity rule.
4. The approved API corrections already agreed: dict input, `as_str` wire
   names, no exported `dedup_key`, namespace normalisation, Python shape tests.
5. Slice 2 (formation) — only after 1-4 and only with its evidence rules
   written down first.
