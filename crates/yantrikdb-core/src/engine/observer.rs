//! Engine-level passive event observer API.
//!
//! Wires the observer module into `YantrikDB` for persistence
//! and integration with the cognitive tick and surfacing pipeline.

use crate::error::Result;
use crate::observer::{
    compute_derived_signals, detect_app_sequences, mark_flushed, needs_flush, observe_event,
    query_events, summarize, DerivedSignals, EventBuffer, EventFilter, EventKind, ObserverConfig,
    ObserverState, ObserverSummary, SystemEvent,
};
use serde::{Deserialize, Serialize};

use super::{now, YantrikDB};

/// Meta key for persisted observer state (counters, histogram, config).
const OBSERVER_STATE_META_KEY: &str = "event_observer_state";
/// Meta key for persisted event buffer.
const OBSERVER_BUFFER_META_KEY: &str = "event_observer_buffer";
/// Meta key for persisted observer config.
const OBSERVER_CONFIG_META_KEY: &str = "event_observer_config";
/// Meta key for the scope registry: which namespaces own observer storage, when
/// each was last written, how many events its persisted buffer holds.
const OBSERVER_SCOPES_META_KEY: &str = "event_observer_scopes";

/// The namespace that owns the legacy, unsuffixed keys.
///
/// Every key below is `base` for this scope and `base:{ns}` for any other, so a
/// store that only ever used `default` is byte-identical to what older builds
/// wrote and read.
pub const DEFAULT_OBSERVER_NAMESPACE: &str = "default";

/// The engine rule at the storage boundary: blank means `default`.
///
/// Applied on intake and on every reader, so `""`, `"  "` and a namespace with
/// surrounding whitespace cannot become a second scope of their own.
pub fn scoped_observer_namespace(namespace: &str) -> &str {
    let trimmed = namespace.trim();
    if trimmed.is_empty() {
        DEFAULT_OBSERVER_NAMESPACE
    } else {
        trimmed
    }
}

/// `default` keeps the legacy key; every other scope is suffixed.
fn observer_key(base: &str, namespace: &str) -> String {
    if scoped_observer_namespace(namespace) == DEFAULT_OBSERVER_NAMESPACE {
        base.to_owned()
    } else {
        format!("{base}:{}", scoped_observer_namespace(namespace))
    }
}

/// One scope in the registry.
///
/// This is the store's record that a namespace owns observer storage: how many
/// events its persisted buffer holds, and when it was last written. A scope is
/// removed only by an explicit reset of that scope.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ScopeEntry {
    /// Epoch seconds of the last accepted write in this scope.
    last_write_at: f64,
    /// Events in the persisted buffer at that write.
    buffer_len: usize,
}

/// The set of scopes that own observer storage in this store.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ScopeRegistry {
    #[serde(default)]
    scopes: std::collections::BTreeMap<String, ScopeEntry>,
}

impl ScopeRegistry {
    fn touch(&mut self, namespace: &str, now: f64, buffer_len: usize) {
        self.scopes.insert(
            namespace.to_owned(),
            ScopeEntry {
                last_write_at: now,
                buffer_len,
            },
        );
    }

    /// Register a scope that owns storage but has no buffer yet (a config
    /// document). An existing entry keeps its `buffer_len`: a config write says
    /// nothing about how many events the scope holds.
    fn register(&mut self, namespace: &str, now: f64) {
        self.scopes
            .entry(namespace.to_owned())
            .or_insert(ScopeEntry {
                last_write_at: now,
                buffer_len: 0,
            });
    }
}

fn load_registry(conn: &rusqlite::Connection) -> Result<ScopeRegistry> {
    match YantrikDB::get_meta(conn, OBSERVER_SCOPES_META_KEY)? {
        Some(json) => serde_json::from_str(&json).map_err(meta_decode_error),
        None => Ok(ScopeRegistry::default()),
    }
}

/// The effective config of one namespace, using an already-held connection.
///
/// The `self.*` loaders take the connection lock themselves; calling one while
/// a guard is held deadlocks. Everything inside the intake transaction uses this
/// form.
///
/// `fallback` is the config embedded in the scope's state document. It matters
/// for old stores, which carried their policy in the state blob and never wrote
/// a config key: ignoring it would silently reset such a store to the compiled-in
/// defaults on its next write.
fn load_config_for_conn(conn: &rusqlite::Connection, namespace: &str) -> Result<ObserverConfig> {
    load_config_for_conn_or(conn, namespace, None)
}

fn load_config_for_conn_or(
    conn: &rusqlite::Connection,
    namespace: &str,
    fallback: Option<&ObserverConfig>,
) -> Result<ObserverConfig> {
    let namespace = scoped_observer_namespace(namespace);
    if namespace != DEFAULT_OBSERVER_NAMESPACE {
        let key = observer_key(OBSERVER_CONFIG_META_KEY, namespace);
        if let Some(json) = YantrikDB::get_meta(conn, &key)? {
            return serde_json::from_str(&json).map_err(meta_decode_error);
        }
    }
    if let Some(json) = YantrikDB::get_meta(conn, OBSERVER_CONFIG_META_KEY)? {
        return serde_json::from_str(&json).map_err(meta_decode_error);
    }
    Ok(fallback.cloned().unwrap_or_default())
}

fn save_registry(conn: &rusqlite::Connection, registry: &ScopeRegistry) -> Result<()> {
    let json = serde_json::to_string(registry).map_err(meta_encode_error)?;
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
        rusqlite::params![OBSERVER_SCOPES_META_KEY, json],
    )?;
    Ok(())
}

/// The store-wide observer policy: the unsuffixed config key only.
///
/// A store-wide ceiling must not be read through `config:{ns}` — a per-scope
/// override would then change a global limit depending on who is writing.
fn load_global_config(conn: &rusqlite::Connection) -> Result<ObserverConfig> {
    match YantrikDB::get_meta(conn, OBSERVER_CONFIG_META_KEY)? {
        Some(json) => serde_json::from_str(&json).map_err(meta_decode_error),
        None => Ok(ObserverConfig::default()),
    }
}

/// Decide whether a write may create `namespace`, and refuse rather than evict.
///
/// The decision on #376: no resident cache, and no eviction of an existing
/// scope's storage. A store at the ceiling refuses the *new* scope and writes
/// nothing, so the bound is exact and no scope's data ever disappears to make
/// room for another's.
///
/// `default` is always admitted, and its slot is counted. If `default` has not
/// written yet, one slot stays reserved for it, so at most
/// `max_namespaces - 1` other scopes can exist — otherwise a flood of new scopes
/// could consume every slot and leave the scope every unscoped caller writes to
/// refused.
fn admit_scope(registry: &ScopeRegistry, namespace: &str, max_namespaces: usize) -> Result<()> {
    if registry.scopes.contains_key(namespace) {
        return Ok(());
    }
    if namespace == DEFAULT_OBSERVER_NAMESPACE {
        return Ok(());
    }
    let reserved_for_default =
        usize::from(!registry.scopes.contains_key(DEFAULT_OBSERVER_NAMESPACE));
    let cap = max_namespaces.max(1);
    if registry.scopes.len() + reserved_for_default >= cap {
        return Err(crate::error::YantrikDbError::ObserverNamespaceLimit {
            namespace: namespace.to_owned(),
            max_namespaces: cap,
        });
    }
    Ok(())
}

/// Whether a guarded write may bring a namespace into existence.
///
/// `Create` is the intake path: a namespace without storage becomes a scope,
/// which admission must allow. `ExistingOnly` is the maintenance path: a
/// namespace that owns nothing returns "nothing to do" and stays unregistered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopeAccess {
    Create,
    ExistingOnly,
}

/// A persisted observer document that no longer deserialises.
///
/// Same variant the loaders used before the guard was held across the write,
/// so callers that matched on it keep matching.
fn meta_decode_error(e: serde_json::Error) -> crate::error::YantrikDbError {
    crate::error::YantrikDbError::Database(rusqlite::Error::ToSqlConversionFailure(Box::new(e)))
}

fn meta_encode_error(e: serde_json::Error) -> crate::error::YantrikDbError {
    crate::error::YantrikDbError::Database(rusqlite::Error::ToSqlConversionFailure(Box::new(e)))
}

impl YantrikDB {
    // ── Persistence ──
    //
    // Every document exists once per namespace. `default` keeps the legacy key
    // so an existing store is read and written exactly as before; any other
    // scope gets `{key}:{ns}`. The unsuffixed *config* key is different on
    // purpose: it is the policy default for every scope, and `config:{ns}` is an
    // override. Tuning `buffer_capacity` on an existing store must not silently
    // tune only one namespace.

    /// Load the observer state of the `default` scope.
    pub fn load_observer_state(&self) -> Result<ObserverState> {
        self.load_observer_state_for(DEFAULT_OBSERVER_NAMESPACE)
    }

    /// Load the observer state of one namespace.
    ///
    /// A scope without a state key starts empty: counters are not inherited
    /// from another scope, because they are that scope's counts.
    pub fn load_observer_state_for(&self, namespace: &str) -> Result<ObserverState> {
        let key = observer_key(OBSERVER_STATE_META_KEY, namespace);
        // Scope the conn guard to the get_meta call so it drops before
        // the match body runs. Without this, arms that call self.*
        // methods (which re-acquire conn) will self-deadlock.
        let meta = Self::get_meta(&self.conn(), &key)?;
        match meta {
            Some(json) => serde_json::from_str(&json).map_err(meta_decode_error),
            None => Ok(ObserverState::new()),
        }
    }

    /// Persist the observer state of the `default` scope.
    ///
    /// Through the guarded intake path, like every other write: `default` is
    /// always admitted, and the call leaves the registry entry the ceiling
    /// counts. A saver that wrote the key directly would be a scope that exists
    /// without an entry.
    pub fn save_observer_state(&self, state: &ObserverState) -> Result<()> {
        let state = state.clone();
        self.update_observer_in(DEFAULT_OBSERVER_NAMESPACE, move |_buffer, current| {
            *current = state;
            ((), false)
        })
    }

    /// Load the event buffer of the `default` scope.
    pub fn load_event_buffer(&self) -> Result<EventBuffer> {
        self.load_event_buffer_for(DEFAULT_OBSERVER_NAMESPACE)
    }

    /// Load the event buffer of one namespace.
    pub fn load_event_buffer_for(&self, namespace: &str) -> Result<EventBuffer> {
        let key = observer_key(OBSERVER_BUFFER_META_KEY, namespace);
        // Scope the conn guard to the get_meta call so it drops before
        // the match body runs. Without this, arms that call self.*
        // methods (which re-acquire conn) will self-deadlock.
        let meta = Self::get_meta(&self.conn(), &key)?;
        match meta {
            Some(json) => serde_json::from_str(&json).map_err(meta_decode_error),
            None => Ok(EventBuffer::new(self.observer_capacity_for(namespace))),
        }
    }

    /// Persist the event buffer of the `default` scope.
    ///
    /// Same guarded path as the state: the buffer document and the registry's
    /// `buffer_len` cannot disagree afterwards.
    pub fn save_event_buffer(&self, buffer: &EventBuffer) -> Result<()> {
        let buffer = buffer.clone();
        self.update_observer_in(DEFAULT_OBSERVER_NAMESPACE, move |current, _state| {
            *current = buffer;
            ((), true)
        })
    }

    /// Load the observer configuration with the namespace override applied.
    ///
    /// `config:{ns}` wins when present; otherwise every scope inherits the
    /// unsuffixed policy key; otherwise the compiled-in default applies.
    pub fn load_observer_config(&self) -> Result<ObserverConfig> {
        self.load_observer_config_for(DEFAULT_OBSERVER_NAMESPACE)
    }

    /// Load the effective configuration of one namespace.
    pub fn load_observer_config_for(&self, namespace: &str) -> Result<ObserverConfig> {
        load_config_for_conn(&self.conn(), namespace)
    }

    /// Persist the observer configuration of the `default` scope.
    pub fn save_observer_config(&self, config: &ObserverConfig) -> Result<()> {
        self.save_observer_config_for(DEFAULT_OBSERVER_NAMESPACE, config)
    }

    /// Persist the configuration override for one namespace.
    ///
    /// Writing `default` writes the policy key, because that is what `default`
    /// means for config: the value every other scope inherits.
    ///
    /// A config document is stored data, so this is bound by the same rule as
    /// the intake: the scope is admitted first (a new scope beyond the ceiling
    /// is refused before anything is written) and it appears in the registry
    /// afterwards. A host that sets a per-scope knob in a loop used to leave one
    /// config row per namespace under a cap of two.
    pub fn save_observer_config_for(&self, namespace: &str, config: &ObserverConfig) -> Result<()> {
        self.update_observer_config_in(namespace, |current| {
            *current = config.clone();
            true
        })
    }

    /// One guarded write over a scope's config document.
    ///
    /// `apply` returns whether the document changed; the enable/disable paths
    /// return `false` for a no-op, so re-silencing an already silent kind costs
    /// neither a row nor a registry touch.
    fn update_observer_config_in(
        &self,
        namespace: &str,
        apply: impl FnOnce(&mut ObserverConfig) -> bool,
    ) -> Result<()> {
        let namespace = scoped_observer_namespace(namespace).to_owned();
        let key = observer_key(OBSERVER_CONFIG_META_KEY, &namespace);
        let conn = self.conn();
        let guard = super::savepoint::SavepointGuard::new(&conn, "observer_config")?;
        let result = (|| -> Result<()> {
            let mut registry = load_registry(&conn)?;
            admit_scope(
                &registry,
                &namespace,
                load_global_config(&conn)?.max_namespaces,
            )?;
            let mut config = load_config_for_conn(&conn, &namespace)?;
            if !apply(&mut config) {
                return Ok(());
            }
            let json = serde_json::to_string(&config).map_err(meta_encode_error)?;
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                rusqlite::params![key, json],
            )?;
            registry.register(&namespace, now());
            save_registry(&conn, &registry)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                guard.release()?;
                Ok(())
            }
            // Dropping the unreleased guard rolls the frame back.
            Err(e) => Err(e),
        }
    }

    // ── Main API ──

    /// Observe a system event in the `default` scope.
    ///
    /// Non-blocking from the caller's perspective. The event is validated,
    /// buffered, and tracked. Auto-flushes to disk when thresholds are met.
    ///
    /// Returns `true` if the event was accepted.
    pub fn observe(&self, event: SystemEvent) -> Result<bool> {
        self.observe_in(DEFAULT_OBSERVER_NAMESPACE, event)
    }

    /// Observe a system event in one namespace.
    pub fn observe_in(&self, namespace: &str, event: SystemEvent) -> Result<bool> {
        self.update_observer_in(namespace, |buffer, state| {
            let accepted = observe_event(event, buffer, state);
            let ts = now();
            let flushed = needs_flush(state, ts);
            if flushed {
                mark_flushed(state, ts);
            }
            // Only save the buffer on a flush or with a pending batch: the
            // state is a small document, the buffer is the ring.
            (accepted, flushed || state.pending_batch_count > 0)
        })
    }

    /// Observe multiple events in a batch in the `default` scope.
    pub fn observe_batch(&self, events: Vec<SystemEvent>) -> Result<u32> {
        self.observe_batch_in(DEFAULT_OBSERVER_NAMESPACE, events)
    }

    /// Observe multiple events in a batch, in one namespace.
    pub fn observe_batch_in(&self, namespace: &str, events: Vec<SystemEvent>) -> Result<u32> {
        self.update_observer_in(namespace, |buffer, state| {
            let mut accepted = 0u32;
            for event in events {
                if observe_event(event, buffer, state) {
                    accepted += 1;
                }
            }
            mark_flushed(state, now());
            (accepted, true)
        })
    }

    /// The buffer capacity this namespace may use.
    pub fn observer_capacity_for(&self, namespace: &str) -> usize {
        let namespace = scoped_observer_namespace(namespace);
        match self.load_observer_config_for(namespace) {
            Ok(config) => config.capacity_for(namespace),
            Err(_) => ObserverConfig::default().capacity_for(namespace),
        }
    }

    /// One guarded read-modify-write over one namespace's buffer and state.
    ///
    /// Load and save used to take the connection lock separately, so two
    /// callers could both read the same state and the later write silently
    /// dropped the earlier batch — a lost update with no error and no trace.
    /// The guard is now held across the whole operation, which also makes the
    /// two writes land together: state and buffer cannot disagree about which
    /// events were counted.
    ///
    /// Scoping is by key, so a write in `alpha` cannot overwrite `beta`'s state
    /// at all. The scope registry is updated inside the same transaction, so a
    /// crash cannot leave a scope that the registry does not know about — and a
    /// refused write leaves neither a buffer, nor a state, nor a registry entry.
    ///
    /// The `save_*` methods re-acquire the lock and would deadlock here, so the
    /// writes go through this same guard.
    fn update_observer_in<T>(
        &self,
        namespace: &str,
        apply: impl FnOnce(&mut EventBuffer, &mut ObserverState) -> (T, bool),
    ) -> Result<T> {
        self.update_observer_in_scoped(namespace, ScopeAccess::Create, apply)
            .map(|out| out.expect("a creating write always produces a value"))
    }

    /// The same guarded write, for callers that must not create the scope.
    ///
    /// `ExistingOnly` returns `Ok(None)` when the namespace owns neither a state
    /// document nor a buffer, **before** anything is written. Prune is its only
    /// caller: a host that prunes from a stale list of namespaces used to
    /// register each one and could fill every slot with scopes that hold nothing.
    fn update_observer_in_scoped<T>(
        &self,
        namespace: &str,
        access: ScopeAccess,
        apply: impl FnOnce(&mut EventBuffer, &mut ObserverState) -> (T, bool),
    ) -> Result<Option<T>> {
        let namespace = scoped_observer_namespace(namespace).to_owned();
        let state_key = observer_key(OBSERVER_STATE_META_KEY, &namespace);
        let buffer_key = observer_key(OBSERVER_BUFFER_META_KEY, &namespace);
        let conn = self.conn();

        // The in-process guard serialises callers of *this* instance. A second
        // engine opened on the same file has its own guard, so read and write
        // also have to be one transaction: measured, two instances lost 4 of 50
        // batches with the guard alone. `SavepointGuard` opens `BEGIN
        // IMMEDIATE` on an autocommit connection (so the write lock is taken
        // before the read and the busy timeout applies) and nests as a savepoint
        // when a transaction is already open, where that transaction already
        // provides the atomicity.
        let guard = super::savepoint::SavepointGuard::new(&conn, "observer_intake")?;

        let result = (|| -> Result<Option<T>> {
            // The registry is loaded once: admission reads it and the write
            // below touches it, so a second load only created a second value
            // that shadowed the first.
            let mut registry = load_registry(&conn)?;
            if matches!(access, ScopeAccess::Create) {
                // Admission first: a new scope beyond the ceiling is refused
                // before anything is written, and the ceiling comes from the
                // unsuffixed config only.
                admit_scope(
                    &registry,
                    &namespace,
                    load_global_config(&conn)?.max_namespaces,
                )?;
            }

            let state_meta = Self::get_meta(&conn, &state_key)?;
            let buffer_meta = Self::get_meta(&conn, &buffer_key)?;
            if matches!(access, ScopeAccess::ExistingOnly)
                && state_meta.is_none()
                && buffer_meta.is_none()
            {
                return Ok(None);
            }

            let mut state: ObserverState = match state_meta {
                Some(json) => serde_json::from_str(&json).map_err(meta_decode_error)?,
                None => {
                    // A new scope inherits the effective policy (config:{ns},
                    // else the unsuffixed default) but starts with empty
                    // counters: another scope's counts are not this scope's.
                    let config = load_config_for_conn(&conn, &namespace)?;
                    ObserverState::with_config(config)
                }
            };
            let mut buffer: EventBuffer = match buffer_meta {
                Some(json) => serde_json::from_str(&json).map_err(meta_decode_error)?,
                None => EventBuffer::new(state.config.capacity_for(&namespace)),
            };

            // The policy lives in the config key (with the namespace override),
            // not in the state document. The state's own copy stays as the
            // fallback for stores written before the config key existed — and it
            // is what `observer_disable_kind` writes, so a gate reads the same
            // policy the caller set.
            state.config = load_config_for_conn_or(&conn, &namespace, Some(&state.config))?;

            let (out, write_buffer) = apply(&mut buffer, &mut state);

            let state_json = serde_json::to_string(&state).map_err(meta_encode_error)?;
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                rusqlite::params![state_key, state_json],
            )?;
            if write_buffer {
                let buffer_json = serde_json::to_string(&buffer).map_err(meta_encode_error)?;
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                    rusqlite::params![buffer_key, buffer_json],
                )?;
            }

            registry.touch(&namespace, now(), buffer.len());
            save_registry(&conn, &registry)?;

            Ok(Some(out))
        })();

        match result {
            Ok(out) => {
                guard.release()?;
                Ok(out)
            }
            // Dropping the unreleased guard rolls the frame back.
            Err(e) => Err(e),
        }
    }

    /// Start a new observer session in the `default` scope.
    pub fn observer_start_session(&self) -> Result<()> {
        self.observer_start_session_for(DEFAULT_OBSERVER_NAMESPACE)
    }

    /// Start a new observer session in one namespace.
    ///
    /// Through the same guarded write as the intake: a session start persists a
    /// state document, so it must also register the scope. Loading and saving
    /// around the registry is how a scope ends up in the store without an entry
    /// — the shape this review asked to close.
    pub fn observer_start_session_for(&self, namespace: &str) -> Result<()> {
        self.update_observer_in(namespace, |_buffer, state| {
            state.session_start = now();
            ((), false)
        })
    }

    // ── Query API ──

    /// Get recent events of the `default` scope with optional filtering.
    pub fn observer_recent_events(
        &self,
        filter: &EventFilter,
        limit: usize,
    ) -> Result<Vec<SystemEvent>> {
        self.observer_recent_events_for(DEFAULT_OBSERVER_NAMESPACE, filter, limit)
    }

    /// Get recent events of one namespace with optional filtering.
    pub fn observer_recent_events_for(
        &self,
        namespace: &str,
        filter: &EventFilter,
        limit: usize,
    ) -> Result<Vec<SystemEvent>> {
        let buffer = self.load_event_buffer_for(namespace)?;
        Ok(query_events(&buffer, filter, limit)
            .into_iter()
            .cloned()
            .collect())
    }

    /// Get the event rate (events/sec) for a specific kind in `default`.
    pub fn observer_event_rate(&self, kind: EventKind) -> Result<f64> {
        self.observer_event_rate_for(DEFAULT_OBSERVER_NAMESPACE, kind)
    }

    /// Get the event rate for a specific kind in one namespace.
    pub fn observer_event_rate_for(&self, namespace: &str, kind: EventKind) -> Result<f64> {
        let state = self.load_observer_state_for(namespace)?;
        Ok(state.counters.rate(kind, now()))
    }

    /// Get the 24-hour circadian distribution for an event kind in `default`.
    pub fn observer_circadian_distribution(&self, kind: EventKind) -> Result<[u32; 24]> {
        self.observer_circadian_distribution_for(DEFAULT_OBSERVER_NAMESPACE, kind)
    }

    /// Get the circadian distribution for an event kind in one namespace.
    pub fn observer_circadian_distribution_for(
        &self,
        namespace: &str,
        kind: EventKind,
    ) -> Result<[u32; 24]> {
        let state = self.load_observer_state_for(namespace)?;
        Ok(state.histogram.distribution(kind))
    }

    /// Get a full observer summary of the `default` scope.
    pub fn observer_summary(&self) -> Result<ObserverSummary> {
        self.observer_summary_for(DEFAULT_OBSERVER_NAMESPACE)
    }

    /// Get a full observer summary of one namespace.
    ///
    /// Every figure in it belongs to that namespace alone: the counters, the
    /// histogram and the drops are partitioned by key, not shared.
    pub fn observer_summary_for(&self, namespace: &str) -> Result<ObserverSummary> {
        let buffer = self.load_event_buffer_for(namespace)?;
        let state = self.load_observer_state_for(namespace)?;
        Ok(summarize(&buffer, &state, now()))
    }

    /// Compute derived signals from recent observations of `default`.
    pub fn observer_derived_signals(&self, window_secs: f64) -> Result<DerivedSignals> {
        self.observer_derived_signals_for(DEFAULT_OBSERVER_NAMESPACE, window_secs)
    }

    /// Compute derived signals from recent observations of one namespace.
    pub fn observer_derived_signals_for(
        &self,
        namespace: &str,
        window_secs: f64,
    ) -> Result<DerivedSignals> {
        let buffer = self.load_event_buffer_for(namespace)?;
        let ts = now();
        Ok(compute_derived_signals(&buffer, ts - window_secs, ts))
    }

    /// Detect app transition sequences from recent observations of `default`.
    pub fn observer_detect_app_sequences(&self, max_gap_ms: u64) -> Result<Vec<SystemEvent>> {
        self.observer_detect_app_sequences_for(DEFAULT_OBSERVER_NAMESPACE, max_gap_ms)
    }

    /// Detect app transition sequences from recent observations of one namespace.
    pub fn observer_detect_app_sequences_for(
        &self,
        namespace: &str,
        max_gap_ms: u64,
    ) -> Result<Vec<SystemEvent>> {
        let buffer = self.load_event_buffer_for(namespace)?;
        let ts = now();
        Ok(detect_app_sequences(
            &buffer,
            ts - 3600.0, // Last hour
            max_gap_ms,
        ))
    }

    /// Get the all-time count for a specific kind in `default`.
    pub fn observer_event_total(&self, kind: EventKind) -> Result<u64> {
        self.observer_event_total_for(DEFAULT_OBSERVER_NAMESPACE, kind)
    }

    /// Get the all-time count for a specific kind in one namespace.
    pub fn observer_event_total_for(&self, namespace: &str, kind: EventKind) -> Result<u64> {
        let state = self.load_observer_state_for(namespace)?;
        Ok(state.counters.total(kind))
    }

    // ── Maintenance ──

    /// Prune events older than the configured retention period in `default`.
    pub fn observer_prune(&self) -> Result<usize> {
        self.observer_prune_for(DEFAULT_OBSERVER_NAMESPACE)
    }

    /// Prune events older than the configured retention period (and any
    /// expired sliding-window rate timestamps) in one namespace.
    ///
    /// Same guarded path as the intake, so the registry's `buffer_len` follows
    /// the buffer it describes — but a namespace that owns no storage is not
    /// created by the question. Prune used to go through the creating path,
    /// which registered every name it was asked about: with `max_namespaces=2`,
    /// two prunes of unknown scopes filled the store, and a host that prunes
    /// from a stale list could not write at all afterwards.
    ///
    /// Returns the number of events removed from the event buffer.
    pub fn observer_prune_for(&self, namespace: &str) -> Result<usize> {
        let ts = now();
        let pruned = self.update_observer_in_scoped(
            namespace,
            ScopeAccess::ExistingOnly,
            |buffer, state| {
                let cutoff = ts - state.config.retention_secs;
                let pruned = buffer.prune_before(cutoff);
                state.counters.prune(ts);
                (pruned, pruned > 0)
            },
        )?;
        Ok(pruned.unwrap_or(0))
    }

    /// Prune expired sliding-window timestamps (`EventCounters::recent_timestamps`)
    /// across every observer scope in this store (#381).
    ///
    /// Walks every namespace registered in `event_observer_scopes`, plus the
    /// legacy unsuffixed `default` key if a pre-registry store holds one.
    /// Config-only scopes and scopes with no stale timestamps are skipped
    /// without opening a write transaction or touching `event_observer_scopes`,
    /// so idle scopes neither churn WAL nor rewrite `last_write_at`, and empty
    /// transactions never fire the commit hook (CONCURRENCY.md Rule 10).
    ///
    /// Each scope that actually has stale timestamps is updated inside its own
    /// `SavepointGuard` (`BEGIN IMMEDIATE`), re-reading the state row inside
    /// the transaction so concurrent `observe_in` / `observe_batch_in` calls
    /// (in-process or cross-process) cannot lose events, while releasing the
    /// connection lock between scopes (CONCURRENCY.md Rule 4).
    ///
    /// One unreadable scope never blocks cleanup of the remaining scopes: all
    /// scopes are visited before any per-scope error is returned.
    ///
    /// When `dry_run` is true, returns the count of stale timestamps that
    /// would be removed without mutating the store.
    pub fn observer_prune_timestamps(&self, dry_run: bool) -> Result<usize> {
        let (total_pruned, mut errors) = self.observer_prune_timestamps_with_errors(dry_run)?;
        if let Some((_, err)) = errors.drain(..).next() {
            return Err(err);
        }
        Ok(total_pruned)
    }

    /// Like [`Self::observer_prune_timestamps`], but returns both the count of
    /// timestamps pruned from healthy scopes and any per-scope failures so
    /// [`Self::run_maintenance_cycle`] can report both accurately.
    pub(crate) fn observer_prune_timestamps_with_errors(
        &self,
        dry_run: bool,
    ) -> Result<(usize, Vec<(String, crate::error::YantrikDbError)>)> {
        let ts = now();

        let scopes: Vec<String> = {
            let conn = self.conn();
            let registry = load_registry(&conn)?;
            let mut names: Vec<String> = registry.scopes.keys().cloned().collect();
            if !registry.scopes.contains_key(DEFAULT_OBSERVER_NAMESPACE)
                && Self::get_meta(&conn, OBSERVER_STATE_META_KEY)?.is_some()
            {
                names.push(DEFAULT_OBSERVER_NAMESPACE.to_owned());
            }
            names
        };

        let mut total_pruned = 0usize;
        let mut errors = Vec::new();
        for namespace in scopes {
            match self.prune_scope_timestamps(&namespace, ts, dry_run) {
                Ok(n) => total_pruned += n,
                Err(e) => errors.push((namespace, e)),
            }
        }
        Ok((total_pruned, errors))
    }

    fn prune_scope_timestamps(&self, namespace: &str, ts: f64, dry_run: bool) -> Result<usize> {
        let state_key = observer_key(OBSERVER_STATE_META_KEY, namespace);

        // Read the raw state JSON under a tight lock, then parse off-lock
        // (CONCURRENCY.md Rule 4). Config-only and already-clean scopes return
        // here without ever opening a write transaction.
        let Some(json) = Self::get_meta(&self.conn(), &state_key)? else {
            return Ok(0);
        };
        let preview_state: ObserverState =
            serde_json::from_str(&json).map_err(meta_decode_error)?;
        let stale_preview = preview_state.counters.stale_timestamp_count(ts);
        if dry_run || stale_preview == 0 {
            return Ok(stale_preview);
        }

        // Atomic read-modify-write under `BEGIN IMMEDIATE` so concurrent
        // writers cannot lose events between our read and our write.
        let conn = self.conn();
        let guard = super::savepoint::SavepointGuard::new(&conn, "observer_prune_timestamps")?;
        let pruned = (|| -> Result<usize> {
            let Some(json) = Self::get_meta(&conn, &state_key)? else {
                return Ok(0);
            };
            let mut state: ObserverState =
                serde_json::from_str(&json).map_err(meta_decode_error)?;
            let removed = state.counters.prune_stale(ts);
            if removed == 0 {
                return Ok(0);
            }
            let state_json = serde_json::to_string(&state).map_err(meta_encode_error)?;
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                rusqlite::params![state_key, state_json],
            )?;
            Ok(removed)
        })()?;

        if pruned > 0 {
            guard.release()?;
        }
        // When `pruned == 0`, dropping the unreleased guard rolls back without
        // committing an empty transaction (CONCURRENCY.md Rule 10).
        Ok(pruned)
    }

    /// Disable an event kind in `default`.
    pub fn observer_disable_kind(&self, kind: EventKind) -> Result<()> {
        self.observer_disable_kind_for(DEFAULT_OBSERVER_NAMESPACE, kind)
    }

    /// Disable an event kind in one namespace.
    ///
    /// Writes the namespace's config override, so silencing a kind in one scope
    /// does not silence it everywhere. The write is a stored document, so it is
    /// admitted like any other: a scope beyond the ceiling is refused instead of
    /// leaving a config row outside the registry.
    pub fn observer_disable_kind_for(&self, namespace: &str, kind: EventKind) -> Result<()> {
        self.update_observer_config_in(namespace, |config| {
            if config.disabled_kinds.contains(&kind) {
                return false;
            }
            config.disabled_kinds.push(kind);
            true
        })
    }

    /// Enable an event kind in `default`.
    pub fn observer_enable_kind(&self, kind: EventKind) -> Result<()> {
        self.observer_enable_kind_for(DEFAULT_OBSERVER_NAMESPACE, kind)
    }

    /// Enable an event kind in one namespace.
    pub fn observer_enable_kind_for(&self, namespace: &str, kind: EventKind) -> Result<()> {
        self.update_observer_config_in(namespace, |config| {
            let before = config.disabled_kinds.len();
            config.disabled_kinds.retain(|&k| k != kind);
            config.disabled_kinds.len() != before
        })
    }

    /// Reset the observer in `default` (clear buffer and counters). Irreversible.
    pub fn observer_reset(&self) -> Result<()> {
        self.observer_reset_for(DEFAULT_OBSERVER_NAMESPACE)
    }

    /// Reset one namespace's observer (clear buffer and counters). Irreversible.
    ///
    /// `default` clears what it holds and keeps its slot. Any other scope is
    /// **deleted**: its state, buffer and config documents go, and it leaves the
    /// registry, so an explicit reset frees a slot for a new scope and nothing of
    /// the old scope outlives it. `default`'s unsuffixed config is the policy key
    /// every scope inherits and is never deleted. This is the only place in this
    /// API that deletes a scope's data — the cap refuses, it never evicts.
    pub fn observer_reset_for(&self, namespace: &str) -> Result<()> {
        let namespace = scoped_observer_namespace(namespace).to_owned();
        if namespace == DEFAULT_OBSERVER_NAMESPACE {
            return self.update_observer_in(&namespace, |buffer, state| {
                let capacity = state.config.capacity_for(&namespace);
                *state = ObserverState::with_config(state.config.clone());
                *buffer = EventBuffer::new(capacity);
                ((), true)
            });
        }

        let state_key = observer_key(OBSERVER_STATE_META_KEY, &namespace);
        let buffer_key = observer_key(OBSERVER_BUFFER_META_KEY, &namespace);
        // The config document belongs to the scope, not to the store-wide policy:
        // leaving it behind would let a re-created scope inherit its old disabled
        // kinds and would keep a row outside the registry, so the cap would stop
        // bounding storage. `default` never reaches this branch.
        let config_key = observer_key(OBSERVER_CONFIG_META_KEY, &namespace);
        let conn = self.conn();
        let guard = super::savepoint::SavepointGuard::new(&conn, "observer_reset")?;
        let result = (|| -> Result<()> {
            conn.execute(
                "DELETE FROM meta WHERE key IN (?1, ?2, ?3)",
                rusqlite::params![state_key, buffer_key, config_key],
            )?;
            let mut registry = load_registry(&conn)?;
            registry.scopes.remove(&namespace);
            save_registry(&conn, &registry)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                guard.release()?;
                Ok(())
            }
            Err(e) => Err(e),
        }
    }
}

// ── Tests ──

#[cfg(test)]
mod tests {
    use crate::engine::YantrikDB;
    use crate::observer::{EventFilter, EventKind, ObserverConfig, SystemEvent, SystemEventData};

    fn test_db() -> YantrikDB {
        YantrikDB::new(":memory:", 8).unwrap()
    }

    fn make_event(kind_data: SystemEventData) -> SystemEvent {
        SystemEvent::new(86400.0 * 100.0 + 43200.0, kind_data) // Noon on day 100
    }

    #[test]
    fn test_observer_state_persistence_roundtrip() {
        let db = test_db();

        let event = make_event(SystemEventData::AppOpened { app_id: 14 });
        assert!(db.observe(event).unwrap());

        // Verify state persisted
        let state = db.load_observer_state().unwrap();
        assert_eq!(state.counters.total(EventKind::AppOpened), 1);
    }

    #[test]
    fn test_observer_batch() {
        let db = test_db();

        let events = vec![
            make_event(SystemEventData::AppOpened { app_id: 1 }),
            make_event(SystemEventData::AppOpened { app_id: 2 }),
            make_event(SystemEventData::AppClosed {
                app_id: 1,
                duration_ms: 5000,
            }),
        ];
        let accepted = db.observe_batch(events).unwrap();
        assert_eq!(accepted, 3);

        let state = db.load_observer_state().unwrap();
        assert_eq!(state.counters.total(EventKind::AppOpened), 2);
        assert_eq!(state.counters.total(EventKind::AppClosed), 1);
    }

    /// Regression: load/mutate/save took the connection lock three times, so
    /// two concurrent batches could read the same state and the later write
    /// dropped the earlier one — silently, with the counters short by exactly
    /// one batch and no error anywhere.
    #[test]
    fn concurrent_batches_do_not_lose_events() {
        use std::sync::Arc;
        const THREADS: usize = 4;
        const PER_THREAD: usize = 25;

        let db = Arc::new(test_db());
        let mut handles = Vec::new();
        for _ in 0..THREADS {
            let db = Arc::clone(&db);
            handles.push(std::thread::spawn(move || {
                for _ in 0..PER_THREAD {
                    db.observe_batch(vec![make_event(SystemEventData::AppOpened { app_id: 1 })])
                        .unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        let summary = db.observer_summary().unwrap();
        assert_eq!(
            summary.total_events,
            (THREADS * PER_THREAD) as u64,
            "an accepted batch must be in the state document"
        );
        assert_eq!(
            summary.buffer_size,
            THREADS * PER_THREAD,
            "state and buffer must not disagree about which events were counted"
        );
        let state = db.load_observer_state().unwrap();
        assert_eq!(
            state.counters.total(EventKind::AppOpened),
            (THREADS * PER_THREAD) as u64
        );
    }

    /// The guard is per instance. Two independently opened engines on the same
    /// file are two locks, so an in-process test proves nothing about them.
    ///
    /// Both instances are opened **before** the threads start. Opening a store
    /// runs PRAGMAs that need the file lock, and two concurrent opens fail with
    /// `database is locked` — a race in the test setup that says nothing about
    /// the write path it is meant to measure. (Measured: this test failed at the
    /// open, not at the batch, on the branch as it stood.)
    #[test]
    fn two_engine_instances_on_one_file_do_not_lose_batches() {
        const THREADS: usize = 2;
        const PER_THREAD: usize = 25;

        let dir = std::env::temp_dir().join(format!(
            "ydb-observer-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("store.db");

        let engines: Vec<YantrikDB> = (0..THREADS)
            .map(|_| YantrikDB::new(path.to_str().unwrap(), 8).unwrap())
            .collect();

        let mut handles = Vec::new();
        for db in engines {
            handles.push(std::thread::spawn(move || {
                for _ in 0..PER_THREAD {
                    db.observe_batch(vec![make_event(SystemEventData::AppOpened { app_id: 1 })])
                        .unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        let reader = YantrikDB::new(path.to_str().unwrap(), 8).unwrap();
        let summary = reader.observer_summary().unwrap();
        assert_eq!(
            summary.total_events,
            (THREADS * PER_THREAD) as u64,
            "two instances on one file lost batches: each instance serialises only itself"
        );
    }

    #[test]
    fn test_observer_query() {
        let db = test_db();

        db.observe(make_event(SystemEventData::AppOpened { app_id: 1 }))
            .unwrap();
        db.observe(make_event(SystemEventData::SuggestionAccepted {
            suggestion_id: 1,
            action_kind: "test".to_string(),
            latency_ms: 200,
        }))
        .unwrap();
        db.observe(make_event(SystemEventData::AppOpened { app_id: 2 }))
            .unwrap();

        let filter = EventFilter::new().kind(EventKind::AppOpened);
        let results = db.observer_recent_events(&filter, 10).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_observer_summary() {
        let db = test_db();
        db.observer_start_session().unwrap();

        for i in 0..5 {
            db.observe(make_event(SystemEventData::AppOpened { app_id: i }))
                .unwrap();
        }

        let summary = db.observer_summary().unwrap();
        assert_eq!(summary.buffer_size, 5);
        assert_eq!(summary.most_active_kind, Some(EventKind::AppOpened));
    }

    #[test]
    fn test_observer_disable_kind() {
        let db = test_db();

        db.observer_disable_kind(EventKind::UserTyping).unwrap();

        let event = make_event(SystemEventData::UserTyping {
            app_id: 1,
            duration_ms: 1000,
            characters: 50,
        });
        let accepted = db.observe(event).unwrap();
        assert!(!accepted);

        // Re-enable
        db.observer_enable_kind(EventKind::UserTyping).unwrap();
        let event2 = make_event(SystemEventData::UserTyping {
            app_id: 1,
            duration_ms: 2000,
            characters: 80,
        });
        let accepted2 = db.observe(event2).unwrap();
        assert!(accepted2);
    }

    #[test]
    fn test_observer_derived_signals() {
        let db = test_db();

        db.observe(make_event(SystemEventData::SuggestionAccepted {
            suggestion_id: 1,
            action_kind: "nudge".to_string(),
            latency_ms: 200,
        }))
        .unwrap();
        db.observe(make_event(SystemEventData::SuggestionRejected {
            suggestion_id: 2,
            action_kind: "whisper".to_string(),
        }))
        .unwrap();

        let signals = db.observer_derived_signals(3600.0).unwrap();
        assert!((signals.suggestion_acceptance_rate - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_observer_reset() {
        let db = test_db();

        db.observe(make_event(SystemEventData::AppOpened { app_id: 1 }))
            .unwrap();
        db.observer_reset().unwrap();

        let summary = db.observer_summary().unwrap();
        assert_eq!(summary.buffer_size, 0);
        assert_eq!(summary.total_events, 0);
    }

    #[test]
    fn test_observer_circadian() {
        let db = test_db();

        // Event at noon (hour 12)
        db.observe(make_event(SystemEventData::AppOpened { app_id: 1 }))
            .unwrap();

        let dist = db
            .observer_circadian_distribution(EventKind::AppOpened)
            .unwrap();
        assert_eq!(dist[12], 1);
    }

    // ── Namespacing ──

    #[test]
    fn two_namespaces_have_separate_counters_and_buffers() {
        let db = test_db();

        db.observe_batch_in(
            "alpha",
            vec![
                make_event(SystemEventData::AppOpened { app_id: 1 }),
                make_event(SystemEventData::AppOpened { app_id: 2 }),
            ],
        )
        .unwrap();
        db.observe_batch_in(
            "beta",
            vec![make_event(SystemEventData::UserTyping {
                app_id: 1,
                duration_ms: 10,
                characters: 5,
            })],
        )
        .unwrap();

        let alpha = db.observer_summary_for("alpha").unwrap();
        let beta = db.observer_summary_for("beta").unwrap();
        assert_eq!(alpha.total_events, 2);
        assert_eq!(alpha.buffer_size, 2);
        assert_eq!(beta.total_events, 1);
        assert_eq!(beta.buffer_size, 1);
        assert_eq!(
            alpha.kind_totals,
            vec![(EventKind::AppOpened, 2)],
            "alpha must not see beta's events: {alpha:?}"
        );

        // The default scope never saw either.
        assert_eq!(db.observer_summary().unwrap().total_events, 0);
    }

    #[test]
    fn default_keeps_the_legacy_unsuffixed_keys() {
        let db = test_db();
        db.observe(make_event(SystemEventData::AppOpened { app_id: 1 }))
            .unwrap();

        // A store written only through `default` must be readable by an older
        // build, which knows nothing about `:namespace` suffixes.
        assert!(db
            .conn()
            .query_row(
                "SELECT value FROM meta WHERE key = 'event_observer_state'",
                [],
                |r| r.get::<_, String>(0)
            )
            .is_ok());
        assert!(db
            .conn()
            .query_row(
                "SELECT value FROM meta WHERE key LIKE 'event_observer_state:%'",
                [],
                |_| Ok(())
            )
            .is_err());
    }

    #[test]
    fn blank_and_padded_namespaces_land_in_default() {
        let db = test_db();
        db.observe_in("", make_event(SystemEventData::AppOpened { app_id: 1 }))
            .unwrap();
        db.observe_in("   ", make_event(SystemEventData::AppOpened { app_id: 2 }))
            .unwrap();
        db.observe_in(
            " default ",
            make_event(SystemEventData::AppOpened { app_id: 3 }),
        )
        .unwrap();

        let default = db.observer_summary().unwrap();
        assert_eq!(default.total_events, 3);
    }

    #[test]
    fn config_override_applies_to_one_namespace_only() {
        let db = test_db();

        let mut alpha = db.load_observer_config_for("alpha").unwrap();
        alpha.max_events_per_sec = 1.0;
        db.save_observer_config_for("alpha", &alpha).unwrap();

        assert_eq!(
            db.load_observer_config_for("alpha")
                .unwrap()
                .max_events_per_sec,
            1.0
        );
        assert_eq!(
            db.load_observer_config_for("beta")
                .unwrap()
                .max_events_per_sec,
            ObserverConfig::default().max_events_per_sec,
            "an override in one scope must not tune another"
        );
        assert_eq!(
            db.load_observer_config().unwrap().max_events_per_sec,
            ObserverConfig::default().max_events_per_sec
        );
    }

    #[test]
    fn disabled_kind_is_scoped() {
        let db = test_db();
        db.observer_disable_kind_for("alpha", EventKind::UserTyping)
            .unwrap();

        let typing = || {
            make_event(SystemEventData::UserTyping {
                app_id: 1,
                duration_ms: 1,
                characters: 1,
            })
        };
        assert!(!db.observe_in("alpha", typing()).unwrap());
        assert!(
            db.observe_in("beta", typing()).unwrap(),
            "silencing a kind in alpha must not silence it in beta"
        );
    }

    fn meta_keys_with_prefix(db: &YantrikDB, base: &str) -> Vec<String> {
        let conn = db.conn();
        let mut stmt = conn
            .prepare("SELECT key FROM meta WHERE key = ?1 OR key LIKE ?2 ORDER BY key")
            .unwrap();
        let keys = stmt
            .query_map(rusqlite::params![base, format!("{base}:%")], |r| {
                r.get::<_, String>(0)
            })
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        keys
    }

    fn meta_snapshot(db: &YantrikDB) -> Vec<(String, String)> {
        let conn = db.conn();
        let mut stmt = conn
            .prepare("SELECT key, value FROM meta ORDER BY key")
            .unwrap();
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        rows
    }

    fn set_max_namespaces(db: &YantrikDB, max_namespaces: usize) {
        let mut config = db.load_observer_config().unwrap();
        config.max_namespaces = max_namespaces;
        db.save_observer_config(&config).unwrap();
    }

    /// Give a scope a config override without going through the admitted writer.
    ///
    /// Reaches one level under the public API on purpose: the state under test
    /// is "an unregistered scope carries an override", and since the config
    /// writer is admitted there is no public path to build it at the cap.
    fn write_scope_config_override(db: &YantrikDB, namespace: &str, config: &ObserverConfig) {
        let json = serde_json::to_string(config).unwrap();
        db.conn()
            .execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                rusqlite::params![
                    format!("{}:{namespace}", super::OBSERVER_CONFIG_META_KEY),
                    json
                ],
            )
            .unwrap();
    }

    fn registry_json(db: &YantrikDB) -> String {
        db.conn()
            .query_row(
                "SELECT value FROM meta WHERE key = 'event_observer_scopes'",
                [],
                |r| r.get::<_, String>(0),
            )
            .unwrap_or_default()
    }

    fn opened() -> SystemEvent {
        make_event(SystemEventData::AppOpened { app_id: 1 })
    }

    #[test]
    fn namespaces_beyond_the_cap_are_refused_and_nothing_is_written() {
        let db = test_db();
        // default counts as one slot, so this allows default + two more.
        set_max_namespaces(&db, 3);
        db.observe(opened()).unwrap();
        db.observe_batch_in("alpha", vec![opened()]).unwrap();
        db.observe_batch_in("beta", vec![opened()]).unwrap();
        assert_eq!(meta_keys_with_prefix(&db, "event_observer_buffer").len(), 3);

        let before = meta_snapshot(&db);
        for i in 0..5 {
            let ns = format!("flood{i}");
            let err = db
                .observe_batch_in(&ns, vec![opened()])
                .expect_err("a new scope beyond the cap must be refused");
            match err {
                crate::error::YantrikDbError::ObserverNamespaceLimit {
                    namespace,
                    max_namespaces,
                } => {
                    assert_eq!(namespace, ns, "the refusal names the scope it refused");
                    assert_eq!(max_namespaces, 3, "the refusal names the knob's value");
                }
                other => panic!("expected ObserverNamespaceLimit, got {other:?}"),
            }
            assert_eq!(
                meta_snapshot(&db),
                before,
                "a refused write must leave meta unchanged"
            );
        }

        // The store never grew past the cap, in either document.
        assert!(meta_keys_with_prefix(&db, "event_observer_buffer").len() <= 3);
        assert!(meta_keys_with_prefix(&db, "event_observer_state").len() <= 3);
        // And nothing was taken away from the scopes that were already there.
        assert_eq!(db.observer_summary_for("alpha").unwrap().total_events, 1);
        assert_eq!(db.observer_summary_for("beta").unwrap().total_events, 1);
        assert_eq!(db.observer_summary().unwrap().total_events, 1);
    }

    #[test]
    fn default_is_always_admitted_and_its_slot_is_counted() {
        let db = test_db();
        set_max_namespaces(&db, 2);

        // With default not written yet, one of the two slots stays reserved for
        // it: alpha is admitted, a second scope is not.
        db.observe_in("alpha", opened()).unwrap();
        assert!(matches!(
            db.observe_in("beta", opened()).unwrap_err(),
            crate::error::YantrikDbError::ObserverNamespaceLimit { .. }
        ));

        // default is never refused, and it fills the slot that was reserved.
        db.observe_in("default", opened()).unwrap();
        assert_eq!(meta_keys_with_prefix(&db, "event_observer_state").len(), 2);
        assert!(matches!(
            db.observe_in("gamma", opened()).unwrap_err(),
            crate::error::YantrikDbError::ObserverNamespaceLimit { .. }
        ));

        // A cap of one leaves room for default only.
        let sole = test_db();
        set_max_namespaces(&sole, 1);
        assert!(matches!(
            sole.observe_in("alpha", opened()).unwrap_err(),
            crate::error::YantrikDbError::ObserverNamespaceLimit { .. }
        ));
        sole.observe(opened()).unwrap();
    }

    #[test]
    fn a_namespace_config_override_cannot_raise_the_store_wide_cap() {
        let db = test_db();
        set_max_namespaces(&db, 2);

        // Fill the one non-default slot first, so the refused writer is the
        // scope whose own config says 99. The previous fixture set the override
        // on alpha but let **beta** do the refused write, so admission could
        // read the writer's own config and still pass.
        db.observe_in("beta", opened()).unwrap();

        let mut per_scope = db.load_observer_config_for("alpha").unwrap();
        per_scope.max_namespaces = 99;
        // Written directly, because the public config writer is itself admitted
        // and would refuse an unregistered scope at the cap. This test is about
        // where the ceiling is read from, not about how the override got there.
        write_scope_config_override(&db, "alpha", &per_scope);

        match db.observe_in("alpha", opened()).unwrap_err() {
            crate::error::YantrikDbError::ObserverNamespaceLimit { max_namespaces, .. } => {
                assert_eq!(
                    max_namespaces, 2,
                    "the ceiling is the unsuffixed config's, not the writer's override"
                );
            }
            other => panic!("expected ObserverNamespaceLimit, got {other:?}"),
        }
    }

    #[test]
    fn reset_of_a_non_default_scope_deletes_its_storage_and_frees_its_slot() {
        let db = test_db();
        set_max_namespaces(&db, 2);

        db.observe_batch_in("alpha", vec![opened()]).unwrap();
        assert!(db.observe_in("beta", opened()).is_err());

        db.observer_reset_for("alpha").unwrap();

        assert!(
            meta_keys_with_prefix(&db, "event_observer_buffer").is_empty(),
            "the reset scope's buffer must be gone"
        );
        assert!(
            meta_keys_with_prefix(&db, "event_observer_state").is_empty(),
            "the reset scope's state must be gone"
        );
        let registry = registry_json(&db);
        assert!(
            !registry.contains("alpha"),
            "the reset scope must leave the registry: {registry}"
        );

        // The freed slot is usable.
        db.observe_batch_in("beta", vec![opened()]).unwrap();
        assert_eq!(db.observer_summary_for("beta").unwrap().total_events, 1);
    }

    /// Spranab's probe from the review, as a regression test: a scope's config
    /// document must not outlive the scope it belongs to.
    ///
    /// Before the fix this left five `event_observer_config:` rows under a cap
    /// of two, with only `default` in the registry — the "51 rows under a cap of
    /// two" shape, reached through reset instead of the kind toggles. It also
    /// let a re-created scope inherit its previous disabled kinds.
    #[test]
    fn reset_removes_the_config_document_of_a_non_default_scope() {
        let db = test_db();
        set_max_namespaces(&db, 2);

        // The unsuffixed config is the policy key every scope inherits. Mark it
        // so the test notices if a reset deletes store-wide policy.
        let mut policy = db.load_observer_config().unwrap();
        policy.max_events_per_sec = 4_242.0;
        db.save_observer_config(&policy).unwrap();

        for i in 0..5 {
            let scope = format!("scope{i}");
            db.observer_disable_kind_for(&scope, EventKind::AppOpened)
                .unwrap();
            assert!(
                registry_json(&db).contains(&scope),
                "the config write registers the scope: {}",
                registry_json(&db)
            );

            db.observer_reset_for(&scope).unwrap();

            assert_eq!(
                meta_keys_with_prefix(&db, "event_observer_config"),
                vec!["event_observer_config".to_string()],
                "round {i}: the reset scope's config must be gone, default's must stay"
            );
            assert!(
                !registry_json(&db).contains(&scope),
                "round {i}: the reset scope must leave the registry"
            );

            // Re-create the same namespace: the disabled kind must not survive.
            db.observe_in(&scope, opened()).unwrap();
            assert_eq!(
                db.observer_summary_for(&scope).unwrap().total_events,
                1,
                "round {i}: a re-created scope must start from the store-wide policy"
            );
            db.observer_reset_for(&scope).unwrap();
        }

        assert_eq!(
            db.load_observer_config().unwrap().max_events_per_sec,
            4_242.0,
            "a scope reset must never delete the store-wide policy config"
        );
    }

    #[test]
    fn reset_of_default_clears_it_and_keeps_its_slot() {
        let db = test_db();
        set_max_namespaces(&db, 2);

        db.observe_batch(vec![opened(), opened()]).unwrap();
        assert_eq!(db.observer_summary().unwrap().total_events, 2);

        db.observer_reset().unwrap();

        assert_eq!(db.observer_summary().unwrap().total_events, 0);
        assert_eq!(
            meta_keys_with_prefix(&db, "event_observer_state").len(),
            1,
            "default keeps its keys and its slot"
        );
        db.observe_in("alpha", opened()).unwrap();
        assert!(
            db.observe_in("beta", opened()).is_err(),
            "default still occupies the slot it never gave up"
        );
    }

    #[test]
    fn start_session_and_prune_go_through_the_registry() {
        let db = test_db();
        set_max_namespaces(&db, 2);

        // A session start persists a state document, so it creates a scope —
        // and the registry has to say so.
        db.observer_start_session_for("alpha").unwrap();
        let registry = registry_json(&db);
        assert!(
            registry.contains("alpha"),
            "a scope with a state document must be registered: {registry}"
        );
        // It used the one non-default slot.
        assert!(db.observe_in("beta", opened()).is_err());

        // The old fixture pruned an empty scope, which the load/save path also
        // passed: nothing was removed, so `buffer_len: 0` was never a
        // consequence of the prune. Events first, then prune, then read the
        // registry: without the touch it still says 2 while the buffer is empty.
        db.observe_batch_in("alpha", vec![opened(), opened()])
            .unwrap();
        assert_eq!(db.observer_summary_for("alpha").unwrap().buffer_size, 2);
        let registry = registry_json(&db);
        assert!(
            registry.contains("\"buffer_len\":2"),
            "the registry follows the buffer it describes: {registry}"
        );

        assert_eq!(db.observer_prune_for("alpha").unwrap(), 2);
        let registry = registry_json(&db);
        assert!(
            registry.contains("alpha"),
            "a prune must not unregister the scope: {registry}"
        );
        assert!(
            registry.contains("\"buffer_len\":0"),
            "the registry follows the buffer it describes: {registry}"
        );
    }

    /// A prune is a question about a namespace, not a write that creates it.
    ///
    /// The creating path registered every name it was asked about, so a host
    /// that prunes from a stale list filled the store: two prunes of unknown
    /// scopes under `max_namespaces=2` and no write could succeed afterwards.
    #[test]
    fn prune_does_not_create_a_scope() {
        let db = test_db();
        set_max_namespaces(&db, 2);

        let before = meta_snapshot(&db);
        assert_eq!(db.observer_prune_for("never_written").unwrap(), 0);
        assert_eq!(db.observer_prune_for("also_never_written").unwrap(), 0);
        assert_eq!(
            meta_snapshot(&db),
            before,
            "pruning a namespace without storage must write nothing at all"
        );

        // Both slots are still available for real work.
        db.observe_in("real", opened()).unwrap();
        assert!(db.observe_in("another", opened()).is_err());

        // An existing scope is still pruned, and its entry survives.
        assert_eq!(db.observer_prune_for("real").unwrap(), 1);
        assert!(registry_json(&db).contains("real"));
    }

    /// A config document is stored data: it must not create a scope outside the
    /// ceiling, and a scope that only has one must appear in the registry.
    #[test]
    fn a_config_write_is_admitted_and_registered() {
        let db = test_db();
        set_max_namespaces(&db, 2);

        // A scope beyond the ceiling is refused, and the refusal leaves no row.
        db.observe_in("beta", opened()).unwrap();
        let mut alpha = db.load_observer_config_for("alpha").unwrap();
        alpha.retention_secs = 60.0;
        let before = meta_snapshot(&db);
        assert!(matches!(
            db.save_observer_config_for("alpha", &alpha).unwrap_err(),
            crate::error::YantrikDbError::ObserverNamespaceLimit { .. }
        ));
        assert_eq!(
            meta_snapshot(&db),
            before,
            "a refused config write must leave nothing behind"
        );
        assert!(db
            .observer_disable_kind_for("gamma", EventKind::AppOpened)
            .is_err());

        // A scope that only holds a config document is registered and takes its
        // slot, because it now owns storage.
        let fresh = test_db();
        set_max_namespaces(&fresh, 2);
        assert!(!registry_json(&fresh).contains("\"alpha\""));
        let mut alpha = fresh.load_observer_config_for("alpha").unwrap();
        alpha.max_events_per_sec = 1.0;
        fresh.save_observer_config_for("alpha", &alpha).unwrap();
        assert!(
            registry_json(&fresh).contains("\"alpha\""),
            "a config document is storage, so the registry has to name it"
        );
        assert!(
            fresh.observe_in("beta", opened()).is_err(),
            "the registered scope used the only non-default slot"
        );
    }

    /// Regression (#381): maintenance prunes expired `recent_timestamps` across
    /// all registered idle scopes (and quiet kinds inside active scopes), honors
    /// `dry_run`, skips config-only scopes without creating state rows, leaves
    /// registry `last_write_at`/`buffer_len` untouched, and is idempotent.
    #[test]
    fn maintenance_cycle_prunes_stale_timestamps_across_idle_scopes() {
        let db = test_db();
        let now_ts = crate::engine::now();
        // Older than the 300s rate window, well inside the 30-day buffer retention.
        let stale_ts = now_ts - 600.0;
        let fresh_ts = now_ts;

        let stale_open =
            |id: u16| SystemEvent::new(stale_ts, SystemEventData::AppOpened { app_id: id });
        let stale_typing = |id: u16| {
            SystemEvent::new(
                stale_ts,
                SystemEventData::UserTyping {
                    app_id: id,
                    duration_ms: 10,
                    characters: 5,
                },
            )
        };
        let fresh_open =
            |id: u16| SystemEvent::new(fresh_ts, SystemEventData::AppOpened { app_id: id });

        // Idle default scope: 3 stale timestamps across two kinds.
        db.observe_batch(vec![stale_open(1), stale_open(2), stale_typing(1)])
            .unwrap();
        // Idle named scope `alpha`: 4 stale timestamps.
        db.observe_batch_in(
            "alpha",
            vec![stale_open(1), stale_open(2), stale_open(3), stale_typing(2)],
        )
        .unwrap();
        // Scope `beta`: 2 stale timestamps + 1 fresh timestamp (out-of-order: fresh
        // first, stale second, so maintenance must still evict the stale entries
        // even though the front of the deque is fresh).
        db.observe_batch_in("beta", vec![fresh_open(1), stale_open(2), stale_typing(3)])
            .unwrap();
        // Config-only scope `gamma`: registered in `event_observer_scopes`, owns
        // no state document. Maintenance must not create one.
        let mut gamma_cfg = db.load_observer_config_for("gamma").unwrap();
        gamma_cfg.max_events_per_sec = 50.0;
        db.save_observer_config_for("gamma", &gamma_cfg).unwrap();

        let expected_stale = 3 + 4 + 2;
        let registry_before = registry_json(&db);
        let meta_before = meta_snapshot(&db);

        let minimal_cycle = |dry_run: bool| crate::MaintenanceCycleConfig {
            run_think: false,
            run_consolidation: false,
            burn_down_conflicts: false,
            prune_triggers: false,
            recalibrate_importance: false,
            backfill_entities: false,
            auto_relate: false,
            split_oversized: false,
            repair_artifacts: false,
            dry_run,
            ..Default::default()
        };

        // Dry run reports the exact count without mutating anything.
        let dry_report = db.run_maintenance_cycle(&minimal_cycle(true)).unwrap();
        assert!(dry_report.errors.is_empty(), "{:?}", dry_report.errors);
        assert_eq!(dry_report.observer_timestamps_pruned, Some(expected_stale));
        assert_eq!(
            meta_snapshot(&db),
            meta_before,
            "dry_run maintenance must leave meta byte-for-byte unchanged"
        );

        // Wet run prunes every stale timestamp across all scopes.
        let wet_report = db.run_maintenance_cycle(&minimal_cycle(false)).unwrap();
        assert!(wet_report.errors.is_empty(), "{:?}", wet_report.errors);
        assert_eq!(wet_report.observer_timestamps_pruned, Some(expected_stale));

        let default_state = db.load_observer_state().unwrap();
        assert_eq!(default_state.counters.recent_timestamp_count(), 0);
        assert_eq!(default_state.counters.total(EventKind::AppOpened), 2);
        assert_eq!(default_state.counters.total(EventKind::UserTyping), 1);

        let alpha_state = db.load_observer_state_for("alpha").unwrap();
        assert_eq!(alpha_state.counters.recent_timestamp_count(), 0);
        assert_eq!(alpha_state.counters.total(EventKind::AppOpened), 3);
        assert_eq!(alpha_state.counters.total(EventKind::UserTyping), 1);
        assert_eq!(
            db.observer_summary_for("alpha").unwrap().buffer_size,
            4,
            "pruning rate timestamps must never drop retained buffer events"
        );

        let beta_state = db.load_observer_state_for("beta").unwrap();
        assert_eq!(
            beta_state.counters.recent_timestamp_count(),
            1,
            "beta's fresh timestamp must survive while stale entries are evicted"
        );
        assert_eq!(beta_state.counters.total(EventKind::AppOpened), 2);
        assert_eq!(beta_state.counters.total(EventKind::UserTyping), 1);

        assert!(
            !meta_keys_with_prefix(&db, "event_observer_state")
                .iter()
                .any(|k| k == "event_observer_state:gamma"),
            "config-only scope must not gain a state row during maintenance"
        );
        assert_eq!(
            registry_json(&db),
            registry_before,
            "pruning stale timestamps is not an accepted write and must not touch the registry"
        );

        // Second cycle is a no-op.
        let second_report = db.run_maintenance_cycle(&minimal_cycle(false)).unwrap();
        assert_eq!(second_report.observer_timestamps_pruned, Some(0));
    }

    /// Pre-registry stores hold `event_observer_state` without an
    /// `event_observer_scopes` key. Maintenance must still prune their stale
    /// timestamps without creating a registry row.
    #[test]
    fn maintenance_prunes_legacy_default_scope_without_registry() {
        let db = test_db();
        let stale_ts = crate::engine::now() - 600.0;
        let mut legacy = crate::observer::ObserverState::new();
        legacy.counters.record(EventKind::AppOpened, stale_ts);
        legacy.counters.record(EventKind::UserTyping, stale_ts);
        let json = serde_json::to_string(&legacy).unwrap();
        db.conn()
            .execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                rusqlite::params![super::OBSERVER_STATE_META_KEY, json],
            )
            .unwrap();
        assert!(
            registry_json(&db).is_empty(),
            "precondition: no registry row"
        );

        assert_eq!(db.observer_prune_timestamps(false).unwrap(), 2);
        let after = db.load_observer_state().unwrap();
        assert_eq!(after.counters.recent_timestamp_count(), 0);
        assert_eq!(after.counters.total(EventKind::AppOpened), 1);
        assert_eq!(after.counters.total(EventKind::UserTyping), 1);
        assert!(
            registry_json(&db).is_empty(),
            "pruning a legacy default state must not manufacture a registry row"
        );
    }

    /// `observer_prune_for` prunes expired rate timestamps alongside expired
    /// buffer events, while continuing to return the buffer-event prune count.
    #[test]
    fn observer_prune_for_also_prunes_stale_counter_timestamps() {
        let db = test_db();
        let stale_ts = crate::engine::now() - 600.0;
        db.observe_batch_in(
            "alpha",
            vec![
                SystemEvent::new(stale_ts, SystemEventData::AppOpened { app_id: 1 }),
                SystemEvent::new(
                    stale_ts,
                    SystemEventData::UserTyping {
                        app_id: 1,
                        duration_ms: 10,
                        characters: 5,
                    },
                ),
            ],
        )
        .unwrap();
        assert_eq!(
            db.load_observer_state_for("alpha")
                .unwrap()
                .counters
                .recent_timestamp_count(),
            2
        );

        // Events are younger than the 30-day retention window so 0 buffer rows
        // are removed, yet both expired rate-window timestamps are cleared.
        assert_eq!(db.observer_prune_for("alpha").unwrap(), 0);
        let state = db.load_observer_state_for("alpha").unwrap();
        assert_eq!(state.counters.recent_timestamp_count(), 0);
        assert_eq!(state.counters.total(EventKind::AppOpened), 1);
        assert_eq!(state.counters.total(EventKind::UserTyping), 1);
    }

    /// Concurrent intake and maintenance timestamp pruning across two engine
    /// instances on the same file must not lose any accepted events.
    #[test]
    fn concurrent_observe_and_timestamp_prune_do_not_lose_events() {
        const BATCHES: usize = 30;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("observer_prune_race.db");

        let writer = YantrikDB::new(path.to_str().unwrap(), 8).unwrap();
        let maintainer = YantrikDB::new(path.to_str().unwrap(), 8).unwrap();

        let now_ts = crate::engine::now();
        let stale_ts = now_ts - 600.0;
        // Seed stale entries so maintenance has real write work to perform.
        writer
            .observe_batch_in(
                "alpha",
                vec![
                    SystemEvent::new(
                        stale_ts,
                        SystemEventData::ErrorOccurred {
                            app_id: 1,
                            error_type: "old".to_string(),
                        },
                    ),
                    SystemEvent::new(stale_ts, SystemEventData::UserIdle { duration_ms: 100 }),
                ],
            )
            .unwrap();

        let writer_handle = std::thread::spawn(move || {
            for i in 0..BATCHES {
                let ts = crate::engine::now();
                // Push a fresh event followed by an out-of-order stale event so
                // every batch leaves real stale work for `observer_prune_timestamps`
                // to contend on inside `SavepointGuard`, rather than only on
                // iteration 0.
                writer
                    .observe_batch_in(
                        "alpha",
                        vec![
                            SystemEvent::new(ts, SystemEventData::AppOpened { app_id: i as u16 }),
                            SystemEvent::new(
                                ts - 600.0,
                                SystemEventData::ErrorOccurred {
                                    app_id: i as u16,
                                    error_type: "lagged".to_string(),
                                },
                            ),
                        ],
                    )
                    .unwrap();
            }
        });
        let maintainer_handle = std::thread::spawn(move || {
            for _ in 0..BATCHES {
                maintainer.observer_prune_timestamps(false).unwrap();
            }
            maintainer
        });

        writer_handle.join().unwrap();
        let maintainer = maintainer_handle.join().unwrap();
        // Final sweep after the writer finishes clears any stale entry from the
        // last batch.
        maintainer.observer_prune_timestamps(false).unwrap();

        let reader = YantrikDB::new(path.to_str().unwrap(), 8).unwrap();
        let state = reader.load_observer_state_for("alpha").unwrap();
        assert_eq!(
            state.counters.total(EventKind::AppOpened),
            BATCHES as u64,
            "every concurrent intake event must survive maintenance pruning"
        );
        assert_eq!(
            state.counters.total(EventKind::ErrorOccurred),
            (BATCHES + 1) as u64,
            "seeded and concurrent all-time totals must remain intact"
        );
        assert_eq!(
            reader.observer_summary_for("alpha").unwrap().buffer_size,
            BATCHES * 2 + 2,
            "state and buffer must agree on all accepted events"
        );
        assert_eq!(
            state.counters.stale_timestamp_count(crate::engine::now()),
            0,
            "stale timestamps must be cleared"
        );
    }

    /// Regression (#478 review): one corrupt scope state must not prevent later
    /// scopes from being pruned, and its failure must still surface in
    /// `report.errors` (and as `Err` from direct `observer_prune_timestamps`).
    #[test]
    fn maintenance_cycle_continues_past_corrupt_scope_and_reports_error() {
        let db = test_db();
        let stale_ts = crate::engine::now() - 600.0;
        let stale_open =
            |id: u16| SystemEvent::new(stale_ts, SystemEventData::AppOpened { app_id: id });

        db.observe_batch_in("a", vec![stale_open(1)]).unwrap();
        db.observe_batch_in("b", vec![stale_open(1), stale_open(2)])
            .unwrap();
        db.observe_batch_in("c", vec![stale_open(1), stale_open(2), stale_open(3)])
            .unwrap();

        // Corrupt scope `a` (visited first in BTreeMap order).
        db.conn()
            .execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('event_observer_state:a', '{invalid json')",
                [],
            )
            .unwrap();

        let minimal_cycle = |dry_run: bool| crate::MaintenanceCycleConfig {
            run_think: false,
            run_consolidation: false,
            burn_down_conflicts: false,
            prune_triggers: false,
            recalibrate_importance: false,
            backfill_entities: false,
            auto_relate: false,
            split_oversized: false,
            repair_artifacts: false,
            dry_run,
            ..Default::default()
        };

        // Dry run counts healthy scopes `b` + `c`, reports `a`'s failure, and writes nothing.
        let meta_before = meta_snapshot(&db);
        let dry = db.run_maintenance_cycle(&minimal_cycle(true)).unwrap();
        assert_eq!(dry.observer_timestamps_pruned, Some(5));
        assert!(
            dry.errors
                .iter()
                .any(|e| e.contains("observer_timestamps") && e.contains("a:")),
            "dry_run must report corrupt scope `a`: {:?}",
            dry.errors
        );
        assert_eq!(meta_snapshot(&db), meta_before);

        // Wet run prunes `b` and `c` despite `a` failing, and surfaces `a` in report.errors.
        let wet = db.run_maintenance_cycle(&minimal_cycle(false)).unwrap();
        assert_eq!(wet.observer_timestamps_pruned, Some(5));
        assert!(
            wet.errors
                .iter()
                .any(|e| e.contains("observer_timestamps") && e.contains("a:")),
            "wet run must report corrupt scope `a`: {:?}",
            wet.errors
        );
        assert_eq!(
            db.load_observer_state_for("b")
                .unwrap()
                .counters
                .recent_timestamp_count(),
            0,
            "scope `b` must be pruned even when `a` is unreadable"
        );
        assert_eq!(
            db.load_observer_state_for("c")
                .unwrap()
                .counters
                .recent_timestamp_count(),
            0,
            "scope `c` must be pruned even when `a` is unreadable"
        );

        // Direct `observer_prune_timestamps` also cleans remaining healthy
        // scopes before returning the error.
        db.observe_batch_in("b", vec![stale_open(9)]).unwrap();
        assert!(
            db.observer_prune_timestamps(false).is_err(),
            "direct call must still surface the corrupt scope error"
        );
        assert_eq!(
            db.load_observer_state_for("b")
                .unwrap()
                .counters
                .recent_timestamp_count(),
            0,
            "direct call must still prune healthy scopes after a failing scope"
        );
    }
}
