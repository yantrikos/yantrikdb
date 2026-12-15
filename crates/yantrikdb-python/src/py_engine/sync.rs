use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
type PyObject = pyo3::Py<pyo3::PyAny>;

use crate::py_types::*;

use super::{py_vector, run_detached, PyYantrikDB};

fn ops_to_list(
    py: Python<'_>,
    ops: &[yantrikdb_core::replication::OplogEntry],
) -> PyResult<Vec<PyObject>> {
    let mut result = Vec::with_capacity(ops.len());
    for op in ops {
        let dict = PyDict::new(py);
        dict.set_item("op_id", &op.op_id)?;
        dict.set_item("op_type", &op.op_type)?;
        dict.set_item("timestamp", op.timestamp)?;
        dict.set_item("target_rid", &op.target_rid)?;
        dict.set_item("payload", json_to_py(py, &op.payload)?)?;
        dict.set_item("actor_id", &op.actor_id)?;
        dict.set_item("hlc", &op.hlc)?;
        dict.set_item("embedding_hash", &op.embedding_hash)?;
        dict.set_item("origin_actor", &op.origin_actor)?;
        // v0.10 Item 3: exact embedding bytes for re-embedding corrections.
        dict.set_item("embedding", &op.embedding)?;
        result.push(dict.into());
    }
    Ok(result)
}

/// Convert a core `Task` into a Python dict.
fn task_to_dict(py: Python<'_>, t: &yantrikdb_core::Task) -> PyResult<PyObject> {
    let d = PyDict::new(py);
    d.set_item("id", &t.id)?;
    d.set_item("namespace", &t.namespace)?;
    d.set_item("title", &t.title)?;
    d.set_item("status", &t.status)?;
    d.set_item("priority", &t.priority)?;
    d.set_item("parent_id", &t.parent_id)?;
    d.set_item("created_at", t.created_at)?;
    d.set_item("updated_at", t.updated_at)?;
    Ok(d.into())
}

/// A unit-variant enum's wire name, without pinning the serde layout.
///
/// Written per type rather than generically: `serde` itself is not a direct
/// dependency of this crate, and a `T: serde::Serialize` bound would need it.
fn event_kind_name(k: &yantrikdb_core::EventKind) -> String {
    k.as_str().to_string()
}

fn belief_category_name(c: &yantrikdb_core::BeliefCategory) -> String {
    c.as_str().to_string()
}

/// Stage names are spelled out rather than derived from the serde layout: the
/// wire names are `hypothesis`/`emerging`/…, and a variant rename in Rust must
/// not rename a key a host parses.
fn belief_stage_name(s: &yantrikdb_core::BeliefStage) -> String {
    use yantrikdb_core::BeliefStage::*;
    match s {
        Hypothesis => "hypothesis",
        Emerging => "emerging",
        Established => "established",
        Certain => "certain",
        Dying => "dying",
    }
    .to_string()
}

/// The engine's rule, at the boundary: blank means `default`.
fn scoped_namespace(namespace: &str) -> &str {
    if namespace.trim().is_empty() {
        "default"
    } else {
        namespace.trim()
    }
}

/// The accepted fields per event kind, and the serde variant that consumes them.
///
/// `kind` and the field names are the `as_str` wire names a host writes. The
/// variant name is only used to build the document serde parses; it is never
/// part of the contract. The table exists so an unknown key is rejected **by
/// name** instead of vanishing silently — `SystemEventData` has no
/// `deny_unknown_fields`.
const EVENT_FIELDS: &[(&str, &str, &[&str])] = &[
    ("app_opened", "AppOpened", &["app_id"]),
    ("app_closed", "AppClosed", &["app_id", "duration_ms"]),
    (
        "app_sequence",
        "AppSequence",
        &["from_app", "to_app", "gap_ms"],
    ),
    (
        "notification_received",
        "NotificationReceived",
        &["notif_type", "source"],
    ),
    (
        "notification_dismissed",
        "NotificationDismissed",
        &["notif_type", "time_to_dismiss_ms"],
    ),
    (
        "notification_acted_on",
        "NotificationActedOn",
        &["notif_type", "action_taken"],
    ),
    (
        "suggestion_accepted",
        "SuggestionAccepted",
        &["suggestion_id", "action_kind", "latency_ms"],
    ),
    (
        "suggestion_rejected",
        "SuggestionRejected",
        &["suggestion_id", "action_kind"],
    ),
    (
        "suggestion_ignored",
        "SuggestionIgnored",
        &["suggestion_id", "action_kind", "timeout_ms"],
    ),
    (
        "suggestion_modified",
        "SuggestionModified",
        &["suggestion_id", "original_hash", "modified_hash"],
    ),
    ("query_repeated", "QueryRepeated", &["query_hash", "count"]),
    (
        "user_typing",
        "UserTyping",
        &["app_id", "duration_ms", "characters"],
    ),
    ("user_idle", "UserIdle", &["duration_ms"]),
    (
        "tool_call_completed",
        "ToolCallCompleted",
        &["tool_name", "success", "duration_ms"],
    ),
    (
        "llm_called",
        "LlmCalled",
        &["reason", "tokens_used", "latency_ms"],
    ),
    ("error_occurred", "ErrorOccurred", &["app_id", "error_type"]),
];

/// Parse the Python dict list into events, validating the whole batch first.
///
/// All-or-nothing: nothing is handed to the engine unless every element is
/// well-formed, so a bad element mid-list cannot leave the observer half
/// updated.
fn events_from_py(events: &Bound<'_, PyAny>) -> PyResult<Vec<yantrikdb_core::SystemEvent>> {
    let items = events
        .try_iter()
        .map_err(|_| PyValueError::new_err("events: expected a list of dicts"))?;
    let mut out = Vec::new();
    let mut checked = 0usize;
    for (i, item) in items.enumerate() {
        let item = item?;
        let dict = item.cast::<PyDict>().map_err(|_| {
            PyValueError::new_err(format!(
                "events[{i}]: expected a dict, got {}",
                item.get_type()
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|_| "<unknown>".to_string())
            ))
        })?;

        let kind_obj = dict
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err(format!("events[{i}]: missing 'kind'")))?;
        let kind: String = kind_obj
            .extract()
            .map_err(|_| PyValueError::new_err(format!("events[{i}]: 'kind' must be a string")))?;

        let (variant, allowed) = match EVENT_FIELDS.iter().find(|(name, _, _)| *name == kind) {
            Some((_, variant, allowed)) => (*variant, *allowed),
            None => {
                return Err(PyValueError::new_err(format!(
                    "events[{i}]: unknown event kind {kind:?}"
                )))
            }
        };

        let ts_obj = dict
            .get_item("timestamp")?
            .ok_or_else(|| PyValueError::new_err(format!("events[{i}]: missing 'timestamp'")))?;
        let timestamp: f64 = ts_obj.extract().map_err(|_| {
            PyValueError::new_err(format!("events[{i}]: 'timestamp' must be a number"))
        })?;
        if !timestamp.is_finite() {
            return Err(PyValueError::new_err(format!(
                "events[{i}]: 'timestamp' must be finite"
            )));
        }

        let mut payload = serde_json::Map::new();
        for (key, value) in dict.iter() {
            let key: String = key
                .extract()
                .map_err(|_| PyValueError::new_err(format!("events[{i}]: key must be a string")))?;
            if key == "kind" || key == "timestamp" {
                continue;
            }
            if !allowed.contains(&key.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "events[{i}]: unknown field {key:?} for kind {kind:?} (allowed: {allowed:?})"
                )));
            }
            payload.insert(
                key.clone(),
                py_scalar_to_json(&value).map_err(|e| {
                    PyValueError::new_err(format!("events[{i}]: field {key:?}: {e}"))
                })?,
            );
        }

        let doc = serde_json::json!({
            "timestamp": timestamp,
            "data": { variant: serde_json::Value::Object(payload) },
        });
        let event: yantrikdb_core::SystemEvent = serde_json::from_value(doc)
            .map_err(|e| PyValueError::new_err(format!("events[{i}]: {e}")))?;
        // The document is built from `as_str` names, but assert the round trip
        // anyway: a mismatch here would mean the table above disagrees with the
        // engine's own naming.
        debug_assert_eq!(event.kind().as_str(), kind);
        out.push(event);
        checked += 1;
    }
    debug_assert_eq!(checked, out.len());
    Ok(out)
}

/// A Python scalar as JSON, for the event payload.
///
/// Deliberately not `py_types::py_to_json`: that one accepts nested containers
/// and returns a `PyResult`, while an event field is a scalar and a bad one
/// should name its field and index here.
fn py_scalar_to_json(value: &Bound<'_, PyAny>) -> Result<serde_json::Value, String> {
    if value.is_none() {
        return Ok(serde_json::Value::Null);
    }
    if let Ok(b) = value.extract::<bool>() {
        return Ok(serde_json::Value::Bool(b));
    }
    if let Ok(i) = value.extract::<i64>() {
        return Ok(serde_json::Value::Number(i.into()));
    }
    if let Ok(f) = value.extract::<f64>() {
        return serde_json::Number::from_f64(f)
            .map(serde_json::Value::Number)
            .ok_or_else(|| "non-finite number".to_string());
    }
    if let Ok(s) = value.extract::<String>() {
        return Ok(serde_json::Value::String(s));
    }
    Err("expected a string, number, bool or None".to_string())
}

///
/// One autonomous belief as a typed dict.
///
/// Field names are the contract, not the struct's serde layout: renaming a
/// Rust field must not silently rename a key a host parses.
fn autonomous_belief_to_dict(
    py: Python<'_>,
    b: &yantrikdb_core::AutonomousBelief,
) -> PyResult<PyObject> {
    let d = PyDict::new(py);
    d.set_item("namespace", &b.namespace)?;
    d.set_item("description", &b.description)?;
    d.set_item("category", belief_category_name(&b.category))?;
    d.set_item("stage", belief_stage_name(&b.stage))?;
    d.set_item("confidence", b.confidence)?;
    d.set_item("confirming_observations", b.confirming_observations)?;
    d.set_item("contradicting_observations", b.contradicting_observations)?;
    d.set_item("formed_at", b.formed_at)?;
    d.set_item("last_updated", b.last_updated)?;
    // `dedup_key` is deliberately not exported: it is the store's internal
    // identity, and a prefix-based one at that. Identity is (namespace, key).
    Ok(d.into())
}
#[pymethods]
impl PyYantrikDB {
    // ── Storage tier operations ──

    fn archive(slf: &Bound<'_, Self>, rid: &str) -> PyResult<bool> {
        Self::detached(slf, |db| db.archive(rid))
    }

    fn hydrate(slf: &Bound<'_, Self>, rid: &str) -> PyResult<bool> {
        Self::detached(slf, |db| db.hydrate(rid))
    }

    #[pyo3(signature = (max_active,))]
    fn evict(slf: &Bound<'_, Self>, max_active: usize) -> PyResult<Vec<String>> {
        Self::detached(slf, |db| db.evict(max_active))
    }

    // ── Replication API (V5 P2P Sync) ──

    #[pyo3(signature = (since_hlc=None, since_op_id=None, exclude_actor=None, limit=1000))]
    fn extract_ops_since(
        slf: &Bound<'_, Self>,
        since_hlc: Option<Vec<u8>>,
        since_op_id: Option<&str>,
        exclude_actor: Option<&str>,
        limit: usize,
    ) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        // 0.13.2: pass the provider so sealed payloads unseal — without
        // it a sealed row would parse to an EMPTY payload and the op
        // would replicate as a no-op.
        let ops = Self::detached(slf, |db| {
            yantrikdb_core::replication::extract_ops_since_enc(
                &db.conn(),
                db.encryption(),
                since_hlc.as_deref(),
                since_op_id,
                exclude_actor,
                limit,
            )
        })?;

        ops_to_list(py, &ops)
    }

    /// The next ops for a peer, in the order they arrived in this store.
    ///
    /// `after_op_id` is the last op the peer took from this store (`None` the
    /// first time). Returns `{"ops", "next", "has_more", "cursor_found"}`.
    /// Apply `ops`, then store `next` (`{"hlc", "op_id"}`, or `None` when
    /// there was nothing new) with `set_peer_cursor`, and call again while
    /// `has_more`. `cursor_found` is False when this store does not hold
    /// `after_op_id`; the page then starts from the beginning.
    #[pyo3(signature = (after_op_id=None, exclude_actor=None, limit=1000))]
    fn extract_ops_page(
        slf: &Bound<'_, Self>,
        after_op_id: Option<&str>,
        exclude_actor: Option<&str>,
        limit: usize,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let page = Self::detached(slf, |db| {
            yantrikdb_core::replication::extract_ops_page(
                &db.conn(),
                db.encryption(),
                after_op_id,
                exclude_actor,
                limit,
            )
        })?;
        let dict = PyDict::new(py);
        dict.set_item("ops", ops_to_list(py, &page.ops)?)?;
        match &page.next {
            Some((hlc, op_id)) => {
                let next = PyDict::new(py);
                next.set_item("hlc", hlc)?;
                next.set_item("op_id", op_id)?;
                dict.set_item("next", next)?;
            }
            None => dict.set_item("next", py.None())?,
        }
        dict.set_item("has_more", page.has_more)?;
        dict.set_item("cursor_found", page.cursor_found)?;
        Ok(dict.into())
    }

    fn apply_ops(slf: &Bound<'_, Self>, ops: Vec<Bound<'_, PyDict>>) -> PyResult<PyObject> {
        // Closed is reported before any argument error, as before the
        // GIL sweep (#271).
        let db = Self::engine_handle(slf)?;
        let py = slf.py();
        let mut entries = Vec::with_capacity(ops.len());
        for d in &ops {
            let op_id: String = d
                .get_item("op_id")?
                .ok_or_else(|| PyValueError::new_err("Each op must have 'op_id'"))?
                .extract()?;
            let op_type: String = d
                .get_item("op_type")?
                .ok_or_else(|| PyValueError::new_err("Each op must have 'op_type'"))?
                .extract()?;
            let timestamp: f64 = d
                .get_item("timestamp")?
                .ok_or_else(|| PyValueError::new_err("Each op must have 'timestamp'"))?
                .extract()?;
            let target_rid: Option<String> = d
                .get_item("target_rid")?
                .and_then(|v| if v.is_none() { None } else { Some(v) })
                .map(|v| v.extract())
                .transpose()?;
            let payload = d
                .get_item("payload")?
                .map(|v| py_to_json(&v))
                .transpose()?
                .unwrap_or(serde_json::json!({}));
            let actor_id: String = d
                .get_item("actor_id")?
                .ok_or_else(|| PyValueError::new_err("Each op must have 'actor_id'"))?
                .extract()?;
            let hlc: Vec<u8> = d
                .get_item("hlc")?
                .ok_or_else(|| PyValueError::new_err("Each op must have 'hlc'"))?
                .extract()?;
            let embedding_hash: Option<Vec<u8>> = d
                .get_item("embedding_hash")?
                .and_then(|v| if v.is_none() { None } else { Some(v) })
                .map(|v| v.extract())
                .transpose()?;
            let origin_actor: String = d
                .get_item("origin_actor")?
                .ok_or_else(|| PyValueError::new_err("Each op must have 'origin_actor'"))?
                .extract()?;
            // v0.10 Item 3: optional exact embedding bytes for re-embedding
            // corrections. Absent on every other op and on pre-v0.10 peers.
            let embedding: Option<Vec<u8>> = d
                .get_item("embedding")?
                .and_then(|v| if v.is_none() { None } else { Some(v) })
                .map(|v| v.extract())
                .transpose()?;

            entries.push(yantrikdb_core::replication::OplogEntry {
                op_id,
                op_type,
                timestamp,
                target_rid,
                payload,
                actor_id,
                hlc,
                embedding_hash,
                origin_actor,
                embedding,
            });
        }

        let stats = run_detached(slf.py(), db, |db| {
            yantrikdb_core::replication::apply_ops(db, &entries)
        })?;
        let dict = PyDict::new(py);
        dict.set_item("ops_applied", stats.ops_applied)?;
        dict.set_item("ops_skipped", stats.ops_skipped)?;
        Ok(dict.into())
    }

    fn get_peer_watermark(slf: &Bound<'_, Self>, peer_actor: &str) -> PyResult<Option<PyObject>> {
        let watermark = Self::detached(slf, |db| {
            yantrikdb_core::replication::get_peer_watermark(&db.conn(), peer_actor)
        })?;
        match watermark {
            Some((hlc, op_id)) => {
                let dict = PyDict::new(slf.py());
                dict.set_item("hlc", &hlc)?;
                dict.set_item("op_id", &op_id)?;
                Ok(Some(dict.into()))
            }
            None => Ok(None),
        }
    }

    fn set_peer_watermark(
        slf: &Bound<'_, Self>,
        peer_actor: &str,
        hlc: Vec<u8>,
        op_id: &str,
    ) -> PyResult<()> {
        Self::detached(slf, |db| {
            yantrikdb_core::replication::set_peer_watermark(&db.conn(), peer_actor, &hlc, op_id)
        })
    }

    /// The op id to pass to the peer's `extract_ops_page`, or `None` to read
    /// it from the beginning. Positions stored with `set_peer_watermark` are
    /// not returned: that peer may have skipped ops before them.
    fn get_peer_cursor(slf: &Bound<'_, Self>, peer_actor: &str) -> PyResult<Option<String>> {
        Self::detached(slf, |db| {
            yantrikdb_core::replication::get_peer_cursor(&db.conn(), peer_actor)
        })
    }

    /// Store a page's `next` after applying the page.
    fn set_peer_cursor(
        slf: &Bound<'_, Self>,
        peer_actor: &str,
        hlc: Vec<u8>,
        op_id: &str,
    ) -> PyResult<()> {
        Self::detached(slf, |db| {
            yantrikdb_core::replication::set_peer_cursor(&db.conn(), peer_actor, &hlc, op_id)
        })
    }

    /// Read one peer, or every peer, from the beginning at the next sync. Ops
    /// already here are skipped. Returns how many positions were dropped.
    #[pyo3(signature = (peer_actor=None))]
    fn reset_peer_cursors(slf: &Bound<'_, Self>, peer_actor: Option<&str>) -> PyResult<usize> {
        Self::detached(slf, |db| {
            yantrikdb_core::replication::reset_peer_cursors(&db.conn(), peer_actor)
        })
    }

    fn rebuild_vec_index(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Self::detached(slf, |db| db.rebuild_vec_index())
    }

    fn rebuild_graph_index(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Self::detached(slf, |db| db.rebuild_graph_index())
    }

    /// Repair memories whose stored text carries a leaked tool-call
    /// serialization artifact (task 30). Call with `dry_run=True` first to
    /// see the scope, then `dry_run=False` to apply. Returns a report dict.
    #[pyo3(signature = (dry_run = true))]
    fn repair_tool_call_artifacts(slf: &Bound<'_, Self>, dry_run: bool) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.repair_tool_call_artifacts(dry_run))?;

        let dict = PyDict::new(py);
        dict.set_item("dry_run", report.dry_run)?;
        dict.set_item("scanned", report.scanned)?;
        dict.set_item("artifacts_found", report.artifacts_found)?;
        dict.set_item("repaired", report.repaired)?;
        dict.set_item(
            "skipped_concurrent_modification",
            report.skipped_concurrent_modification,
        )?;
        dict.set_item("stripped_bytes", report.stripped_bytes)?;
        dict.set_item("sample_rids", report.sample_rids)?;

        let errors = pyo3::types::PyList::empty(py);
        for e in &report.errors {
            let ed = PyDict::new(py);
            ed.set_item("rid", &e.rid)?;
            ed.set_item("message", &e.message)?;
            errors.append(ed)?;
        }
        dict.set_item("errors", errors)?;

        Ok(dict.into())
    }

    /// Re-encode records whose vectors are missing or unusable, using the
    /// embedder that is ALREADY ACTIVE.
    ///
    /// This is not a re-embed: it changes no model, fingerprint, dimension or
    /// generation, so none of the cutover machinery applies. It fills in
    /// vectors that are absent or malformed, in the space the engine is
    /// already using.
    ///
    /// The case that matters most is REPLICATION — the follower insert omits
    /// `embedding`, `embedding_model` and `embedding_generation` entirely, so
    /// replicated rows arrive active in SQL and invisible to semantic recall.
    /// Without this binding that repair was reachable only from Rust, which
    /// meant an operator hitting the problem through the server or MCP had no
    /// way to run it.
    ///
    /// `namespace=None` sweeps the whole store. Call with `dry_run=True`
    /// first; it reports what it would touch without writing.
    #[pyo3(signature = (namespace = None, dry_run = true))]
    fn refresh_embeddings(
        slf: &Bound<'_, Self>,
        namespace: Option<&str>,
        dry_run: bool,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        // An attached Python embedder re-encodes the rows, in the precedence
        // every write follows. The engine's refresh_embeddings could only use
        // its own, so on a follower whose only embedder is a Python one the
        // replicated rows (which arrive without vectors) could never be
        // repaired: it raised "No embedder configured". The rows are encoded
        // inside the detached call, re-taking the GIL once per batch of up
        // to 256 texts.
        let (db, embedder) = Self::engine_and_embedder(slf)?;
        // The rows record no embedding_model (NULL): never the engine's
        // embedder, which did not make these vectors (#304 review 3), and
        // not the Python embedder's self-declared `name` either, which the
        // engine cannot vouch for. Every other write a Python embedder makes
        // leaves it NULL too (#304 review 4).
        let report = run_detached(py, db, |db| match embedder.as_ref() {
            Some(emb) => {
                db.refresh_embeddings_with_batch(namespace, dry_run, None, |texts: &[&str]| {
                    Python::attach(|py| {
                        texts
                            .iter()
                            .map(|text| {
                                emb.call_method1(py, "encode", (*text,))
                                    .and_then(|out| py_vector(py, &out))
                                    .map_err(|e| {
                                        yantrikdb_core::YantrikDbError::Inference(e.to_string())
                                    })
                            })
                            .collect()
                    })
                })
            }
            None => db.refresh_embeddings(namespace, dry_run),
        })?;

        let dict = PyDict::new(py);
        dict.set_item("dry_run", report.dry_run)?;
        dict.set_item("namespace", report.namespace.clone())?;
        dict.set_item("scanned", report.scanned)?;
        dict.set_item("unusable_found", report.unusable_found)?;
        dict.set_item("refreshed", report.refreshed)?;
        dict.set_item(
            "skipped_concurrent_modification",
            report.skipped_concurrent_modification,
        )?;
        dict.set_item("sample_rids", report.sample_rids.clone())?;

        let errors = pyo3::types::PyList::empty(py);
        for e in &report.errors {
            let ed = PyDict::new(py);
            ed.set_item("rid", &e.rid)?;
            ed.set_item("message", &e.message)?;
            errors.append(ed)?;
        }
        dict.set_item("errors", errors)?;

        Ok(dict.into())
    }

    /// Revert stale, unused, high-importance memories toward baseline
    /// (use-it-or-lose-it, task 32). Background maintenance; call with
    /// `dry_run=True` first. Returns a report dict.
    #[pyo3(signature = (dry_run = true))]
    fn recalibrate_unused_importance(slf: &Bound<'_, Self>, dry_run: bool) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.recalibrate_unused_importance(dry_run))?;

        let dict = PyDict::new(py);
        dict.set_item("dry_run", report.dry_run)?;
        dict.set_item("scanned", report.scanned)?;
        dict.set_item("adjusted", report.adjusted)?;
        dict.set_item("total_drift", report.total_drift)?;
        dict.set_item("sample_rids", report.sample_rids)?;
        Ok(dict.into())
    }

    /// Split oversized episodic memories into atomic semantic facts linked
    /// back to the source episode (task 33). Background maintenance; call
    /// with `dry_run=True` first. `min_chars` is the plaintext length above
    /// which an episode is a candidate. Returns a report dict.
    #[pyo3(signature = (dry_run = true, min_chars = 1500))]
    fn split_oversized_episodes(
        slf: &Bound<'_, Self>,
        dry_run: bool,
        min_chars: usize,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.split_oversized_episodes(dry_run, min_chars))?;

        let dict = PyDict::new(py);
        dict.set_item("dry_run", report.dry_run)?;
        dict.set_item("episodes_scanned", report.episodes_scanned)?;
        dict.set_item("episodes_split", report.episodes_split)?;
        dict.set_item("atomic_facts_created", report.atomic_facts_created)?;
        dict.set_item("sample_parent_rids", report.sample_parent_rids)?;
        dict.set_item("errors", report.errors)?;
        Ok(dict.into())
    }

    /// Burn down open conflicts: auto-resolve the unambiguous ones
    /// (newer-supersedes) and leave ambiguous/high-stakes ones for an
    /// operator (task 26). Dry-run first. Returns a report dict.
    #[pyo3(signature = (dry_run = true))]
    fn auto_resolve_conflicts(slf: &Bound<'_, Self>, dry_run: bool) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.auto_resolve_conflicts(dry_run))?;

        let dict = PyDict::new(py);
        dict.set_item("dry_run", report.dry_run)?;
        dict.set_item("open_before", report.open_before)?;
        dict.set_item("auto_resolved", report.auto_resolved)?;
        dict.set_item("routed_to_operator", report.routed_to_operator)?;
        dict.set_item("sample_resolved", report.sample_resolved)?;
        dict.set_item("errors", report.errors)?;
        Ok(dict.into())
    }

    /// Bound the pending-trigger backlog: expire overdue triggers and evict
    /// the lowest-urgency excess over `max_pending` (task 27). Dry-run first.
    #[pyo3(signature = (dry_run = true, max_pending = 64))]
    fn prune_triggers(
        slf: &Bound<'_, Self>,
        dry_run: bool,
        max_pending: usize,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.prune_triggers(dry_run, max_pending))?;

        let dict = PyDict::new(py);
        dict.set_item("dry_run", report.dry_run)?;
        dict.set_item("pending_before", report.pending_before)?;
        dict.set_item("expired_overdue", report.expired_overdue)?;
        dict.set_item("expired_stale", report.expired_stale)?;
        dict.set_item("expired_over_cap", report.expired_over_cap)?;
        dict.set_item("pending_after", report.pending_after)?;
        Ok(dict.into())
    }

    /// Total skill outcomes recorded in the durable timeline (task 28).
    fn skill_outcome_count(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Self::detached(slf, |db| db.skill_outcome_count())
    }

    /// Run one maintenance cycle — the sleep cycle (task 24). Drives the
    /// enabled hygiene passes once and returns a JSON summary string. The
    /// heavier corpus-rewriting passes (split, repair) are opt-in, and so is
    /// merging similar memories (`run_consolidation`). A host
    /// schedules this on a timer; the engine does not own one.
    #[pyo3(signature = (
        run_think = true,
        burn_down_conflicts = true,
        prune_triggers = true,
        max_pending_triggers = 64,
        recalibrate_importance = true,
        backfill_entities = true,
        auto_relate = true,
        max_auto_relate_edges = 500,
        split_oversized = false,
        split_min_chars = 1500,
        repair_artifacts = false,
        dry_run = false,
        run_consolidation = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_maintenance_cycle(
        slf: &Bound<'_, Self>,
        run_think: bool,
        burn_down_conflicts: bool,
        prune_triggers: bool,
        max_pending_triggers: usize,
        recalibrate_importance: bool,
        backfill_entities: bool,
        auto_relate: bool,
        max_auto_relate_edges: usize,
        split_oversized: bool,
        split_min_chars: usize,
        repair_artifacts: bool,
        dry_run: bool,
        run_consolidation: bool,
    ) -> PyResult<String> {
        let cfg = yantrikdb_core::MaintenanceCycleConfig {
            run_think,
            run_consolidation,
            burn_down_conflicts,
            prune_triggers,
            max_pending_triggers,
            recalibrate_importance,
            backfill_entities,
            auto_relate,
            max_auto_relate_edges,
            split_oversized,
            split_min_chars,
            repair_artifacts,
            dry_run,
        };
        let report = Self::detached(slf, |db| db.run_maintenance_cycle(&cfg))?;
        Ok(serde_json::to_string(&report).map_err(|e| {
            // A maintenance cycle that RAN must never report as "{}" — the
            // caller could not tell "ran, report lost" from "did nothing".
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "report serialization failed after the cycle ran: {e}"
            ))
        })?)
    }

    /// The last persisted maintenance-cycle summary (JSON), or None.
    fn last_maintenance_cycle(slf: &Bound<'_, Self>) -> PyResult<Option<String>> {
        Self::detached(slf, |db| db.last_maintenance_cycle())
    }

    /// The maintenance-debt ledger — how overdue is cognition? Returns a dict
    /// with exactly four keys: `writes_since_think` (memory writes committed
    /// since cognition last completed a pass), `last_think_at` (epoch float,
    /// None if cognition has never run), `open_conflicts`, and
    /// `pending_triggers`. Read-only and cheap; a reactive host (the MCP
    /// server) surfaces this to the calling LLM, which acts as the scheduler
    /// the passive engine deliberately does not own.
    fn maintenance_debt(slf: &Bound<'_, Self>) -> PyResult<PyObject> {
        let py = slf.py();
        let debt = Self::detached(slf, |db| Ok(db.maintenance_debt()))?;
        let dict = PyDict::new(py);
        dict.set_item("writes_since_think", debt.writes_since_think)?;
        dict.set_item("last_think_at", debt.last_think_at)?;
        dict.set_item("open_conflicts", debt.open_conflicts)?;
        dict.set_item("pending_triggers", debt.pending_triggers)?;
        Ok(dict.into())
    }

    /// Feed observed system events into the passive observer of one namespace.
    ///
    /// `events` is a list of plain dicts:
    /// `{"kind": "app_opened", "timestamp": 1.7e9, "app_id": 7}`. The kind and
    /// field names are the `as_str` wire names, never the serde variant names,
    /// so a Rust rename cannot silently break a host.
    ///
    /// Validation is all-or-nothing: an unknown kind, an unknown field, a
    /// missing or non-finite timestamp, or a non-dict element raises
    /// `ValueError` naming the index, and nothing is written.
    ///
    /// A namespace this call would have to *create* beyond the store's
    /// `max_namespaces` raises `ObserverNamespaceLimit` and writes nothing —
    /// the batch is valid, the store is at capacity. No existing scope is
    /// evicted to make room. At the cap, write to a namespace that already
    /// exists: freeing a slot (engine `observer_reset_for`) or raising the
    /// ceiling is a Rust-side operation, and Python exposes neither.
    ///
    /// `namespace` defaults to `default`; a blank namespace means `default`, and
    /// surrounding whitespace is stripped.
    #[pyo3(signature = (events, namespace = "default"))]
    fn observe_batch(
        slf: &Bound<'_, Self>,
        events: &Bound<'_, PyAny>,
        namespace: &str,
    ) -> PyResult<u32> {
        let events = events_from_py(events)?;
        let namespace = scoped_namespace(namespace).to_string();
        Self::detached(slf, move |db| db.observe_batch_in(&namespace, events))
    }

    /// Read-only derived-support traversal (#88). Returns a list of dicts
    /// `{class, derived_id, support_total, support_surviving}` for every
    /// derived object resting on `rid`. No delete cascade or status change.
    fn derived_support(slf: &Bound<'_, Self>, rid: &str) -> PyResult<PyObject> {
        let py = slf.py();
        let rows = Self::detached(slf, |db| db.derived_support(rid))?;
        let out = PyList::empty(py);
        for row in rows {
            let d = PyDict::new(py);
            d.set_item("class", row.class.as_str())?;
            d.set_item("derived_id", row.derived_id)?;
            d.set_item("support_total", row.support_total)?;
            d.set_item("support_surviving", row.support_surviving)?;
            out.append(d)?;
        }
        Ok(out.into())
    }

    /// Start a new observer session in one namespace.
    ///
    /// Without this the Python surface could never set `session_start`, so
    /// `observer_summary` reported `session_duration_secs == 0.0` on every
    /// store — a field that looked measured and was always zero.
    ///
    /// **This creates a scope.** A session start persists a state document, so
    /// it registers the namespace and takes a slot; a namespace that names
    /// itself for the first time beyond `max_namespaces` raises
    /// `yantrikdb.ObserverNamespaceLimit` and writes nothing. `default` is
    /// never refused. Python has no `observer_reset` and no setter for
    /// `max_namespaces`, so a host at the cap can only continue in a namespace
    /// that already exists; freeing a slot or raising the ceiling is a
    /// Rust-side operation.
    #[pyo3(signature = (namespace = "default"))]
    fn observer_start_session(slf: &Bound<'_, Self>, namespace: &str) -> PyResult<()> {
        let namespace = scoped_namespace(namespace).to_string();
        Self::detached(slf, move |db| db.observer_start_session_for(&namespace))
    }

    /// The observer's state for one namespace as a dict.
    ///
    /// Every figure belongs to that namespace alone. `namespace` is echoed
    /// normalised, so a caller that passed `""` can see it landed in `default`.
    #[pyo3(signature = (namespace = "default"))]
    fn observer_summary(slf: &Bound<'_, Self>, namespace: &str) -> PyResult<PyObject> {
        let py = slf.py();
        let namespace = scoped_namespace(namespace).to_string();
        let requested = namespace.clone();
        let summary = Self::detached(slf, move |db| db.observer_summary_for(&requested))?;
        let dict = PyDict::new(py);
        dict.set_item("namespace", namespace)?;
        dict.set_item("total_events", summary.total_events)?;
        dict.set_item("buffer_size", summary.buffer_size)?;
        dict.set_item("total_dropped", summary.total_dropped)?;
        dict.set_item("current_rate", summary.current_rate)?;
        dict.set_item(
            "most_active_kind",
            summary.most_active_kind.map(|k| event_kind_name(&k)),
        )?;
        dict.set_item("session_duration_secs", summary.session_duration_secs)?;
        dict.set_item("pending_batch_count", summary.pending_batch_count)?;
        // `{kind: count}` — the counter stays an int. A tuple of
        // (name, str(count)) made a numeric value a string, the kind of shape a
        // host parses once and then has to coerce everywhere it uses it.
        let totals = PyDict::new(py);
        for (kind, n) in &summary.kind_totals {
            totals.set_item(event_kind_name(kind), *n)?;
        }
        dict.set_item("kind_totals", totals)?;
        Ok(dict.into())
    }

    /// Established autonomous beliefs in `namespace`, as a list of dicts.
    ///
    /// Deliberately **not** named `beliefs`: `engine/belief.rs` already owns
    /// that word for the CognitiveNode belief graph. This returns the other
    /// line — beliefs the flywheel derived from observation — with an
    /// unambiguous name, and each entry is a typed dict rather than a
    /// serialised struct, so the serde layout is not the wire contract.
    #[pyo3(signature = (namespace = "default"))]
    fn autonomous_beliefs(slf: &Bound<'_, Self>, namespace: &str) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        let namespace = scoped_namespace(namespace).to_string();
        let beliefs = Self::detached(slf, move |db| {
            db.get_established_autonomous_beliefs(&namespace)
        })?;
        beliefs
            .iter()
            .map(|b| autonomous_belief_to_dict(py, b))
            .collect()
    }

    /// Materialize the session-start digest (task 38) — narrative chain head,
    /// top live decisions, open conflicts, pending triggers, last maintenance.
    /// One call, host-injected at boot. Returns a JSON string.
    #[pyo3(signature = (
        narrative_namespace = None,
        max_decisions = 8,
        max_conflicts = 5,
        max_triggers = 5,
        snippet_chars = 240,
        namespace = None,
        include_superseded = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn session_digest(
        slf: &Bound<'_, Self>,
        narrative_namespace: Option<String>,
        max_decisions: usize,
        max_conflicts: usize,
        max_triggers: usize,
        snippet_chars: usize,
        namespace: Option<String>,
        include_superseded: bool,
    ) -> PyResult<String> {
        let cfg = yantrikdb_core::SessionDigestConfig {
            narrative_namespace,
            // v0.9.3: optional content scope — decisions + conflicts filtered
            // to this namespace so per-tenant digests never mix tenants.
            namespace,
            max_decisions,
            max_conflicts,
            max_triggers,
            snippet_chars,
            // v0.10 Item 1c: history packets re-admit superseded records,
            // stamped with current_status + superseded_by.
            include_superseded,
        };
        let digest = Self::detached(slf, |db| db.session_digest(&cfg))?;
        serde_json::to_string(&digest).map_err(|e| {
            // Never report "{}" for an operation that ran — the caller
            // cannot tell "ran, report lost" from "did nothing".
            pyo3::exceptions::PyRuntimeError::new_err(format!("result serialization failed: {e}"))
        })
    }

    /// v0.10 Item 1c (trace T10) — what changed since `since` (epoch
    /// seconds): records created and status transitions (supersessions)
    /// committed after that instant, optionally scoped to a namespace.
    /// Returns a JSON string with `new_records` and `status_transitions`.
    #[pyo3(signature = (since, namespace = None, snippet_chars = 240))]
    fn what_changed_since(
        slf: &Bound<'_, Self>,
        since: f64,
        namespace: Option<&str>,
        snippet_chars: usize,
    ) -> PyResult<String> {
        let changes = Self::detached(slf, |db| {
            db.what_changed_since(since, namespace, snippet_chars)
        })?;
        serde_json::to_string(&changes).map_err(|e| {
            // Never report "{}" for an operation that ran — the caller
            // cannot tell "ran, report lost" from "did nothing".
            pyo3::exceptions::PyRuntimeError::new_err(format!("result serialization failed: {e}"))
        })
    }

    /// End-of-session auto-capture (task 40): atomize an agent-provided
    /// session summary into provisional candidate memories. Returns new rids.
    #[pyo3(signature = (summary, namespace = "default", domain = "general"))]
    fn draft_memories_from_summary(
        slf: &Bound<'_, Self>,
        summary: &str,
        namespace: &str,
        domain: &str,
    ) -> PyResult<Vec<String>> {
        let py = slf.py();
        // An embedder the caller attached outranks the engine's own, as in
        // every other write (`embed_text`'s precedence). The engine cannot
        // hold a Python embedder, so its `draft_memories_from_summary` raised
        // "No embedder configured" on a store that had only one.
        //
        // The facts go through the engine's record_text route with the
        // caller's embedder: a fact past the known window gets its chunk
        // vectors as it is written, as on the engine path.
        //
        // Every fact is encoded before the call detaches, under one hold of
        // the GIL, and before the engine is taken (`planned`), so a call
        // encode() makes back into the store holds up no swap. Re-taking the
        // GIL inside the detached call for each fact waited about a switch
        // interval per fact whenever another thread was busy: 60 drafts
        // took 1,021 ms beside a CPU-bound thread against 164 ms alone
        // (#304 review 4). The detached call re-takes the GIL only for
        // texts it was not handed, the chunk windows of a long fact; it
        // marks its thread for those (`run_detached`).
        type Planned = Option<(std::collections::HashMap<String, Vec<f32>>, PyObject)>;
        let (db, planned) = Self::planned(slf, |e| -> PyResult<Planned> {
            let Some(emb) = e.embedder.as_ref() else {
                return Ok(None);
            };
            let facts = yantrikdb_core::YantrikDB::draft_facts_from_summary(summary);
            let mut vectors = std::collections::HashMap::with_capacity(facts.len());
            for fact in facts {
                let out = emb.call_method1(py, "encode", (fact.as_str(),))?;
                let vector = py_vector(py, &out)?;
                vectors.insert(fact, vector);
            }
            Ok(Some((vectors, emb.clone_ref(py))))
        })?;
        let Some((vectors, emb)) = planned else {
            return run_detached(py, db, |db| {
                db.draft_memories_from_summary(summary, namespace, domain)
            });
        };
        let embed_window = super::py_embed(&emb);
        run_detached(py, db, |db| {
            db.draft_memories_from_summary_embedded_by(summary, namespace, domain, |text: &str| {
                match vectors.get(text) {
                    Some(vector) => Ok(vector.clone()),
                    None => embed_window(text),
                }
            })
        })
    }

    /// Auto-relate co-occurring entities to raise graph density (task 44).
    /// Dry-run first. Returns a report dict.
    #[pyo3(signature = (dry_run = true, max_edges = 500))]
    fn auto_relate(slf: &Bound<'_, Self>, dry_run: bool, max_edges: usize) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.auto_relate(dry_run, max_edges))?;
        let dict = PyDict::new(py);
        dict.set_item("dry_run", report.dry_run)?;
        dict.set_item("pairs_considered", report.pairs_considered)?;
        dict.set_item("edges_upserted", report.edges_upserted)?;
        Ok(dict.into())
    }

    /// Append a raw conversation turn to the namespace's working-memory ring
    /// buffer, pruned to the last `max_turns` (v0.9.0). Verbatim, not embedded.
    /// Returns the turn id.
    #[pyo3(signature = (namespace, role, content, max_turns = 10))]
    fn record_turn(
        slf: &Bound<'_, Self>,
        namespace: &str,
        role: &str,
        content: &str,
        max_turns: usize,
    ) -> PyResult<i64> {
        Self::detached(slf, |db| {
            db.record_turn(namespace, role, content, max_turns)
        })
    }

    /// The last `limit` turns for a namespace, oldest-first (ready to prepend
    /// to a prompt as recent context).
    #[pyo3(signature = (namespace, limit = 10))]
    fn recent_turns(
        slf: &Bound<'_, Self>,
        namespace: &str,
        limit: usize,
    ) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        let turns = Self::detached(slf, |db| db.recent_turns(namespace, limit))?;
        turns
            .iter()
            .map(|t| {
                let d = PyDict::new(py);
                d.set_item("role", &t.role)?;
                d.set_item("content", &t.content)?;
                d.set_item("created_at", t.created_at)?;
                Ok(d.into())
            })
            .collect()
    }

    /// Clear a namespace's conversation buffer. Returns rows removed.
    fn clear_turns(slf: &Bound<'_, Self>, namespace: &str) -> PyResult<usize> {
        Self::detached(slf, |db| db.clear_turns(namespace))
    }

    /// Surface knowledge gaps — frequently-asked, poorly-answered queries the
    /// substrate should satisfy but can't (v0.9.0). Returns a list of
    /// {query, count, avg_top_score, avg_results, last_seen} dicts.
    ///
    /// v0.9.3: scoped — `namespace=<ns>` reads that namespace's demand;
    /// `namespace=None` reads the global bucket (recalls issued without a
    /// namespace filter). One call never mixes scopes. Always empty on
    /// encrypted databases (demand capture is disabled there).
    #[pyo3(signature = (min_count = 3, max_avg_top_score = 0.4, limit = 20, namespace = None))]
    fn knowledge_gaps(
        slf: &Bound<'_, Self>,
        min_count: u64,
        max_avg_top_score: f64,
        limit: usize,
        namespace: Option<&str>,
    ) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        let gaps = Self::detached(slf, |db| {
            db.knowledge_gaps(namespace, min_count, max_avg_top_score, limit)
        })?;
        gaps.iter()
            .map(|g| {
                let d = PyDict::new(py);
                d.set_item("query", &g.query)?;
                d.set_item("count", g.count)?;
                d.set_item("avg_top_score", g.avg_top_score)?;
                d.set_item("avg_results", g.avg_results)?;
                d.set_item("last_seen", g.last_seen)?;
                Ok(d.into())
            })
            .collect()
    }

    /// Create a task/chore in a namespace. Returns the new task id. (v0.9.0)
    #[pyo3(signature = (namespace, title, priority = "medium", parent_id = None))]
    fn task_add(
        slf: &Bound<'_, Self>,
        namespace: &str,
        title: &str,
        priority: &str,
        parent_id: Option<&str>,
    ) -> PyResult<String> {
        Self::detached(slf, |db| db.task_add(namespace, title, priority, parent_id))
    }

    /// Update a task's status and/or priority. Returns whether it existed.
    #[pyo3(signature = (id, status = None, priority = None))]
    fn task_update(
        slf: &Bound<'_, Self>,
        id: &str,
        status: Option<&str>,
        priority: Option<&str>,
    ) -> PyResult<bool> {
        Self::detached(slf, |db| db.task_update(id, status, priority))
    }

    /// List tasks in a namespace, optionally filtered by status, priority-ordered.
    #[pyo3(signature = (namespace, status = None))]
    fn task_list(
        slf: &Bound<'_, Self>,
        namespace: &str,
        status: Option<&str>,
    ) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        let tasks = Self::detached(slf, |db| db.task_list(namespace, status))?;
        tasks.iter().map(|t| task_to_dict(py, t)).collect()
    }

    /// Get one task by id, or None.
    fn task_get(slf: &Bound<'_, Self>, id: &str) -> PyResult<Option<PyObject>> {
        let py = slf.py();
        match Self::detached(slf, |db| db.task_get(id))? {
            Some(t) => Ok(Some(task_to_dict(py, &t)?)),
            None => Ok(None),
        }
    }

    /// Delete a task. Returns whether a row was removed.
    fn task_delete(slf: &Bound<'_, Self>, id: &str) -> PyResult<bool> {
        Self::detached(slf, |db| db.task_delete(id))
    }
}
