use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
type PyObject = pyo3::Py<pyo3::PyAny>;

use crate::py_types::*;

use super::{
    map_err, plan_embed, plan_windows, py_vector, query_plan, run_detached, EmbedPlan, PyReranker,
    PyYantrikDB,
};

/// 0.13 token diet (`snippets=True`): replace each long result's text
/// with its matched window (engine-computed `best_span`), with `…`
/// markers and a why_retrieved stamp carrying the original coordinates.
fn apply_snippets(results: &mut [yantrikdb_core::RecallResult]) {
    for r in results {
        if let Some((a, b)) = r.best_span {
            if a < b && b <= r.text.len() {
                let total = r.text.len();
                let head = if a > 0 { "…" } else { "" };
                let tail = if b < total { "…" } else { "" };
                let sliced = format!("{head}{}{tail}", &r.text[a..b]);
                r.why_retrieved
                    .push(format!("snippet {a}..{b} of {total} chars"));
                r.text = sliced;
            }
        }
    }
}

/// Adapter from a Python-side embedder to the engine's embedding closure
/// signature.
///
/// The engine can only reach its own embedder; a callable attached through
/// `set_embedder(obj)` lives here (issue #273). Its callers: the window probe
/// (`detect_embedder_window`) and the cluster writes that embed their text
/// on the caller's behalf (`summarize_cluster`, `record_synthesis`,
/// `consolidate_cluster`). The chunk backfill and `refresh_embeddings` embed
/// many texts per call and use [`py_embed_batch`] instead.
///
/// The closure runs inside a detached engine call (#271) and attaches to the
/// GIL only for each `encode()`, so the engine's own work between embeds
/// (SQLite reads and writes) runs with the GIL released. Every caller embeds
/// outside the engine's connection lock, so re-attaching here cannot wait on
/// the GIL while holding a lock another GIL-holding thread wants.
pub(crate) fn py_embed(
    emb: &PyObject,
) -> impl Fn(&str) -> std::result::Result<Vec<f32>, yantrikdb_core::YantrikDbError> + Send + Sync + '_
{
    move |text: &str| {
        Python::attach(|py| {
            let out = emb
                .call_method1(py, "encode", (text,))
                .map_err(|e| yantrikdb_core::YantrikDbError::Inference(e.to_string()))?;
            py_vector(py, &out)
                .map_err(|e| yantrikdb_core::YantrikDbError::Inference(e.to_string()))
        })
    }
}

/// [`py_embed`] for a batch: ONE attach to the GIL for all of `texts`.
///
/// With another Python thread busy, every attach waits about one switch
/// interval for the GIL, so attaching per window made a backfill of 660
/// windows take 1,242 ms instead of 186 ms. The engine hands over up to
/// 256 windows (whole records) per call; the same backfill now takes about
/// 185 ms beside a busy thread.
fn py_embed_batch(
    emb: &PyObject,
) -> impl Fn(&[&str]) -> std::result::Result<Vec<Vec<f32>>, yantrikdb_core::YantrikDbError> + Send + '_
{
    move |texts: &[&str]| {
        Python::attach(|py| {
            texts
                .iter()
                .map(|text| {
                    let out = emb
                        .call_method1(py, "encode", (*text,))
                        .map_err(|e| yantrikdb_core::YantrikDbError::Inference(e.to_string()))?;
                    py_vector(py, &out)
                        .map_err(|e| yantrikdb_core::YantrikDbError::Inference(e.to_string()))
                })
                .collect()
        })
    }
}

#[pymethods]
impl PyYantrikDB {
    /// `idempotency_key` (v0.10, 4a.6c): dedups caller retries durably. Same
    /// key + same payload returns the ORIGINAL rid with nothing re-written;
    /// same key + different payload raises an idempotency-conflict error. The
    /// trailing kwarg default keeps every existing Python caller unchanged.
    ///
    /// `created_at` (0.14): caller-supplied event time in epoch seconds, for
    /// historical import — a bulk-loaded corpus keeps its real timeline, so
    /// decay/recency, `time_window`, and `recall_as_of` are meaningful instead
    /// of collapsing onto the ingest wall-clock. `None` stamps now(), the
    /// prior behavior byte-for-byte. Lands in created_at, updated_at, AND
    /// last_access (decay runs from the event, not the import), and joins the
    /// idempotency digest — a re-dated retry is a different write.
    #[pyo3(signature = (text, memory_type="episodic", importance=0.5, valence=0.0, half_life=604800.0, metadata=None, embedding=None, namespace="default", certainty=0.8, domain="general", source="user", emotional_state=None, idempotency_key=None, created_at=None))]
    #[allow(clippy::too_many_arguments)]
    fn record(
        slf: &Bound<'_, Self>,
        text: &str,
        memory_type: &str,
        importance: f64,
        valence: f64,
        half_life: f64,
        metadata: Option<&Bound<'_, PyDict>>,
        embedding: Option<Vec<f32>>,
        namespace: &str,
        certainty: f64,
        domain: &str,
        source: &str,
        emotional_state: Option<&str>,
        idempotency_key: Option<&str>,
        created_at: Option<f64>,
    ) -> PyResult<String> {
        // One snapshot decides the routing and supplies the vector (see
        // `PyYantrikDB::planned`): the snapshot is taken under a short
        // borrow, `encode()` runs with nothing of the store held, and the
        // plan is remade if `set_embedder()` replaced the Python embedder
        // while it ran. Before, record() took `&self`, so it held the
        // wrapper's borrow, and the GIL, for the whole call: across
        // `encode()`, where a `set_embedder()` or `close()` from another
        // thread was refused with "Already borrowed" for as long as
        // `encode()` took, and across the engine write, where since #303
        // it could wait out another connection's write lock with every
        // other Python thread stalled.
        let py = slf.py();
        let text = text.to_owned();
        let memory_type = memory_type.to_owned();
        let namespace = namespace.to_owned();
        let domain = domain.to_owned();
        let source = source.to_owned();
        let emotional_state = emotional_state.map(str::to_owned);
        let idempotency_key = idempotency_key.map(str::to_owned);

        let meta = match metadata {
            Some(d) => py_to_json(&d.as_any())?,
            None => serde_json::json!({}),
        };

        // 4a.6d: routing decides the digest variant. An EXPLICIT embedding is
        // part of the payload (record()'s API-byte identity — different vectors
        // are different writes). No embedding + an ENGINE embedder routes
        // through record_text_with_idempotency, whose digest EXCLUDES the
        // generated vector — embedder drift across retries can never fake a
        // conflict. This lifts the 4a.6c interim guard. The one remaining
        // refusal: a key with a PYTHON-object fallback embedder (wrapper-side
        // vector generation the engine cannot reproduce — same drift hazard the
        // guard existed for, still real on that path only).
        enum Prepared {
            With {
                emb: Vec<f32>,
                key: Option<String>,
            },
            Text {
                key: Option<String>,
            },
            /// A Python-embedder vector plus the text's window vectors, laid
            /// out under `window` (#276).
            Windowed {
                emb: Vec<f32>,
                chunks: Vec<(usize, Vec<f32>)>,
                window: usize,
            },
        }
        let (db, prepared) = Self::planned(slf, |snapshot| {
            // An explicit embedding outranks every embedder: it is the
            // payload, not a routing choice.
            if let Some(emb) = &embedding {
                return Ok(Prepared::With {
                    emb: emb.clone(),
                    key: idempotency_key.clone(),
                });
            }
            // Only let the engine embed when the caller attached nothing of
            // their own — an explicit Python embedder outranks a default the
            // engine resolved for this dimension (#84).
            if snapshot.embedder.is_none() && snapshot.native {
                return Ok(Prepared::Text {
                    key: idempotency_key.clone(),
                });
            }
            if idempotency_key.is_some() {
                return Err(PyValueError::new_err(
                    "idempotency_key with a Python-side fallback embedder is \
                     not supported: the wrapper generates the vector outside \
                     the engine, so a drift across retries would fake a \
                     conflict. Pass an explicit `embedding`, or attach an \
                     engine embedder (bundled/named).",
                ));
            }
            let emb = match plan_embed(py, snapshot, &text)? {
                EmbedPlan::Ready(emb) => emb,
                // Unreachable today (the engine-embedder snapshot returned
                // above); kept so the match stays total if plan_embed's
                // routing grows a native arm for this snapshot shape.
                EmbedPlan::Native(_) => return Ok(Prepared::Text { key: None }),
            };
            // Windows (#276): see `plan_windows`.
            Ok(match plan_windows(py, snapshot, &text)? {
                Some((chunks, window)) => Prepared::Windowed {
                    emb,
                    chunks,
                    window,
                },
                None => Prepared::With { emb, key: None },
            })
        })?;

        // Release the GIL for the engine call (#271): since #303 a write
        // waits out another connection's write lock instead of failing at
        // once, so a record() that waited with the GIL held would stall
        // every other Python thread for up to busy_timeout. On every path
        // the engine call itself runs detached with owned arguments; the
        // Python-embedder path embedded above, before the detach.
        run_detached(py, db, move |db| match prepared {
            Prepared::With { emb, key } => db.record_with_idempotency(
                &text,
                &memory_type,
                importance,
                valence,
                half_life,
                &meta,
                &emb,
                &namespace,
                certainty,
                &domain,
                &source,
                emotional_state.as_deref(),
                key.as_deref(),
                created_at,
            ),
            Prepared::Windowed {
                emb,
                chunks,
                window,
            } => db.record_with_idempotency_and_chunks(
                &text,
                &memory_type,
                importance,
                valence,
                half_life,
                &meta,
                &emb,
                &namespace,
                certainty,
                &domain,
                &source,
                emotional_state.as_deref(),
                None,
                created_at,
                &chunks,
                window,
            ),
            Prepared::Text { key } => db.record_text_with_idempotency(
                &text,
                &memory_type,
                importance,
                valence,
                half_life,
                &meta,
                &namespace,
                certainty,
                &domain,
                &source,
                emotional_state.as_deref(),
                key.as_deref(),
                created_at,
            ),
        })
    }

    // expand_entities defaults to FALSE as of 2026-08-05: measured on a
    // 4,297-record production corpus with a paraphrase-labeled set,
    // graph expansion on-by-default cost 0.24 MRR (0.504 → 0.264) —
    // entity-linked noise sharing an entity name outranks genuinely
    // similar records. Neutral even on the synthetic connected corpus.
    // Opt in per-call for curated, dense entity graphs.
    #[pyo3(signature = (query=None, query_embedding=None, top_k=10, time_window=None, memory_type=None, include_consolidated=false, expand_entities=false, skip_reinforce=false, namespace=None, domain=None, source=None, certainty_min=None, order=None, include_superseded=false, snippets=false, min_score_ratio=None, event_after=None, event_before=None, rerank=false))]
    #[allow(clippy::too_many_arguments)]
    fn recall(
        slf: &Bound<'_, Self>,
        query: Option<&str>,
        query_embedding: Option<Vec<f32>>,
        top_k: usize,
        time_window: Option<(f64, f64)>,
        memory_type: Option<&str>,
        include_consolidated: bool,
        expand_entities: bool,
        skip_reinforce: bool,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
        // Issue #46: confidence first-class on recall. `certainty_min`
        // filters candidates whose `certainty < min`. `order` re-sorts
        // the final top_k: "relevance" (default) | "certainty" | "recency" |
        // "first_mention" (ascending; "chronological" is an alias).
        certainty_min: Option<f64>,
        order: Option<&str>,
        // v0.10 Item 1: re-admit superseded records (stamped with
        // current_status="superseded" + superseded_by) for history /
        // archaeology queries. No-op on legacy-policy databases.
        include_superseded: bool,
        // 0.13 token diet. `snippets=True` replaces each long result's
        // text with its matched window (engine-computed `best_span`),
        // with `…` markers and a why_retrieved stamp carrying the
        // original coordinates. `min_score_ratio=r` drops trailing
        // results scoring below `r * top_score` — top_k becomes a
        // ceiling, not a quota, so agents stop paying for
        // below-the-cliff noise. Both default OFF (byte-identical
        // behavior for existing callers).
        snippets: bool,
        min_score_ratio: Option<f64>,
        // #149 phase 2: valid-time bounds (epoch seconds). FILTER-FIRST —
        // the window defines the eligible universe before ranking/top_k;
        // NULL event-time rows are excluded when either bound is set;
        // interval overlap is inclusive; after > before raises ValueError.
        event_after: Option<f64>,
        event_before: Option<f64>,
        // Opt-in rerank stage: the attached reranker (`set_reranker`)
        // reorders the engine's candidate pool. Needs `query` text; cannot
        // combine with `min_score_ratio` (the reranked order is not score
        // order, so a score floor would cut arbitrary results). Each result
        // gains `rerank_score` and `pre_rerank_rank`.
        rerank: bool,
    ) -> PyResult<Vec<PyObject>> {
        if rerank {
            return Self::recall_reranked_py(
                slf,
                query,
                query_embedding,
                top_k,
                time_window,
                memory_type,
                include_consolidated,
                expand_entities,
                skip_reinforce,
                namespace,
                domain,
                source,
                certainty_min,
                order,
                include_superseded,
                snippets,
                min_score_ratio,
                event_after,
                event_before,
            );
        }
        // An owned engine handle, so the detached closure borrows nothing of
        // `self`. `Arc<YantrikDB>` is Send + Sync; the `&str` arguments are
        // Rust strings PyO3 has already extracted, valid for the whole call;
        // the numeric arguments are Copy. That is what `Ungil` requires.
        let py = slf.py();
        // Neither a borrow of `slf` nor the engine is held across the Python
        // embedder's `encode()`, nor a borrow across the detached call; see
        // `planned` for why that matters.
        let (db, plan) = Self::planned(slf, |e| {
            query_plan(
                py,
                e,
                query_embedding.clone(),
                query,
                "Must provide either query or query_embedding",
            )
        })?;

        // Release the GIL for the engine call (#271). Measured on a 23k-record
        // store: recall() took 274 ms wall and held the GIL for 267 ms of it —
        // the vector search is CPU-bound Rust, and nothing else in the host
        // runs while it does. `detach` is PyO3 0.28's name for what older docs
        // call `allow_threads`. A Python embedder ran above (a Python call is
        // illegal inside the closure); the engine's own embedder runs inside
        // it, with the search it feeds.
        let mut results = py
            .detach(move || {
                let emb = plan.into_vector(&db)?;
                db.recall(
                    &emb,
                    top_k,
                    time_window,
                    memory_type,
                    include_consolidated,
                    expand_entities,
                    query,
                    skip_reinforce,
                    namespace,
                    domain,
                    source,
                    certainty_min,
                    order,
                    include_superseded,
                    event_after,
                    event_before,
                )
            })
            .map_err(map_err)?;

        if let Some(ratio) = min_score_ratio {
            if !(0.0..=1.0).contains(&ratio) {
                return Err(PyValueError::new_err(
                    "min_score_ratio must be in [0.0, 1.0]",
                ));
            }
            if !results.is_empty() {
                // Cut against the MAX score, not results[0] —
                // Non-relevance order modes re-sort the list. The
                // max-scoring result passes its own floor whenever
                // scores are non-negative (the practical case); if the
                // floor would somehow orphan everything, trim nothing.
                //
                // The floor is set by rows WITHOUT the selective-match tag
                // (engine/selective.rs). The tag marks only rows whose score
                // the rule raised; such a score can sit above anything the
                // composite gives the rest, so letting it set the floor
                // would trim rows the rule never touched. An AND row the
                // rule left unchanged is untagged and counts as usual. A
                // result made only of tagged rows is not trimmed. With the
                // rule off no row carries the tag and this is the
                // historical floor.
                let tagged = |r: &yantrikdb_core::RecallResult| {
                    r.why_retrieved.iter().any(|w| w == "selective_and_match")
                };
                if results.iter().any(|r| !tagged(r)) {
                    let max_score = results
                        .iter()
                        .filter(|r| !tagged(r))
                        .map(|r| r.score)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let floor = max_score * ratio;
                    if results.iter().any(|r| r.score >= floor) {
                        results.retain(|r| r.score >= floor);
                    }
                }
            }
        }

        if snippets {
            apply_snippets(&mut results);
        }

        results
            .iter()
            .map(|r| recall_result_to_dict(py, r))
            .collect()
    }

    /// Empirically detect the attached embedder's input window, in
    /// characters. Returns None if no truncation was found.
    ///
    /// Text longer than this is stored intact but embedded only from
    /// its head, so its tail cannot be retrieved. Run once after
    /// attaching an embedder; `stats()` then reports the window and a
    /// count of writes that exceeded it.
    fn detect_embedder_window(slf: &Bound<'_, Self>) -> PyResult<Option<usize>> {
        let py = slf.py();
        let (db, embedder) = Self::engine_and_embedder(slf)?;
        // A caller-attached Python embedder outranks the engine's own — the
        // same precedence `embed_text()` applies. The core probe can only
        // reach the engine's embedder, so supply the embedding from here
        // (issue #273). Without this, a store with a Python embedder either
        // raised "No embedder configured" while `has_embedder()` was true, or
        // silently reported the *native* embedder's window.
        let embedder = embedder.as_ref();
        let (window, persisted, has_identity) = run_detached(py, db, move |db| {
            let window = match embedder {
                Some(emb) => db.detect_embedder_window_with(py_embed(emb))?,
                None => db.detect_embedder_window()?,
            };
            // #317: a window that was not persisted lives in this process
            // only. Say so — silence here is how chunking "deactivates".
            Ok((
                window,
                db.embedder_window_persisted(),
                db.has_window_identity(),
            ))
        })?;
        if !persisted {
            // Two different causes, two different directions for the reader
            // (review on #410): an embedder that declares no identity needs
            // to set `fingerprint`/`digest`; an embedder whose identity IS
            // declared but whose metadata write failed must not be told to
            // set an attribute it already has.
            let message = if has_identity {
                "the detected embedder window was NOT persisted: the attached embedder \
                 has an identity, but the store could not write the window metadata \
                 (`meta`), so the window is in-process only and the next open has to \
                 re-probe. Check that the store is writable and not read-only."
            } else {
                "the detected embedder window was NOT persisted: the attached embedder \
                 declares no `fingerprint` or `digest` attribute, so the window is in-process \
                 only and the next open has to re-probe. Set a stable `fingerprint` (or \
                 `digest`) string attribute on the embedder object to persist it."
            };
            PyErr::warn(
                py,
                &py.get_type::<pyo3::exceptions::PyUserWarning>(),
                &std::ffi::CString::new(message)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
                0,
            )?;
        }
        Ok(window)
    }

    /// Backfill chunk (window) vectors for records written before the
    /// embedder window was known — the deployment step for an existing
    /// corpus: `detect_embedder_window()` once, then this once.
    ///
    /// Every active hot record whose text overflows the window and has
    /// no chunk vectors yet gets them (embedded window-by-window,
    /// committed per record, live after one index rebuild at the end).
    /// Idempotent — an interrupted run continues where it stopped.
    /// Returns `(records_chunked, chunk_vectors_written)`.
    fn rechunk_long_records(slf: &Bound<'_, Self>) -> PyResult<(usize, usize)> {
        let (db, embedder) = Self::engine_and_embedder(slf)?;
        // Same precedence as the probe: the caller's embedder embeds the
        // windows, not the engine's (issue #273). Without this the backfill
        // raised NoEmbedder on a store whose only embedder is Python-side.
        let embedder = embedder.as_ref();
        run_detached(slf.py(), db, move |db| match embedder {
            Some(emb) => db.rechunk_long_records_with_batch(py_embed_batch(emb)),
            None => db.rechunk_long_records(),
        })
    }

    /// Bitemporal recall — what did this database believe at `as_of`
    /// (epoch seconds)? Records created later are excluded, supersede
    /// edges created later do not suppress, and corrected records roll
    /// back to their as-of state via the revision ledger. Ranking is
    /// present-day (see the module docs on `recall_as_of` in core).
    /// Positive infinity means now. NaN and negative infinity raise ValueError.
    #[pyo3(signature = (as_of, query=None, query_embedding=None, top_k=10, namespace=None, memory_type=None))]
    fn recall_as_of(
        slf: &Bound<'_, Self>,
        as_of: f64,
        query: Option<&str>,
        query_embedding: Option<Vec<f32>>,
        top_k: usize,
        namespace: Option<&str>,
        memory_type: Option<&str>,
    ) -> PyResult<Vec<PyObject>> {
        if as_of.is_nan() || as_of == f64::NEG_INFINITY {
            return Err(PyValueError::new_err(
                "as_of requires a finite timestamp or positive infinity",
            ));
        }
        let py = slf.py();
        let (db, plan) = Self::planned(slf, |e| {
            query_plan(
                py,
                e,
                query_embedding.clone(),
                query,
                "Must provide either query or query_embedding",
            )
        })?;
        let results = run_detached(py, db, move |db| {
            let emb = plan.into_vector(db)?;
            db.recall_as_of(&emb, top_k, as_of, namespace, memory_type)
        })?;

        results
            .iter()
            .map(|r| recall_result_to_dict(py, r))
            .collect()
    }

    /// **v0.7.4** — record a memory, auto-embedding via the engine's
    /// configured embedder.
    ///
    /// Mirrors `YantrikDB::record_text` on the Rust side. The text is
    /// embedded using whatever Rust-native embedder is attached (bundled
    /// or downloaded via `set_embedder_named`); raises `RuntimeError` if
    /// no embedder is configured. For Python-callable embedders (passed
    /// at construction), prefer `record(text=..., embedding=None)` which
    /// also dispatches via `embed_text()`.
    ///
    /// Identical semantics to `record(text=..., embedding=None)` when an
    /// embedder is attached; provided as an explicit surface that mirrors
    /// the engine's `record_text` for users coming from the Rust API.
    #[pyo3(signature = (text, memory_type="episodic", importance=0.5, valence=0.0, half_life=604800.0, metadata=None, namespace="default", certainty=0.8, domain="general", source="user", emotional_state=None, created_at=None))]
    #[allow(clippy::too_many_arguments)]
    fn record_text(
        slf: &Bound<'_, Self>,
        text: &str,
        memory_type: &str,
        importance: f64,
        valence: f64,
        half_life: f64,
        metadata: Option<&Bound<'_, PyDict>>,
        namespace: &str,
        certainty: f64,
        domain: &str,
        source: &str,
        emotional_state: Option<&str>,
        created_at: Option<f64>,
    ) -> PyResult<String> {
        let py = slf.py();
        // A Python embedder's vector comes with the text's window vectors
        // (#276, see `plan_windows`); the engine's own embedder chunks inside
        // record_text itself.
        let (db, (plan, windows)) = Self::planned(slf, |e| {
            let plan = plan_embed(py, e, text)?;
            let windows = match plan {
                EmbedPlan::Ready(_) => plan_windows(py, e, text)?,
                EmbedPlan::Native(_) => None,
            };
            Ok((plan, windows))
        })?;

        let meta = match metadata {
            Some(d) => py_to_json(&d.as_any())?,
            None => serde_json::json!({}),
        };

        // Both arms unkeyed, so each is byte-for-byte its plain variant; the
        // idempotency surfaces are used because they carry `created_at` (see
        // record()'s docstring for the historical-import contract).
        run_detached(py, db, move |db| match plan {
            // The caller's Python embedder produced the vector and windows.
            EmbedPlan::Ready(emb) => {
                let (chunks, window) = windows.unwrap_or_default();
                db.record_with_idempotency_and_chunks(
                    text,
                    memory_type,
                    importance,
                    valence,
                    half_life,
                    &meta,
                    &emb,
                    namespace,
                    certainty,
                    domain,
                    source,
                    emotional_state,
                    None,
                    created_at,
                    &chunks,
                    window,
                )
            }
            // The engine's embedder: let the engine embed, as record() does.
            // Its record_text path snapshots the search generation, embeds,
            // and retries if a re-embed cutover lands mid-embed; embedding
            // here and handing over the vector skipped that revalidation.
            EmbedPlan::Native(_) => db.record_text_with_idempotency(
                text,
                memory_type,
                importance,
                valence,
                half_life,
                &meta,
                namespace,
                certainty,
                domain,
                source,
                emotional_state,
                None,
                created_at,
            ),
        })
    }

    /// **v0.7.4 / v0.7.7-extended** — recall memories by text query,
    /// auto-embedding via the engine's configured embedder.
    ///
    /// Mirrors `YantrikDB::recall_text` / `YantrikDB::recall_text_filtered`
    /// on the Rust side: same defaults for unfiltered calls (no time
    /// window, no memory_type filter, expand_entities=true,
    /// skip_reinforce=false). v0.7.7 added keyword-only `namespace` /
    /// `domain` / `source` filters so consumers can isolate retrieval
    /// to a specific subspace without reaching for the full `recall()`
    /// surface.
    ///
    /// **Skill-search use case (v0.3.0+ plugin pattern).** YantrikDB
    /// stores skills by convention as records in
    /// `namespace="skill_substrate"` with
    /// `metadata.record_type="skill"`. To search only skills:
    ///
    /// ```python
    /// hits = db.recall_text(
    ///     "how to handle JSON parsing edge cases",
    ///     top_k=5,
    ///     namespace="skill_substrate",
    /// )
    /// ```
    ///
    /// For richer filtering (memory_type, time window,
    /// include_consolidated, etc.) continue to use `recall(query=...)`
    /// which exposes the full engine surface. This method's namespace +
    /// domain + source kwargs cover the subspace-isolation case
    /// specifically.
    ///
    /// **Surface design.** All three filter args are keyword-only
    /// (after the `*`). Adding them as positionals would have shifted
    /// `top_k`'s meaning for callers passing it positionally — this
    /// keeps `recall_text(query, 5)` working unchanged. Coordinated
    /// with yantrikdb-hermes-agent v0.3.0 (swarm msg 8994b0a1) on the
    /// "pyo3 surfaces should be Pythonic, not transcriptions of the
    /// Rust signature" principle.
    /// v0.13.1 additions, co-iteration wheel 2:
    /// - `skip_reinforce` (the API gap hermes filed): a gate or probe
    ///   should observe the store, not mutate `access_count` — without
    ///   this flag, repeated identical queries see a database mutated by
    ///   their own predecessors.
    /// - `explain=True` returns `{"results": [...], "explain": {...}}`
    ///   where explain carries the candidate pool (post-boost/
    ///   post-reserve, pre-MMR-truncation — the set that ENTERS final
    ///   selection), per-row lane-admission sets and stable rids,
    ///   per-lane ran/never-ran provenance, and the bm25 degeneracy
    ///   ratio. NOTE: this binding passes `expand_entities=true` (its
    ///   long-standing behavior) while the Rust-side `recall_text`
    ///   passes `false` — a known transport divergence, deliberately
    ///   NOT changed on an instrumentation wheel; the explain lanes
    ///   report makes it visible instead of silent.
    #[pyo3(signature = (query, top_k=10, *, namespace=None, domain=None, source=None, skip_reinforce=false, explain=false))]
    #[allow(clippy::too_many_arguments)]
    fn recall_text(
        slf: &Bound<'_, Self>,
        query: &str,
        top_k: usize,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
        skip_reinforce: bool,
        explain: bool,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let (db, plan) = Self::planned(slf, |e| plan_embed(py, e, query))?;

        // Dispatch via recall() directly so we can pass all three filter
        // args in one call. Engine's recall_text_filtered only takes
        // domain + source (no namespace) and recall_text takes none —
        // recall() is the one with all three positional. Same defaults
        // as recall_text on the Rust side EXCEPT expand_entities (see
        // the transport-divergence note above).
        if explain {
            let (results, report) = run_detached(py, db, move |db| {
                let emb = plan.into_vector(db)?;
                db.recall_explained(
                    &emb,
                    top_k,
                    None,  // time_window
                    None,  // memory_type
                    false, // include_consolidated
                    false, // expand_entities — aligned with the engine default 2026-08-15:
                    // graph expansion measured −0.24 MRR on the production
                    // corpus, the engine and recall() default false, and
                    // these surfaces were a silent per-entry-point quality
                    // fork (the "transport divergence" note documented the
                    // fork instead of closing it).
                    Some(query),
                    skip_reinforce,
                    namespace,
                    domain,
                    source,
                    None,  // certainty_min (#46)
                    None,  // order (#46) — relevance default
                    false, // include_superseded (v0.10 Item 1)
                    None,  // event_after (#149)
                    None,  // event_before (#149)
                )
            })?;
            let out = pyo3::types::PyDict::new(py);
            let results_py: Vec<PyObject> = results
                .iter()
                .map(|r| recall_result_to_dict(py, r))
                .collect::<PyResult<_>>()?;
            out.set_item("results", results_py)?;
            let report_json = serde_json::to_value(&report).map_err(|e| {
                PyRuntimeError::new_err(format!("explain serialization failed: {e}"))
            })?;
            out.set_item("explain", crate::py_types::json_to_py(py, &report_json)?)?;
            return Ok(out.into());
        }

        let results = run_detached(py, db, move |db| {
            let emb = plan.into_vector(db)?;
            db.recall(
                &emb,
                top_k,
                None,  // time_window
                None,  // memory_type
                false, // include_consolidated
                false, // expand_entities — aligned with the engine default 2026-08-15:
                // graph expansion measured −0.24 MRR on the production
                // corpus, the engine and recall() default false, and
                // these surfaces were a silent per-entry-point quality
                // fork (the "transport divergence" note documented the
                // fork instead of closing it).
                Some(query),
                skip_reinforce,
                namespace,
                domain,
                source,
                None,  // certainty_min (#46)
                None,  // order (#46) — relevance default
                false, // include_superseded (v0.10 Item 1) — policy default
                None,  // event_after (#149)
                None,  // event_before (#149)
            )
        })?;

        let list: Vec<PyObject> = results
            .iter()
            .map(|r| recall_result_to_dict(py, r))
            .collect::<PyResult<_>>()?;
        Ok(pyo3::types::PyList::new(py, list)?.into())
    }

    /// Recall with response including confidence scoring and refinement hints.
    #[pyo3(signature = (query=None, query_embedding=None, top_k=10, time_window=None, memory_type=None, include_consolidated=false, expand_entities=false, skip_reinforce=false, namespace=None, domain=None, source=None, include_superseded=false, rerank=false))]
    #[allow(clippy::too_many_arguments)]
    fn recall_with_response(
        slf: &Bound<'_, Self>,
        query: Option<&str>,
        query_embedding: Option<Vec<f32>>,
        top_k: usize,
        time_window: Option<(f64, f64)>,
        memory_type: Option<&str>,
        include_consolidated: bool,
        expand_entities: bool,
        skip_reinforce: bool,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
        // #109: the Python default is `false`, so the surface is additive.
        include_superseded: bool,
        // Opt-in rerank stage (see `recall`). The response gains a `rerank`
        // report, and each result `rerank_score` and `pre_rerank_rank`.
        rerank: bool,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        if rerank {
            let Some(query_text) = query else {
                return Err(PyValueError::new_err(
                    "rerank=True needs query text: the reranker reads it",
                ));
            };
            let reranker = slf.try_borrow()?.reranker.clone().ok_or_else(|| {
                PyValueError::new_err("rerank=True but no reranker is attached (set_reranker)")
            })?;
            let (db, plan) = Self::planned(slf, |e| {
                query_plan(
                    py,
                    e,
                    query_embedding.clone(),
                    query,
                    "Must provide either query or query_embedding",
                )
            })?;
            // Borrowed into the closure, as in `recall` (see there).
            let reranker: &PyReranker = &reranker;
            let response = run_detached(py, db, move |db| {
                let emb = plan.into_vector(db)?;
                db.recall_with_response_reranked(
                    &emb,
                    top_k,
                    time_window,
                    memory_type,
                    include_consolidated,
                    expand_entities,
                    query_text,
                    skip_reinforce,
                    namespace,
                    domain,
                    source,
                    include_superseded,
                    Some(reranker),
                )
            })?;
            return recall_response_to_dict(py, &response);
        }
        let (db, plan) = Self::planned(slf, |e| {
            query_plan(
                py,
                e,
                query_embedding.clone(),
                query,
                "Must provide either query or query_embedding",
            )
        })?;
        let response = run_detached(py, db, move |db| {
            let emb = plan.into_vector(db)?;
            db.recall_with_response(
                &emb,
                top_k,
                time_window,
                memory_type,
                include_consolidated,
                expand_entities,
                query,
                skip_reinforce,
                namespace,
                domain,
                source,
                include_superseded,
            )
        })?;

        recall_response_to_dict(py, &response)
    }

    /// Refine a previous recall using a follow-up query.
    #[pyo3(signature = (original_query_embedding, refinement_text=None, refinement_embedding=None, original_rids=vec![], top_k=10, namespace=None, domain=None, source=None))]
    fn recall_refine(
        slf: &Bound<'_, Self>,
        original_query_embedding: Vec<f32>,
        refinement_text: Option<&str>,
        refinement_embedding: Option<Vec<f32>>,
        original_rids: Vec<String>,
        top_k: usize,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let (db, plan) = Self::planned(slf, |e| {
            query_plan(
                py,
                e,
                refinement_embedding.clone(),
                refinement_text,
                "Must provide either refinement_text or refinement_embedding",
            )
        })?;
        let response = run_detached(py, db, move |db| {
            let ref_emb = plan.into_vector(db)?;
            db.recall_refine(
                &original_query_embedding,
                &ref_emb,
                &original_rids,
                top_k,
                namespace,
                domain,
                source,
            )
        })?;

        recall_response_to_dict(py, &response)
    }

    /// Query builder API: composable recall with keyword arguments.
    ///
    /// ```python
    /// results = db.query(
    ///     embedding=emb,
    ///     top_k=10,
    ///     memory_type="episodic",
    ///     namespace="work",
    /// )
    /// ```
    #[pyo3(signature = (
        query=None, embedding=None, top_k=10, memory_type=None, namespace=None,
        time_window=None, expand_entities=false, include_consolidated=false,
        skip_reinforce=false, domain=None, source=None
    ))]
    fn query(
        slf: &Bound<'_, Self>,
        query: Option<&str>,
        embedding: Option<Vec<f32>>,
        top_k: usize,
        memory_type: Option<&str>,
        namespace: Option<&str>,
        time_window: Option<(f64, f64)>,
        expand_entities: bool,
        include_consolidated: bool,
        skip_reinforce: bool,
        domain: Option<&str>,
        source: Option<&str>,
    ) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        let (db, plan) = Self::planned(slf, |e| {
            query_plan(
                py,
                e,
                embedding.clone(),
                query,
                "Must provide either query or embedding",
            )
        })?;
        let results = run_detached(py, db, move |db| {
            let emb = plan.into_vector(db)?;
            let mut q = yantrikdb_core::RecallQuery::new(emb).top_k(top_k);
            if let Some(mt) = memory_type {
                q = q.memory_type(mt);
            }
            if let Some(ns) = namespace {
                q = q.namespace(ns);
            }
            if let Some(tw) = time_window {
                q = q.time_window(tw.0, tw.1);
            }
            if expand_entities {
                q = q.expand_entities(query.unwrap_or(""));
            }
            if include_consolidated {
                q = q.include_consolidated();
            }
            if skip_reinforce {
                q = q.skip_reinforce();
            }
            if let Some(d) = domain {
                q = q.domain(d);
            }
            if let Some(s) = source {
                q = q.source(s);
            }
            db.query(q)
        })?;
        results
            .iter()
            .map(|r| recall_result_to_dict(py, r))
            .collect()
    }

    fn get(slf: &Bound<'_, Self>, rid: &str) -> PyResult<Option<PyObject>> {
        let py = slf.py();
        match Self::detached(slf, |db| db.get(rid))? {
            Some(mem) => Ok(Some(memory_to_dict(py, &mem)?)),
            None => Ok(None),
        }
    }

    /// Forget a memory for good. Returns True when it was live and is now
    /// tombstoned, False when the rid is missing or already tombstoned.
    ///
    /// Its content is erased, here and on other stores as they sync: text,
    /// metadata, vector, revisions and what was extracted from it. This cannot
    /// be undone. Forgetting a consolidated summary also forgets the memories
    /// behind it. Forgetting one of those erases the summary, which may repeat
    /// it, and brings the others back to recall. A summary you have corrected
    /// goes too: record a correction worth keeping as a memory of its own.
    /// `erase=False` only takes the memory out of recall and keeps the text;
    /// forgetting it again without it erases it.
    #[pyo3(signature = (rid, *, erase=true))]
    fn forget(slf: &Bound<'_, Self>, rid: &str, erase: bool) -> PyResult<bool> {
        Self::detached(slf, |db| match erase {
            true => db.forget(rid),
            false => db.forget_keep_text(rid, None),
        })
    }

    /// Rewrite the store file so that nothing deleted before is left in its
    /// free space. Only a store from before 0.31 needs it, once, and does it by
    /// itself when first opened unless YANTRIKDB_DEFER_ERASE_SCRUB=1. Needs as
    /// much free disk space again as the file.
    fn scrub_erased(slf: &Bound<'_, Self>) -> PyResult<()> {
        Self::detached(slf, |db| db.scrub_erased())
    }

    /// Forget a memory, recording the reason on the tombstone.
    ///
    /// Returns True when the memory was live and is now tombstoned;
    /// False when the rid is missing or already tombstoned. The reason
    /// is stored, trimmed, in `memories.tombstone_reason`, and the
    /// first recorded reason wins: a later forget never rewrites it.
    /// A blank (empty or whitespace-only) reason raises RuntimeError
    /// and leaves the record active. `reason` is a required `str`;
    /// None is not accepted — to forget without recording a reason,
    /// use `forget`.
    ///
    /// The content is erased as `forget` does, and `erase=False` means the
    /// same. The reason stays, so it should not repeat the content.
    #[pyo3(signature = (rid, reason, *, erase=true))]
    fn forget_with_reason(
        slf: &Bound<'_, Self>,
        rid: &str,
        reason: &str,
        erase: bool,
    ) -> PyResult<bool> {
        Self::detached(slf, |db| match erase {
            true => db.forget_with_reason(rid, Some(reason)),
            false => db.forget_keep_text(rid, Some(reason)),
        })
    }

    /// Fetch one memory by rid, or None.
    ///
    /// The binding had no rid point-read: `list_memories` pages and
    /// `recall` is semantic, so a caller holding a rid — which is what
    /// `get_conflicts`, `get_edges` and the consolidation APIs all return —
    /// had to page a namespace to resolve it. Returns the memory whatever
    /// its consolidation_status: naming a rid asks for THAT record.
    fn get_memory(slf: &Bound<'_, Self>, rid: &str) -> PyResult<Option<PyObject>> {
        let py = slf.py();
        match Self::detached(slf, |db| db.get_memory(rid))? {
            Some(m) => Ok(Some(memory_to_dict(py, &m)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (limit=50, offset=0, domain=None, memory_type=None, namespace=None, sort_by="created_at"))]
    fn list_memories(
        slf: &Bound<'_, Self>,
        limit: usize,
        offset: usize,
        domain: Option<&str>,
        memory_type: Option<&str>,
        namespace: Option<&str>,
        sort_by: &str,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let (memories, total) = Self::detached(slf, |db| {
            db.list_memories(limit, offset, domain, memory_type, namespace, sort_by)
        })?;
        let dict = pyo3::types::PyDict::new(py);
        let items: Vec<PyObject> = memories
            .iter()
            .map(|m| memory_to_dict(py, m))
            .collect::<PyResult<Vec<_>>>()?;
        dict.set_item("memories", items)?;
        dict.set_item("total", total)?;
        dict.set_item("offset", offset)?;
        Ok(dict.into())
    }

    /// **v0.7.24 — structural query path.** Typed enumeration by indexed
    /// metadata fields (`kind`, `drive_id`) with a keyset cursor over the
    /// UUIDv7 `rid` — the relational counterpart to similarity `recall`. All
    /// filters optional + AND-composed. Returns
    /// `{ "records": [...], "next_cursor": <last_rid|None>, "limit": N }`;
    /// pass `next_cursor` back as `since_rid` to page. `order` is
    /// `"asc"` (oldest-first, default) or `"desc"` (newest-first).
    #[pyo3(signature = (namespace=None, kind=None, drive_id=None, memory_type=None, domain=None, since_rid=None, limit=50, order="asc"))]
    #[allow(clippy::too_many_arguments)]
    fn list_records(
        slf: &Bound<'_, Self>,
        namespace: Option<&str>,
        kind: Option<&str>,
        drive_id: Option<&str>,
        memory_type: Option<&str>,
        domain: Option<&str>,
        since_rid: Option<&str>,
        limit: usize,
        order: &str,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let (records, next_cursor) = Self::detached(slf, |db| {
            db.list_records(
                namespace,
                kind,
                drive_id,
                memory_type,
                domain,
                since_rid,
                limit,
                order,
            )
        })?;
        let dict = pyo3::types::PyDict::new(py);
        let items: Vec<PyObject> = records
            .iter()
            .map(|m| memory_to_dict(py, m))
            .collect::<PyResult<Vec<_>>>()?;
        dict.set_item("records", items)?;
        dict.set_item("next_cursor", next_cursor)?;
        dict.set_item("limit", limit)?;
        Ok(dict.into())
    }

    /// Return the head (most recent entry) of a chain-shaped namespace, or
    /// None if empty (task 36). Exact and O(log n) — for identity / narrative
    /// chains where `recall` cannot guarantee the latest entry.
    fn chain_head(slf: &Bound<'_, Self>, namespace: &str) -> PyResult<Option<PyObject>> {
        let py = slf.py();
        match Self::detached(slf, |db| db.chain_head(namespace))? {
            Some(m) => Ok(Some(memory_to_dict(py, &m)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (threshold=0.01))]
    fn decay(slf: &Bound<'_, Self>, threshold: f64) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        let decayed = Self::detached(slf, |db| db.decay(threshold))?;
        decayed.iter().map(|d| decayed_to_dict(py, d)).collect()
    }

    /// Issue #47 (v0.7.20): in-place correct() with revision history.
    /// **Breaking change vs v0.7.19:**
    /// - `reason` is now REQUIRED and must be non-empty
    /// - `embedding` / `correction_note` params REMOVED
    /// - `new_text` is now Optional (was required); pass None to keep
    /// - `metadata_merge` added (Optional dict to merge into existing
    ///   metadata; None = keep existing)
    /// - `corrected_rid` in result == `rid` (in-place mutation)
    /// - `original_tombstoned` always False
    /// - new `revision_num` field on result (1-indexed)
    ///
    /// Embedding-level corrections still go through forget+record (HNSW
    /// does not support in-place vector update).
    #[pyo3(signature = (rid, reason, new_text=None, metadata_merge=None, new_importance=None, new_valence=None))]
    #[allow(clippy::too_many_arguments)]
    fn correct(
        slf: &Bound<'_, Self>,
        rid: &str,
        reason: &str,
        new_text: Option<&str>,
        metadata_merge: Option<&Bound<'_, PyDict>>,
        new_importance: Option<f64>,
        new_valence: Option<f64>,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        // Owned strings: everything below is used by the detached
        // closure, which may not borrow `self` or any Python-bound
        // argument.
        let rid = rid.to_owned();
        let reason = reason.to_owned();
        let new_text = new_text.map(str::to_owned);
        // v0.10 Item 3 embedder parity: a text-changing correction
        // re-embeds inside the pure-Rust engine, which can only reach a
        // NATIVE embedder (`search_state.embedder`). If the user attached
        // a Python-callable embedder via `set_embedder(obj)` instead, the
        // engine would raise NoEmbedder. Mirror `record`: pre-embed
        // `new_text` here and hand the vector to
        // `correct_with_embedding`. When a native embedder exists we let
        // the engine embed (it also handles the reembed-cutover
        // revalidation loop natively).
        //
        // sol r8 order: the search generation is snapshotted BEFORE any
        // embedding, under a short borrow, so the vector is pinned to the
        // space it is computed in. If a reembed cutover advances the
        // generation before the correction commits, the engine rejects
        // it retryably rather than committing a wrong-space vector. The
        // snapshot precedes `planned` on purpose: the plan closure only
        // sees the embedder snapshot, not the engine, so it cannot take
        // the generation itself. If `planned` remakes the plan (a
        // `set_embedder()` landed in between), the earlier generation is
        // only more conservative.
        let gen = Self::engine_and_embedder(slf)?.0.search_generation();
        // Argument conversion comes after the handle: a closed store is
        // reported before a bad metadata argument, as it was before.
        let metadata_json = match metadata_merge {
            Some(d) => Some(py_to_json(&d.as_any())?),
            None => None,
        };
        // The pre-embed is planned with nothing of the store held across
        // `encode()` (see `planned`): the previous shape ran `embed_text`
        // under the wrapper's shared borrow, so a `close()` or a swap
        // arriving during a slow encode() was refused for its whole
        // duration. Only a caller-attached Python embedder is planned
        // here; the native path stays inside the engine call.
        let text_ref = new_text.as_deref();
        let (db, plan) = Self::planned(slf, |e| -> PyResult<Option<EmbedPlan<'_>>> {
            match text_ref {
                Some(t) if e.embedder.is_some() => plan_embed(py, e, t).map(Some),
                _ => Ok(None),
            }
        })?;
        // Release the GIL for the engine call (#271). A correction writes
        // the revision, re-embeds inside the engine on the native path,
        // and updates the indexes under SQLite locks; since #303 that
        // write can also wait out another connection's write lock, and a
        // correct() that waits with the GIL held stalls every other
        // Python thread in the host.
        let result = run_detached(py, db, move |db| match plan {
            Some(EmbedPlan::Ready(emb)) => db.correct_with_embedding(
                &rid,
                text_ref,
                &emb,
                gen,
                metadata_json.as_ref(),
                new_importance,
                new_valence,
                &reason,
            ),
            _ => db.correct(
                &rid,
                text_ref,
                metadata_json.as_ref(),
                new_importance,
                new_valence,
                &reason,
            ),
        })?;
        let dict = PyDict::new(py);
        dict.set_item("original_rid", &result.original_rid)?;
        dict.set_item("corrected_rid", &result.corrected_rid)?;
        dict.set_item("original_tombstoned", result.original_tombstoned)?;
        dict.set_item("revision_num", result.revision_num)?;
        Ok(dict.into())
    }

    /// Issue #47: query the revision history for a record.
    /// Returns a list of dicts, oldest-first.
    fn history(slf: &Bound<'_, Self>, rid: &str) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        let revisions = Self::detached(slf, |db| db.history(rid))?;
        revisions
            .iter()
            .map(|r| {
                let d = PyDict::new(py);
                d.set_item("revision_id", &r.revision_id)?;
                d.set_item("rid", &r.rid)?;
                d.set_item("revision_num", r.revision_num)?;
                d.set_item("prior_text", &r.prior_text)?;
                d.set_item("prior_metadata", json_to_py(py, &r.prior_metadata)?)?;
                d.set_item("prior_importance", r.prior_importance)?;
                d.set_item("prior_valence", r.prior_valence)?;
                d.set_item("reason", &r.reason)?;
                d.set_item("applied_at", r.applied_at)?;
                d.set_item("origin_actor", &r.origin_actor)?;
                // v0.10 Item 3: prior embedding provenance (present only on
                // text-changing re-embed corrections).
                d.set_item("prior_embedding_model", &r.prior_embedding_model)?;
                d.set_item("prior_embedding_hash", &r.prior_embedding_hash)?;
                Ok::<PyObject, pyo3::PyErr>(d.into())
            })
            .collect()
    }

    // ── Issue #48 — record-to-record links ──

    /// Commit a memory and all its links in one local transaction.
    /// If a link fails, the record and all its links roll back. During
    /// re-embedding cutover, retry nonempty linked writes after the swap.
    /// Use `record_with_links_partial` for independent link outcomes.
    /// `links` is a list of dicts: `{"target_rid": "...", "link_type": "supersedes"}`.
    /// link_type is one of advances/supersedes/contradicts/supports/
    /// questions/derived_from, or "custom:<name>".
    #[pyo3(signature = (text, links, memory_type="episodic", importance=0.5, valence=0.0, half_life=604800.0, metadata=None, embedding=None, namespace="default", certainty=0.8, domain="general", source="user", emotional_state=None))]
    #[allow(clippy::too_many_arguments)]
    fn record_with_links(
        slf: &Bound<'_, Self>,
        text: &str,
        links: Vec<Bound<'_, PyDict>>,
        memory_type: &str,
        importance: f64,
        valence: f64,
        half_life: f64,
        metadata: Option<&Bound<'_, PyDict>>,
        embedding: Option<Vec<f32>>,
        namespace: &str,
        certainty: f64,
        domain: &str,
        source: &str,
        emotional_state: Option<&str>,
    ) -> PyResult<String> {
        // Closed is reported before any argument error, as before the
        // GIL sweep (#271), without taking the engine: it is taken after
        // the Python embedder runs (`planned`).
        Self::check_open(slf)?;
        let py = slf.py();
        let meta = match metadata {
            Some(d) => py_to_json(&d.as_any())?,
            None => serde_json::json!({}),
        };
        let parsed = parse_links(&links)?;
        let (db, plan) = Self::planned(slf, |e| match embedding.clone() {
            Some(v) => Ok(EmbedPlan::Ready(v)),
            None => plan_embed(py, e, text),
        })?;
        run_detached(py, db, |db| {
            let emb = plan.into_vector(db)?;
            db.record_with_links(
                text,
                memory_type,
                importance,
                valence,
                half_life,
                &meta,
                &emb,
                namespace,
                certainty,
                domain,
                source,
                emotional_state,
                &parsed,
            )
        })
    }

    /// Add a single record-to-record link. Returns the link_id.
    fn link(
        slf: &Bound<'_, Self>,
        source_rid: &str,
        target_rid: &str,
        link_type: &str,
    ) -> PyResult<String> {
        let rl = yantrikdb_core::RecordLink {
            target_rid: target_rid.to_string(),
            link_type: yantrikdb_core::LinkType::from_str_lenient(link_type),
        };
        Self::detached(slf, |db| db.link(source_rid, &rl))
    }

    /// Remove a single link. Returns True if a row was deleted.
    fn unlink(
        slf: &Bound<'_, Self>,
        source_rid: &str,
        target_rid: &str,
        link_type: &str,
    ) -> PyResult<bool> {
        let lt = yantrikdb_core::LinkType::from_str_lenient(link_type);
        Self::detached(slf, |db| db.unlink(source_rid, target_rid, &lt))
    }

    /// v56 named facts: the current version(s) of the fact named `key` in
    /// `namespace`: active records with that `fact_key` that nothing
    /// supersedes, newest first. Normally one rid; more mean two writers
    /// raced (supersede them all on the next write); empty when the key
    /// names nothing. A key is written as `metadata["fact_key"]` on
    /// `record()`. Raises ValueError for a key outside
    /// `[a-z0-9][a-z0-9._/-]{2,127}` (after lowercasing).
    #[pyo3(signature = (key, namespace="default"))]
    fn fact_key_heads(slf: &Bound<'_, Self>, key: &str, namespace: &str) -> PyResult<Vec<String>> {
        // Closed is reported before the argument error, as elsewhere (#271).
        let db = Self::engine_handle(slf)?;
        // A bad key is the caller's argument error: ValueError, not the
        // RuntimeError the engine's InvalidInput maps to.
        let key = yantrikdb_core::fact_key::normalize_fact_key(key)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        run_detached(slf.py(), db, |db| db.fact_key_heads(&key, namespace))
    }

    /// Named facts: every fact in `namespace` whose key starts with
    /// `prefix`, in ascending key order, each with its current version(s)
    /// as `fact_key_heads` defines them, newest first. Returns
    /// `{"keys": [{"key", "heads": [{"rid", "created_at", "text",
    /// "metadata"}]}], "truncated": bool}`; `truncated` means more than
    /// `limit` keys matched. Read-only, one snapshot, a range over the
    /// fact_key index. The empty prefix matches every key. Raises
    /// ValueError for a prefix outside the key alphabet `[a-z0-9._/-]`
    /// (after lowercasing; it must start with a letter or digit) or a
    /// limit outside 1..=1000.
    #[pyo3(signature = (prefix="", namespace="default", limit=100))]
    fn fact_keys(
        slf: &Bound<'_, Self>,
        prefix: &str,
        namespace: &str,
        limit: usize,
    ) -> PyResult<PyObject> {
        // Closed is reported before the argument error, as elsewhere (#271).
        let db = Self::engine_handle(slf)?;
        let prefix = yantrikdb_core::fact_key::normalize_fact_key_prefix(prefix)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if limit == 0 || limit > yantrikdb_core::FACT_KEYS_MAX_LIMIT {
            return Err(PyValueError::new_err(format!(
                "fact_keys limit must be between 1 and {}, got {limit}",
                yantrikdb_core::FACT_KEYS_MAX_LIMIT
            )));
        }
        let py = slf.py();
        let listing = run_detached(py, db, |db| db.fact_keys(namespace, &prefix, limit))?;
        let keys = pyo3::types::PyList::empty(py);
        for entry in &listing.keys {
            let heads = pyo3::types::PyList::empty(py);
            for head in &entry.heads {
                let h = PyDict::new(py);
                h.set_item("rid", &head.rid)?;
                h.set_item("created_at", head.created_at)?;
                h.set_item("text", &head.text)?;
                h.set_item("metadata", json_to_py(py, &head.metadata)?)?;
                heads.append(h)?;
            }
            let k = PyDict::new(py);
            k.set_item("key", &entry.key)?;
            k.set_item("heads", heads)?;
            keys.append(k)?;
        }
        let out = PyDict::new(py);
        out.set_item("keys", keys)?;
        out.set_item("truncated", listing.truncated)?;
        Ok(out.into())
    }

    /// Traverse links from `rid`. `direction` is "outbound" | "inbound" |
    /// "both"; `link_type` filters to one type (None = all). Returns a list
    /// of dicts {rid, link_type, created_at, direction}.
    #[pyo3(signature = (rid, direction="both", link_type=None))]
    fn linked_records(
        slf: &Bound<'_, Self>,
        rid: &str,
        direction: &str,
        link_type: Option<&str>,
    ) -> PyResult<Vec<PyObject>> {
        // Closed is reported before any argument error, as before the
        // GIL sweep (#271).
        let db = Self::engine_handle(slf)?;
        let py = slf.py();
        let dir = match direction {
            "outbound" => yantrikdb_core::LinkDirection::Outbound,
            "inbound" => yantrikdb_core::LinkDirection::Inbound,
            "both" => yantrikdb_core::LinkDirection::Both,
            other => {
                return Err(PyValueError::new_err(format!(
                    "linked_records: invalid direction {other:?}; expected \
                     \"outbound\" | \"inbound\" | \"both\""
                )))
            }
        };
        let lt = link_type.map(yantrikdb_core::LinkType::from_str_lenient);
        let out = run_detached(slf.py(), db, |db| db.linked_records(rid, dir, lt.as_ref()))?;
        out.iter()
            .map(|l| {
                let d = PyDict::new(py);
                d.set_item("rid", &l.rid)?;
                d.set_item("link_type", &l.link_type)?;
                d.set_item("created_at", l.created_at)?;
                d.set_item("direction", &l.direction)?;
                Ok::<PyObject, pyo3::PyErr>(d.into())
            })
            .collect()
    }

    /// Provenance edges whose target was forgotten (`status != 'active'`).
    ///
    /// `linked_records` only ever returns active edges, so before this the
    /// reason a superseded record disappeared was readable in `record_links`
    /// and unreachable through the binding. Deliberately a separate method:
    /// the active view is what ranking and expansion consume and must not
    /// change because provenance became readable.
    fn broken_links(slf: &Bound<'_, Self>, rid: &str, direction: &str) -> PyResult<Vec<PyObject>> {
        // Closed is reported before any argument error, as before the GIL
        // sweep (#271).
        let db = Self::engine_handle(slf)?;
        let py = slf.py();
        let dir = match direction {
            "outbound" => yantrikdb_core::LinkDirection::Outbound,
            "inbound" => yantrikdb_core::LinkDirection::Inbound,
            "both" => yantrikdb_core::LinkDirection::Both,
            other => {
                return Err(PyValueError::new_err(format!(
                    "broken_links: invalid direction {other:?}; expected \
                     \"outbound\" | \"inbound\" | \"both\""
                )))
            }
        };
        let out = run_detached(slf.py(), db, |db| db.broken_links(rid, dir))?;
        out.iter()
            .map(|l| {
                let d = PyDict::new(py);
                d.set_item("rid", &l.rid)?;
                d.set_item("link_type", &l.link_type)?;
                d.set_item("created_at", l.created_at)?;
                d.set_item("direction", &l.direction)?;
                d.set_item("status", &l.status)?;
                Ok::<PyObject, pyo3::PyErr>(d.into())
            })
            .collect()
    }
    /// Recall with record-link expansion. `expand_links` is the hop budget
    /// (0 = identical to recall()). Mirrors `recall()` args otherwise.
    #[pyo3(signature = (query=None, query_embedding=None, top_k=10, expand_links=1, time_window=None, memory_type=None, include_consolidated=false, expand_entities=false, skip_reinforce=false, namespace=None, domain=None, source=None, certainty_min=None, order=None))]
    #[allow(clippy::too_many_arguments)]
    fn recall_with_links(
        slf: &Bound<'_, Self>,
        query: Option<&str>,
        query_embedding: Option<Vec<f32>>,
        top_k: usize,
        expand_links: usize,
        time_window: Option<(f64, f64)>,
        memory_type: Option<&str>,
        include_consolidated: bool,
        expand_entities: bool,
        skip_reinforce: bool,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
        certainty_min: Option<f64>,
        order: Option<&str>,
    ) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        let (db, plan) = Self::planned(slf, |e| {
            query_plan(
                py,
                e,
                query_embedding.clone(),
                query,
                "Must provide either query or query_embedding",
            )
        })?;
        let results = run_detached(py, db, |db| {
            let emb = plan.into_vector(db)?;
            db.recall_with_links(
                &emb,
                top_k,
                time_window,
                memory_type,
                include_consolidated,
                expand_entities,
                query,
                skip_reinforce,
                namespace,
                domain,
                source,
                certainty_min,
                order,
                expand_links,
            )
        })?;
        results
            .iter()
            .map(|r| recall_result_to_dict(py, r))
            .collect()
    }

    /// One-shot reification of legacy `metadata.supersedes` strings into
    /// Supersedes links. Returns the count created. Idempotent.
    fn reify_supersedes_links(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Self::detached(slf, |db| db.reify_supersedes_links())
    }

    /// Like `record_with_links` but returns `(rid, [per_link_result])`
    /// instead of failing fast. Each result dict has `result` in
    /// {"inserted","already_exists","failed"}, `target_rid`, `link_type`,
    /// and (for failed) `error`. The record commits even if a link fails.
    #[pyo3(signature = (text, links, memory_type="episodic", importance=0.5, valence=0.0, half_life=604800.0, metadata=None, embedding=None, namespace="default", certainty=0.8, domain="general", source="user", emotional_state=None))]
    #[allow(clippy::too_many_arguments)]
    fn record_with_links_partial(
        slf: &Bound<'_, Self>,
        text: &str,
        links: Vec<Bound<'_, PyDict>>,
        memory_type: &str,
        importance: f64,
        valence: f64,
        half_life: f64,
        metadata: Option<&Bound<'_, PyDict>>,
        embedding: Option<Vec<f32>>,
        namespace: &str,
        certainty: f64,
        domain: &str,
        source: &str,
        emotional_state: Option<&str>,
    ) -> PyResult<(String, Vec<PyObject>)> {
        // Closed is reported before any argument error, as before the
        // GIL sweep (#271), without taking the engine: it is taken after
        // the Python embedder runs (`planned`).
        Self::check_open(slf)?;
        let py = slf.py();
        let meta = match metadata {
            Some(d) => py_to_json(&d.as_any())?,
            None => serde_json::json!({}),
        };
        let parsed = parse_links(&links)?;
        let (db, plan) = Self::planned(slf, |e| match embedding.clone() {
            Some(v) => Ok(EmbedPlan::Ready(v)),
            None => plan_embed(py, e, text),
        })?;
        let (rid, results) = run_detached(py, db, |db| {
            let emb = plan.into_vector(db)?;
            db.record_with_links_partial(
                text,
                memory_type,
                importance,
                valence,
                half_life,
                &meta,
                &emb,
                namespace,
                certainty,
                domain,
                source,
                emotional_state,
                &parsed,
            )
        })?;
        let dicts: Vec<PyObject> = results
            .iter()
            .map(|r| {
                let d = PyDict::new(py);
                use yantrikdb_core::LinkResult::*;
                match r {
                    Inserted {
                        target_rid,
                        link_type,
                    } => {
                        d.set_item("result", "inserted")?;
                        d.set_item("target_rid", target_rid)?;
                        d.set_item("link_type", link_type)?;
                    }
                    AlreadyExists {
                        target_rid,
                        link_type,
                    } => {
                        d.set_item("result", "already_exists")?;
                        d.set_item("target_rid", target_rid)?;
                        d.set_item("link_type", link_type)?;
                    }
                    Failed {
                        target_rid,
                        link_type,
                        error,
                    } => {
                        d.set_item("result", "failed")?;
                        d.set_item("target_rid", target_rid)?;
                        d.set_item("link_type", link_type)?;
                        d.set_item("error", error)?;
                    }
                }
                Ok::<PyObject, pyo3::PyErr>(d.into())
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok((rid, dicts))
    }

    /// Windowed leak-candidate audit (issue #48 follow-up). Returns a dict
    /// {window_floor, candidate_count, candidate_rids}. Replaces the
    /// compaction-confused "orphan" metric — only flags in-window memories
    /// that genuinely lack oplog + replication provenance.
    #[pyo3(signature = (max_rids=100))]
    fn audit_leak_candidates(slf: &Bound<'_, Self>, max_rids: usize) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.audit_leak_candidates(max_rids))?;
        let d = PyDict::new(py);
        d.set_item("window_floor", report.window_floor)?;
        d.set_item("candidate_count", report.candidate_count)?;
        d.set_item("candidate_rids", report.candidate_rids)?;
        Ok(d.into())
    }

    /// Read-only audit of active verified syntheses against their recorded
    /// evidence revisions and provenance shape.
    #[pyo3(signature = (namespace=None, max_issues=100))]
    fn audit_synthesis_evidence(
        slf: &Bound<'_, Self>,
        namespace: Option<&str>,
        max_issues: usize,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.audit_synthesis_evidence(namespace, max_issues))?;
        let d = PyDict::new(py);
        d.set_item("verified_active_count", report.verified_active_count)?;
        d.set_item("candidate_count", report.candidate_count)?;
        d.set_item("orphan_dependency_count", report.orphan_dependency_count)?;
        d.set_item("sources_over_fanout_cap", report.sources_over_fanout_cap)?;
        d.set_item("dependency_cycle_count", report.dependency_cycle_count)?;
        d.set_item(
            "duplicate_logical_key_group_count",
            report.duplicate_logical_key_group_count,
        )?;
        let issues = report
            .issues
            .into_iter()
            .map(|issue| {
                let item = PyDict::new(py);
                item.set_item("synthesis_rid", issue.synthesis_rid)?;
                item.set_item("reasons", issue.reasons)?;
                Ok::<PyObject, pyo3::PyErr>(item.into())
            })
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("issues", issues)?;
        Ok(d.into())
    }

    /// Record many memories in one transaction; all or nothing.
    ///
    /// Each item is a dict with `text` and the optional fields `record()`
    /// takes. An item without `embedding` is embedded by the Python
    /// embedder if one is attached, in item order, before anything is
    /// written. With only the engine's own embedder, embedding happens
    /// after every item has been read, with the GIL released (#271). So if
    /// item 3 has a bad argument and the engine cannot embed item 1, the
    /// argument error is the one reported. Either way nothing is recorded.
    ///
    /// A batch whose new items exceed the engine's delta capacity
    /// (`YANTRIKDB_DELTA_MAX`, default 256) can never fit and raises
    /// `WriteExceedsDeltaCapacity`, which is not retryable: split it.
    /// `Backpressure` means the batch fits once the engine drains; retry.
    fn record_batch(
        slf: &Bound<'_, Self>,
        inputs: Vec<Bound<'_, PyDict>>,
    ) -> PyResult<Vec<String>> {
        let py = slf.py();
        // The items are read and planned while the call holds nothing of the
        // store (`planned`), and read again if the plan must be made again.
        let (db, (record_inputs, native)) = Self::planned(slf, |e| {
            let mut record_inputs = Vec::with_capacity(inputs.len());
            // Items the engine's own embedder will embed, inside the detached
            // call below (indexes into record_inputs, whose text it embeds).
            let mut native: Vec<usize> = Vec::new();
            for d in &inputs {
                let text: String = d
                    .get_item("text")?
                    .ok_or_else(|| PyValueError::new_err("Each input must have a 'text' key"))?
                    .extract()?;

                let memory_type: String = d
                    .get_item("memory_type")?
                    .map(|v| v.extract::<String>())
                    .transpose()?
                    .unwrap_or_else(|| "episodic".to_string());

                let importance: f64 = d
                    .get_item("importance")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(0.5);

                let valence: f64 = d
                    .get_item("valence")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(0.0);

                let half_life: f64 = d
                    .get_item("half_life")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(604800.0);

                let metadata = d
                    .get_item("metadata")?
                    .map(|v| py_to_json(&v))
                    .transpose()?
                    .unwrap_or(serde_json::json!({}));

                // 4a.6d-2b (sol r1 finding 1): a key on a batch item requires an
                // EXPLICIT embedding. Rust record_batch digests PayloadVariant::
                // Record — API-byte identity, the caller-supplied vector included —
                // so a wrapper-synthesized vector would make an honest retry a
                // false conflict the moment the embedder drifts, and would make
                // `record(text, key)` (which routes to record_text's
                // embedding-EXCLUDED digest) and `record_batch([{text, key}])`
                // resolve the same user-level write differently. No engine-side
                // text-batch idempotency surface exists yet, so fail loud rather
                // than subtly mis-dedup — same interim stance 4a.6c took on
                // record() before 4a.6d-1 shipped the RecordText variant.
                let has_key = d
                    .get_item("idempotency_key")?
                    .map(|v| !v.is_none())
                    .unwrap_or(false);
                let embedding: Vec<f32> = match d.get_item("embedding")? {
                    Some(v) if !v.is_none() => v.extract()?,
                    _ if has_key => {
                        return Err(PyValueError::new_err(
                            "idempotency_key on a record_batch item requires an \
                         explicit 'embedding': the batch digest includes the \
                         caller's vector (API-byte identity), and a \
                         wrapper-generated vector would make an honest retry \
                         a false conflict. Pass the embedding, or use \
                         record(text, idempotency_key=...) for an \
                         engine-embedded keyed write.",
                        ));
                    }
                    _ => match plan_embed(py, e, &text)? {
                        EmbedPlan::Ready(v) => v,
                        EmbedPlan::Native(_) => {
                            native.push(record_inputs.len());
                            Vec::new()
                        }
                    },
                };

                let namespace: String = d
                    .get_item("namespace")?
                    .map(|v| v.extract::<String>())
                    .transpose()?
                    .unwrap_or_else(|| "default".to_string());

                let certainty: f64 = d
                    .get_item("certainty")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(0.8);

                let domain: String = d
                    .get_item("domain")?
                    .map(|v| v.extract::<String>())
                    .transpose()?
                    .unwrap_or_else(|| "general".to_string());

                let source: String = d
                    .get_item("source")?
                    .map(|v| v.extract::<String>())
                    .transpose()?
                    .unwrap_or_else(|| "user".to_string());

                let emotional_state: Option<String> = d
                    .get_item("emotional_state")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten();

                // 4a.6d-2b: optional per-item idempotency key, same contract as
                // record(idempotency_key=...). Batch items carry explicit
                // caller-supplied embeddings, so the Record digest variant
                // applies and no embedder-drift guard is needed here.
                let idempotency_key: Option<String> = d
                    .get_item("idempotency_key")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten();

                // Optional per-item event time, same contract as
                // record(created_at=...) — the historical-import surface.
                let created_at: Option<f64> = d
                    .get_item("created_at")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten();

                record_inputs.push(yantrikdb_core::RecordInput {
                    text,
                    memory_type,
                    importance,
                    valence,
                    half_life,
                    metadata,
                    embedding,
                    namespace,
                    certainty,
                    domain,
                    source,
                    emotional_state,
                    idempotency_key,
                    created_at,
                });
            }
            Ok((record_inputs, native))
        })?;

        run_detached(py, db, move |db| {
            let mut record_inputs = record_inputs;
            for i in native {
                record_inputs[i].embedding = db.embed(&record_inputs[i].text)?;
            }
            db.record_batch(&record_inputs)
        })
    }

    /// Record feedback on a recall result for adaptive learning.
    #[pyo3(signature = (rid, feedback, query_text=None, query_embedding=None, score_at_retrieval=None, rank_at_retrieval=None))]
    fn recall_feedback(
        slf: &Bound<'_, Self>,
        rid: &str,
        feedback: &str,
        query_text: Option<&str>,
        query_embedding: Option<Vec<f32>>,
        score_at_retrieval: Option<f64>,
        rank_at_retrieval: Option<i32>,
    ) -> PyResult<()> {
        Self::detached(slf, |db| {
            db.recall_feedback(
                query_text,
                query_embedding.as_deref(),
                rid,
                feedback,
                score_at_retrieval,
                rank_at_retrieval,
            )
        })
    }

    /// v0.10 Item 2 — explicitly reject served results as IRRELEVANT to
    /// the query they were served for. Only genuine irrelevance belongs
    /// here (redundant / already-known / wrong-granularity exclusions
    /// must be filtered out by the caller — they are not negatives).
    /// Rid-addressed: the engine binds each rejection to the rid's most
    /// recent impression within the horizon; rids the ranker never
    /// served bind nothing. Returns how many labels were recorded.
    fn reject_recalled(slf: &Bound<'_, Self>, rids: Vec<String>) -> PyResult<usize> {
        let refs: Vec<&str> = rids.iter().map(|s| s.as_str()).collect();
        Self::detached(slf, |db| db.reject_recalled(&refs))
    }

    #[pyo3(signature = (rollup_rid, query_text, namespace=None, rank=0, score=0.0, impression_id=None))]
    fn note_rollup_impression(
        slf: &Bound<'_, Self>,
        rollup_rid: &str,
        query_text: &str,
        namespace: Option<&str>,
        rank: usize,
        score: f64,
        impression_id: Option<&str>,
    ) -> PyResult<String> {
        Self::detached(slf, |db| {
            db.note_rollup_impression(
                rollup_rid,
                query_text,
                namespace,
                rank,
                score,
                impression_id,
            )
        })
    }

    #[pyo3(signature = (rollup_rid, query_text, namespace=None, rank=0, score=0.0, requested_count=None, query_shape=None, impression_id=None))]
    fn note_rollup_impression_features(
        slf: &Bound<'_, Self>,
        rollup_rid: &str,
        query_text: &str,
        namespace: Option<&str>,
        rank: usize,
        score: f64,
        requested_count: Option<usize>,
        query_shape: Option<&str>,
        impression_id: Option<&str>,
    ) -> PyResult<String> {
        Self::detached(slf, |db| {
            db.note_rollup_impression_with_features(
                rollup_rid,
                query_text,
                namespace,
                rank,
                score,
                requested_count,
                query_shape,
                impression_id,
            )
        })
    }

    fn note_rollup_expansion(
        slf: &Bound<'_, Self>,
        impression_id: &str,
        returned_child_rids: Vec<String>,
    ) -> PyResult<usize> {
        let refs: Vec<&str> = returned_child_rids.iter().map(String::as_str).collect();
        Self::detached(slf, |db| db.note_rollup_expansion(impression_id, &refs))
    }

    fn note_rollup_expansion_features(
        slf: &Bound<'_, Self>,
        impression_id: &str,
        returned_child_rids: Vec<String>,
        returned_child_scores: Vec<Option<f64>>,
    ) -> PyResult<usize> {
        // The length check comes before the closed check, as it did before
        // the GIL sweep (#271): 0.23.6 raised this ValueError first.
        if returned_child_rids.len() != returned_child_scores.len() {
            return Err(PyValueError::new_err(
                "returned_child_rids and returned_child_scores must have equal length",
            ));
        }
        let db = Self::engine_handle(slf)?;
        let children: Vec<(&str, Option<f64>)> = returned_child_rids
            .iter()
            .zip(returned_child_scores)
            .map(|(rid, score)| (rid.as_str(), score))
            .collect();
        run_detached(slf.py(), db, |db| {
            db.note_rollup_expansion_with_scores(impression_id, &children)
        })
    }

    #[pyo3(signature = (impression_id, child_rid, source="selected"))]
    fn note_rollup_selection(
        slf: &Bound<'_, Self>,
        impression_id: &str,
        child_rid: &str,
        source: &str,
    ) -> PyResult<bool> {
        Self::detached(slf, |db| {
            db.note_rollup_selection(impression_id, child_rid, source)
        })
    }

    #[pyo3(signature = (impression_id, selected_child_rids, corrected_child_rids=vec![], omitted_child_rids=vec![]))]
    fn finalize_rollup_outcome(
        slf: &Bound<'_, Self>,
        impression_id: &str,
        selected_child_rids: Vec<String>,
        corrected_child_rids: Vec<String>,
        omitted_child_rids: Vec<String>,
    ) -> PyResult<usize> {
        let selected: Vec<&str> = selected_child_rids.iter().map(String::as_str).collect();
        let corrected: Vec<&str> = corrected_child_rids.iter().map(String::as_str).collect();
        let omitted: Vec<&str> = omitted_child_rids.iter().map(String::as_str).collect();
        Self::detached(slf, |db| {
            db.finalize_rollup_outcome_with_omissions(
                impression_id,
                &selected,
                &corrected,
                &omitted,
            )
        })
    }

    #[pyo3(signature = (namespace=None, since=None))]
    fn rollup_outcome_report(
        slf: &Bound<'_, Self>,
        namespace: Option<&str>,
        since: Option<f64>,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.rollup_outcome_report(namespace, since))?;
        let value = serde_json::to_value(report).map_err(|error| {
            PyRuntimeError::new_err(format!(
                "rollup outcome report serialization failed: {error}"
            ))
        })?;
        json_to_py(py, &value)
    }

    #[pyo3(signature = (namespace=None, since=None, until=None, limit=1000))]
    fn rollup_outcome_examples(
        slf: &Bound<'_, Self>,
        namespace: Option<&str>,
        since: Option<f64>,
        until: Option<f64>,
        limit: usize,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let examples = Self::detached(slf, |db| {
            db.rollup_outcome_examples(namespace, since, until, limit)
        })?;
        let value = serde_json::to_value(examples).map_err(|error| {
            PyRuntimeError::new_err(format!(
                "rollup outcome example serialization failed: {error}"
            ))
        })?;
        json_to_py(py, &value)
    }

    #[pyo3(signature = (namespace=None, since=None))]
    fn rollup_membership_report(
        slf: &Bound<'_, Self>,
        namespace: Option<&str>,
        since: Option<f64>,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let report = Self::detached(slf, |db| db.rollup_membership_report(namespace, since))?;
        let value = serde_json::to_value(report).map_err(|error| {
            PyRuntimeError::new_err(format!(
                "rollup membership report serialization failed: {error}"
            ))
        })?;
        json_to_py(py, &value)
    }

    #[pyo3(signature = (namespace=None, finalized_since=None, finalized_until=None, limit_impressions=1000))]
    fn rollup_membership_examples(
        slf: &Bound<'_, Self>,
        namespace: Option<&str>,
        finalized_since: Option<f64>,
        finalized_until: Option<f64>,
        limit_impressions: usize,
    ) -> PyResult<PyObject> {
        let py = slf.py();
        let examples = Self::detached(slf, |db| {
            db.rollup_membership_examples(
                namespace,
                finalized_since,
                finalized_until,
                limit_impressions,
            )
        })?;
        let value = serde_json::to_value(examples).map_err(|error| {
            PyRuntimeError::new_err(format!(
                "rollup membership example serialization failed: {error}"
            ))
        })?;
        json_to_py(py, &value)
    }

    /// v0.10 Item 2 — run the self-sufficient learning loop once and
    /// return its typed report as JSON (outcome, gates, losses,
    /// label_counts, semantic_anchor_drop_rate,
    /// engine_resurface_positive_count, expired_unlabeled_impressions).
    /// Also runs automatically inside think(); this surface is for
    /// hosts that schedule learning themselves.
    fn run_learning(slf: &Bound<'_, Self>) -> PyResult<String> {
        let report = Self::detached(slf, |db| db.run_learning())?;
        serde_json::to_string(&report).map_err(|e| {
            // Never report "{}" for an operation that ran — the caller
            // cannot tell "ran, report lost" from "did nothing".
            pyo3::exceptions::PyRuntimeError::new_err(format!("result serialization failed: {e}"))
        })
    }

    /// v0.10 Item 2 — the most recent learning report (JSON), or None
    /// if the loop has never run. Interim surface until Item 5's typed
    /// diagnostics().
    fn last_learning_report(slf: &Bound<'_, Self>) -> PyResult<Option<String>> {
        Self::detached(slf, |db| db.last_learning_report())
    }

    /// Get the current learned scoring weights.
    fn learned_weights(slf: &Bound<'_, Self>) -> PyResult<PyObject> {
        let py = slf.py();
        let w = Self::detached(slf, |db| db.load_learned_weights())?;
        let dict = PyDict::new(py);
        dict.set_item("w_sim", w.w_sim)?;
        dict.set_item("w_decay", w.w_decay)?;
        dict.set_item("w_recency", w.w_recency)?;
        dict.set_item("gate_tau", w.gate_tau)?;
        dict.set_item("alpha_imp", w.alpha_imp)?;
        dict.set_item("keyword_boost", w.keyword_boost)?;
        dict.set_item("generation", w.generation)?;
        Ok(dict.into())
    }

    /// Embed text using the configured embedder. Returns a list of floats.
    ///
    /// ```python
    /// embedding = db.embed("some text")
    /// ```
    fn embed(slf: &Bound<'_, Self>, text: &str) -> PyResult<Vec<f32>> {
        let py = slf.py();
        let (db, plan) = Self::planned(slf, |e| plan_embed(py, e, text))?;
        match plan {
            EmbedPlan::Ready(v) => Ok(v),
            plan @ EmbedPlan::Native(_) => run_detached(py, db, move |db| plan.into_vector(db)),
        }
    }
}

impl PyYantrikDB {
    /// `recall(rerank=True)`: the engine's rerank stage with the attached
    /// reranker. Split out so the plain path stays exactly as it was; kept
    /// outside `#[pymethods]` so it is not a Python method.
    #[allow(clippy::too_many_arguments)]
    fn recall_reranked_py(
        slf: &Bound<'_, Self>,
        query: Option<&str>,
        query_embedding: Option<Vec<f32>>,
        top_k: usize,
        time_window: Option<(f64, f64)>,
        memory_type: Option<&str>,
        include_consolidated: bool,
        expand_entities: bool,
        skip_reinforce: bool,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
        certainty_min: Option<f64>,
        order: Option<&str>,
        include_superseded: bool,
        snippets: bool,
        min_score_ratio: Option<f64>,
        event_after: Option<f64>,
        event_before: Option<f64>,
    ) -> PyResult<Vec<PyObject>> {
        let py = slf.py();
        if min_score_ratio.is_some() {
            return Err(PyValueError::new_err(
                "min_score_ratio cannot be combined with rerank=True: reranked results \
                 are not in score order, so a score floor would cut arbitrary results",
            ));
        }
        let Some(query_text) = query else {
            return Err(PyValueError::new_err(
                "rerank=True needs query text: the reranker reads it",
            ));
        };
        let reranker = slf.try_borrow()?.reranker.clone().ok_or_else(|| {
            PyValueError::new_err("rerank=True but no reranker is attached (set_reranker)")
        })?;
        let (db, plan) = Self::planned(slf, |e| {
            query_plan(
                py,
                e,
                query_embedding.clone(),
                query,
                "Must provide either query or query_embedding",
            )
        })?;
        // run_detached marks this thread as inside the engine call, so a
        // reranker that calls back into this store is told apart from a
        // new call (see `in_engine_call`). The closure borrows the
        // reranker; this frame keeps the Arc, so its last drop happens
        // here, with the GIL held, even if set_reranker(None) runs
        // meanwhile.
        let reranker: &PyReranker = &reranker;
        let (mut results, report) = run_detached(py, db, move |db| {
            let emb = plan.into_vector(db)?;
            db.recall_reranked(
                &emb,
                top_k,
                time_window,
                memory_type,
                include_consolidated,
                expand_entities,
                query_text,
                skip_reinforce,
                namespace,
                domain,
                source,
                certainty_min,
                order,
                include_superseded,
                event_after,
                event_before,
                Some(reranker),
            )
        })?;

        if snippets {
            apply_snippets(&mut results);
        }

        let dicts: Vec<PyObject> = results
            .iter()
            .map(|r| recall_result_to_dict(py, r))
            .collect::<PyResult<_>>()?;
        annotate_rerank_hits(py, &dicts, &report)?;
        Ok(dicts)
    }
}

/// Parse a Python list of `{"target_rid": str, "link_type": str}` dicts
/// into `Vec<RecordLink>` for `record_with_links`. (Issue #48.)
fn parse_links(links: &[Bound<'_, PyDict>]) -> PyResult<Vec<yantrikdb_core::RecordLink>> {
    let mut out = Vec::with_capacity(links.len());
    for d in links {
        let target_rid: String = d
            .get_item("target_rid")?
            .ok_or_else(|| PyValueError::new_err("each link must have a 'target_rid' key"))?
            .extract()?;
        let link_type: String = d
            .get_item("link_type")?
            .ok_or_else(|| PyValueError::new_err("each link must have a 'link_type' key"))?
            .extract()?;
        out.push(yantrikdb_core::RecordLink {
            target_rid,
            link_type: yantrikdb_core::LinkType::from_str_lenient(&link_type),
        });
    }
    Ok(out)
}
