use pyo3::prelude::*;
use pyo3::types::PyDict;
type PyObject = pyo3::Py<pyo3::PyAny>;

/// Convert an yantrikdb-core Memory to a Python dict matching the Python engine's output exactly.
pub fn memory_to_dict(py: Python<'_>, mem: &yantrikdb_core::Memory) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("rid", &mem.rid)?;
    dict.set_item("type", &mem.memory_type)?;
    dict.set_item("text", &mem.text)?;
    dict.set_item("created_at", mem.created_at)?;
    dict.set_item("importance", mem.importance)?;
    dict.set_item("valence", mem.valence)?;
    dict.set_item("half_life", mem.half_life)?;
    dict.set_item("last_access", mem.last_access)?;
    dict.set_item("access_count", mem.access_count)?;
    dict.set_item("consolidation_status", &mem.consolidation_status)?;
    dict.set_item("storage_tier", &mem.storage_tier)?;
    dict.set_item("consolidated_into", &mem.consolidated_into)?;
    dict.set_item("metadata", json_to_py(py, &mem.metadata)?)?;
    dict.set_item("namespace", &mem.namespace)?;
    dict.set_item("certainty", mem.certainty)?;
    dict.set_item("domain", &mem.domain)?;
    dict.set_item("source", &mem.source)?;
    dict.set_item("emotional_state", &mem.emotional_state)?;
    Ok(dict.into())
}

/// Convert an yantrikdb-core RecallResult to a Python dict.
pub fn recall_result_to_dict(
    py: Python<'_>,
    r: &yantrikdb_core::RecallResult,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("rid", &r.rid)?;
    dict.set_item("type", &r.memory_type)?;
    dict.set_item("text", &r.text)?;
    dict.set_item("created_at", r.created_at)?;
    dict.set_item("importance", r.importance)?;
    dict.set_item("valence", r.valence)?;
    dict.set_item("score", r.score)?;

    let scores = PyDict::new(py);
    scores.set_item("similarity", r.scores.similarity)?;
    scores.set_item("decay", r.scores.decay)?;
    scores.set_item("recency", r.scores.recency)?;
    scores.set_item("importance", r.scores.importance)?;
    scores.set_item("graph_proximity", r.scores.graph_proximity)?;
    scores.set_item("valence_multiplier", r.scores.valence_multiplier)?;

    let contributions = PyDict::new(py);
    contributions.set_item("similarity", r.scores.contributions.similarity)?;
    contributions.set_item("decay", r.scores.contributions.decay)?;
    contributions.set_item("recency", r.scores.contributions.recency)?;
    contributions.set_item("importance", r.scores.contributions.importance)?;
    contributions.set_item("graph_proximity", r.scores.contributions.graph_proximity)?;
    scores.set_item("contributions", contributions)?;

    dict.set_item("scores", scores)?;

    let why: Vec<&str> = r.why_retrieved.iter().map(|s| s.as_str()).collect();
    dict.set_item("why_retrieved", why)?;

    dict.set_item("metadata", json_to_py(py, &r.metadata)?)?;
    dict.set_item("namespace", &r.namespace)?;
    dict.set_item("certainty", r.certainty)?;
    dict.set_item("domain", &r.domain)?;
    dict.set_item("source", &r.source)?;
    dict.set_item("emotional_state", &r.emotional_state)?;

    // v0.10 Item 1: typed status + orthogonal flags. Consumers branch on
    // these fields instead of parsing why_retrieved prose (nuron's
    // "prose-first stamps is how the stale verdict survived" incident).
    dict.set_item(
        "current_status",
        match r.current_status {
            yantrikdb_core::types::RecordStatus::Active => "active",
            yantrikdb_core::types::RecordStatus::Superseded => "superseded",
            // #[non_exhaustive] on the Rust side; future statuses must
            // surface rather than crash an older binding.
            _ => "unknown",
        },
    )?;
    dict.set_item("superseded_by", &r.superseded_by)?;
    let disputed: Vec<&str> = r.disputed_with.iter().map(|s| s.as_str()).collect();
    dict.set_item("disputed_with", disputed)?;
    dict.set_item("aged_last_verified", r.aged_last_verified)?;
    // 0.13: byte span of `text` the retrieval actually matched (winning
    // chunk window, or best query-term window). None = text fits one
    // window. Consumers trim by this; recall(snippets=True) applies it.
    dict.set_item("best_span", r.best_span)?;
    // 0.18: structured pack provenance. None for host rows. Consumers key
    // per-pack efficacy / lineage on pack_id + content_digest instead of
    // parsing the "pack:{name}" why_retrieved stamp (name-only, so two
    // mounted versions of one pack were indistinguishable).
    match &r.pack {
        Some(pp) => {
            let pack = PyDict::new(py);
            pack.set_item("pack_id", &pp.pack_id)?;
            pack.set_item("name", &pp.name)?;
            pack.set_item("version", &pp.version)?;
            pack.set_item("trust", &pp.trust)?;
            pack.set_item("content_digest", &pp.content_digest)?;
            dict.set_item("pack", pack)?;
        }
        None => dict.set_item("pack", py.None())?,
    }
    // #181: v48 valid time — when the described events happened, as opposed
    // to `created_at` (when the row was written). None when the record
    // carries no event time. Lets a caller who filtered with
    // event_after/event_before see WHY a row was eligible, or lay the hits
    // out on a timeline.
    dict.set_item("event_time_min", r.event_time_min)?;
    dict.set_item("event_time_max", r.event_time_max)?;

    Ok(dict.into())
}

/// Convert an yantrikdb-core RecallResponse to a Python dict.
pub fn recall_response_to_dict(
    py: Python<'_>,
    r: &yantrikdb_core::RecallResponse,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);

    let results: Vec<PyObject> = r
        .results
        .iter()
        .map(|res| recall_result_to_dict(py, res))
        .collect::<PyResult<_>>()?;
    if let Some(report) = &r.rerank {
        annotate_rerank_hits(py, &results, report)?;
    }
    dict.set_item("results", results)?;
    dict.set_item("confidence", r.confidence)?;
    let reasons: Vec<&str> = r.certainty_reasons.iter().map(|s| s.as_str()).collect();
    dict.set_item("certainty_reasons", reasons)?;

    let summary = PyDict::new(py);
    summary.set_item("top_similarity", r.retrieval_summary.top_similarity)?;
    summary.set_item("score_spread", r.retrieval_summary.score_spread)?;
    let sources: Vec<&str> = r
        .retrieval_summary
        .sources_used
        .iter()
        .map(|s| s.as_str())
        .collect();
    summary.set_item("sources_used", sources)?;
    summary.set_item("candidate_count", r.retrieval_summary.candidate_count)?;
    dict.set_item("retrieval_summary", summary)?;

    let limits = PyDict::new(py);
    limits.set_item("requested_top_k", r.retrieval_limits.requested_top_k)?;
    limits.set_item(
        "requested_candidates",
        r.retrieval_limits.requested_candidates,
    )?;
    limits.set_item("candidate_cap", r.retrieval_limits.candidate_cap)?;
    limits.set_item("fetch_k", r.retrieval_limits.fetch_k)?;
    limits.set_item("index_len", r.retrieval_limits.index_len)?;
    limits.set_item("has_post_filters", r.retrieval_limits.has_post_filters)?;
    limits.set_item("cap_bound", r.retrieval_limits.cap_bound)?;
    dict.set_item("retrieval_limits", limits)?;

    let hints_list = pyo3::types::PyList::empty(py);
    for h in &r.hints {
        let hd = PyDict::new(py);
        hd.set_item("hint_type", &h.hint_type)?;
        hd.set_item("suggestion", &h.suggestion)?;
        let entities: Vec<&str> = h.related_entities.iter().map(|s| s.as_str()).collect();
        hd.set_item("related_entities", entities)?;
        hints_list.append(hd)?;
    }
    dict.set_item("hints", hints_list)?;

    // v0.10 Item 1b (trace T08): typed search coverage.
    let coverage = PyDict::new(py);
    coverage.set_item("namespace", &r.coverage.namespace)?;
    coverage.set_item("memory_type", &r.coverage.memory_type)?;
    coverage.set_item("candidate_count", r.coverage.candidate_count)?;
    coverage.set_item("threshold_tau", r.coverage.threshold_tau)?;
    coverage.set_item("top_similarity", r.coverage.top_similarity)?;
    coverage.set_item(
        "outcome",
        match r.coverage.outcome {
            yantrikdb_core::types::CoverageOutcome::Matched => "matched",
            yantrikdb_core::types::CoverageOutcome::BelowThreshold => "below_threshold",
            yantrikdb_core::types::CoverageOutcome::NoMatchingRecord => "no_matching_record",
            // #[non_exhaustive] upstream; surface rather than crash.
            _ => "unknown",
        },
    )?;
    // v0.10 Item 2: piggyback label request (<= 2 rids worth grading,
    // never re-asked; skip by ignoring).
    let label_req: Vec<&str> = r
        .coverage
        .label_request
        .iter()
        .map(|s| s.as_str())
        .collect();
    coverage.set_item("label_request", label_req)?;
    dict.set_item("coverage", coverage)?;

    if let Some(report) = &r.rerank {
        dict.set_item("rerank", rerank_report_to_dict(py, report)?)?;
    }

    Ok(dict.into())
}

/// The rerank stage's report as a dict: `applied`, `model`,
/// `model_fingerprint`, `pool`, `scored`, `ms`, `pool_ms`, `fallback`, `hits` (one `{rid, rerank_score,
/// pre_rerank_rank}` per returned result, in result order), and `timeline` (`None`, or
/// `{trigger, window, moved}` when the timeline rule fired).
pub fn rerank_report_to_dict(
    py: Python<'_>,
    report: &yantrikdb_core::types::RerankReport,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("applied", report.applied)?;
    dict.set_item("model", &report.model)?;
    dict.set_item("model_fingerprint", &report.model_fingerprint)?;
    dict.set_item("pool", report.pool)?;
    dict.set_item("scored", report.scored)?;
    dict.set_item("ms", report.ms)?;
    dict.set_item("pool_ms", report.pool_ms)?;
    dict.set_item("fallback", &report.fallback)?;
    let hits = pyo3::types::PyList::empty(py);
    for h in &report.hits {
        let hd = PyDict::new(py);
        hd.set_item("rid", &h.rid)?;
        hd.set_item("rerank_score", h.rerank_score)?;
        hd.set_item("pre_rerank_rank", h.pre_rerank_rank)?;
        hits.append(hd)?;
    }
    dict.set_item("hits", hits)?;
    match &report.timeline {
        Some(t) => {
            let td = PyDict::new(py);
            td.set_item("trigger", &t.trigger)?;
            td.set_item("window", t.window)?;
            td.set_item("moved", t.moved)?;
            dict.set_item("timeline", td)?;
        }
        None => dict.set_item("timeline", py.None())?,
    }
    Ok(dict.into())
}

/// Copy each hit's `rerank_score` and `pre_rerank_rank` onto its result
/// dict (matched by rid), so a caller reading one result sees both.
pub fn annotate_rerank_hits(
    py: Python<'_>,
    results: &[PyObject],
    report: &yantrikdb_core::types::RerankReport,
) -> PyResult<()> {
    for obj in results {
        let d = obj.bind(py).cast::<PyDict>()?;
        let Some(rid) = d.get_item("rid")? else {
            continue;
        };
        let rid: String = rid.extract()?;
        if let Some(h) = report.hits.iter().find(|h| h.rid == rid) {
            d.set_item("rerank_score", h.rerank_score)?;
            d.set_item("pre_rerank_rank", h.pre_rerank_rank)?;
        }
    }
    Ok(())
}

/// Convert an yantrikdb-core Edge to a Python dict.
pub fn edge_to_dict(py: Python<'_>, e: &yantrikdb_core::Edge) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("edge_id", &e.edge_id)?;
    dict.set_item("src", &e.src)?;
    dict.set_item("dst", &e.dst)?;
    dict.set_item("rel_type", &e.rel_type)?;
    dict.set_item("weight", e.weight)?;
    Ok(dict.into())
}

/// Convert an yantrikdb-core Entity to a Python dict.
pub fn entity_to_dict(py: Python<'_>, e: &yantrikdb_core::Entity) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("name", &e.name)?;
    dict.set_item("entity_type", &e.entity_type)?;
    dict.set_item("first_seen", e.first_seen)?;
    dict.set_item("last_seen", e.last_seen)?;
    dict.set_item("mention_count", e.mention_count)?;
    Ok(dict.into())
}

/// Convert an yantrikdb-core DecayedMemory to a Python dict.
pub fn decayed_to_dict(py: Python<'_>, d: &yantrikdb_core::DecayedMemory) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("rid", &d.rid)?;
    dict.set_item("text", &d.text)?;
    dict.set_item("type", &d.memory_type)?;
    dict.set_item("original_importance", d.original_importance)?;
    dict.set_item("current_score", d.current_score)?;
    dict.set_item("days_since_access", d.days_since_access)?;
    Ok(dict.into())
}

/// Convert yantrikdb-core Stats to a Python dict.
pub fn stats_to_dict(py: Python<'_>, s: &yantrikdb_core::Stats) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("active_memories", s.active_memories)?;
    dict.set_item("consolidated_memories", s.consolidated_memories)?;
    dict.set_item("tombstoned_memories", s.tombstoned_memories)?;
    dict.set_item("erased_memories", s.erased_memories)?;
    dict.set_item("tombstoned_with_text", s.tombstoned_with_text)?;
    dict.set_item("erase_scrub_pending", s.erase_scrub_pending)?;
    dict.set_item("erase_wal_pending", s.erase_wal_pending)?;
    dict.set_item("archived_memories", s.archived_memories)?;
    dict.set_item("edges", s.edges)?;
    dict.set_item("entities", s.entities)?;
    dict.set_item("operations", s.operations)?;
    dict.set_item("open_conflicts", s.open_conflicts)?;
    dict.set_item("resolved_conflicts", s.resolved_conflicts)?;
    dict.set_item("pending_triggers", s.pending_triggers)?;
    dict.set_item("active_patterns", s.active_patterns)?;
    dict.set_item("scoring_cache_entries", s.scoring_cache_entries)?;
    dict.set_item("vec_index_entries", s.vec_index_entries)?;
    dict.set_item("graph_index_entities", s.graph_index_entities)?;
    dict.set_item("graph_index_edges", s.graph_index_edges)?;
    // v0.10 Item 1: status-led read path adoption surface.
    dict.set_item("status_read_policy", &s.status_read_policy)?;
    dict.set_item("superseded_records", s.superseded_records)?;
    dict.set_item(
        "superseded_served_since_boot",
        s.superseded_served_since_boot,
    )?;
    dict.set_item("recall_candidate_cap", s.recall_candidate_cap)?;
    dict.set_item(
        "recall_candidate_cap_namespace_capacity",
        s.recall_candidate_cap_namespace_capacity,
    )?;
    dict.set_item(
        "recall_candidate_cap_bound_since_boot",
        s.recall_candidate_cap_bound_since_boot,
    )?;
    dict.set_item(
        "recall_candidate_cap_bound_by_namespace_since_boot",
        &s.recall_candidate_cap_bound_by_namespace_since_boot,
    )?;
    dict.set_item(
        "recall_candidate_cap_namespace_stats_truncated_since_boot",
        s.recall_candidate_cap_namespace_stats_truncated_since_boot,
    )?;
    dict.set_item(
        "recall_stage_calls_since_boot",
        s.recall_stage_calls_since_boot,
    )?;
    dict.set_item("recall_stage_ms_since_boot", &s.recall_stage_ms_since_boot)?;
    dict.set_item("synthesis_fanout_cap", s.synthesis_fanout_cap)?;
    dict.set_item(
        "synthesis_fanout_refused_since_boot",
        s.synthesis_fanout_refused_since_boot,
    )?;
    dict.set_item(
        "synthesis_fanout_current_high_water",
        s.synthesis_fanout_current_high_water,
    )?;
    dict.set_item(
        "synthesis_fanout_sources_at_cap",
        s.synthesis_fanout_sources_at_cap,
    )?;
    dict.set_item(
        "synthesis_fanout_sources_over_cap",
        s.synthesis_fanout_sources_over_cap,
    )?;
    // v0.10 Item 4a.4: anti-laundering gate adoption surface. `mode` is
    // off|warn|enforce; `flagged` counts writes the gate would refuse under
    // enforce but allowed under warn — the migration nudge a legacy DB's
    // operator reviews before calling set_provenance_gate_mode(enforce).
    dict.set_item("provenance_gate_mode", &s.provenance_gate_mode)?;
    dict.set_item(
        "provenance_flagged_since_boot",
        s.provenance_flagged_since_boot,
    )?;
    // Claim-chain gate adoption surface: `mode` is off|shadow|enforce;
    // the map counts what `enforce` would refuse, by hop and reason.
    dict.set_item("claim_chain_gate_mode", &s.claim_chain_gate_mode)?;
    dict.set_item(
        "claim_chain_gate_suppressed_since_boot",
        &s.claim_chain_gate_suppressed_since_boot,
    )?;
    // Issue #225: the second-SQLite-library guard.
    dict.set_item("foreign_sqlite_mode", &s.foreign_sqlite_mode)?;
    dict.set_item("foreign_sqlite_supported", s.foreign_sqlite_supported)?;
    dict.set_item("foreign_sqlite_active", s.foreign_sqlite_active)?;
    dict.set_item("foreign_sqlite_tainted", s.foreign_sqlite_tainted)?;
    dict.set_item(
        "foreign_sqlite_detected_since_boot",
        s.foreign_sqlite_detected_since_boot,
    )?;
    dict.set_item(
        "foreign_sqlite_refused_since_boot",
        s.foreign_sqlite_refused_since_boot,
    )?;
    dict.set_item(
        "foreign_commits_detected_since_boot",
        s.foreign_commits_detected_since_boot,
    )?;
    dict.set_item("integrity_check_pending", s.integrity_check_pending)?;
    dict.set_item("integrity_checks_since_boot", s.integrity_checks_since_boot)?;
    dict.set_item("last_integrity_check", &s.last_integrity_check)?;
    dict.set_item("integrity_tainted", s.integrity_tainted)?;
    dict.set_item(
        "integrity_checks_unconfirmed_since_boot",
        s.integrity_checks_unconfirmed_since_boot,
    )?;
    dict.set_item("provenance_verified_records", s.provenance_verified_records)?;
    dict.set_item(
        "unverified_user_source_records",
        s.unverified_user_source_records,
    )?;
    dict.set_item("provenance_source_counts", &s.provenance_source_counts)?;
    dict.set_item("provenance_method_counts", &s.provenance_method_counts)?;
    dict.set_item("unverified_source_counts", &s.unverified_source_counts)?;
    // Embedder-window truncation surface (detector, commit 043e580) and
    // its fix half (chunked embeddings): the window in chars once probed,
    // overflows lost vs overflows chunked, and the durable window-vector
    // count that explains vec_index_entries > record count.
    dict.set_item("embedder_window_chars", s.embedder_window_chars)?;
    dict.set_item("embedder_window_persisted", s.embedder_window_persisted)?;
    dict.set_item("embedder_truncated_writes", s.embedder_truncated_writes)?;
    dict.set_item("embedder_chunked_writes", s.embedder_chunked_writes)?;
    dict.set_item("chunk_vectors", s.chunk_vectors)?;
    // C5b pollution census (0.13.1): the migration's success metric.
    dict.set_item("apostrophe_entities", s.apostrophe_entities)?;
    dict.set_item("possessive_aliases", s.possessive_aliases)?;
    Ok(dict.into())
}

/// Convert an yantrikdb-core Conflict to a Python dict.
pub fn conflict_to_dict(py: Python<'_>, c: &yantrikdb_core::Conflict) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("conflict_id", &c.conflict_id)?;
    dict.set_item("conflict_type", &c.conflict_type)?;
    dict.set_item("priority", &c.priority)?;
    dict.set_item("status", &c.status)?;
    dict.set_item("memory_a", &c.memory_a)?;
    dict.set_item("memory_b", &c.memory_b)?;
    dict.set_item("entity", &c.entity)?;
    dict.set_item("rel_type", &c.rel_type)?;
    dict.set_item("detected_at", c.detected_at)?;
    dict.set_item("detected_by", &c.detected_by)?;
    dict.set_item("detection_reason", &c.detection_reason)?;
    dict.set_item("resolved_at", c.resolved_at)?;
    dict.set_item("resolved_by", &c.resolved_by)?;
    dict.set_item("strategy", &c.strategy)?;
    dict.set_item("winner_rid", &c.winner_rid)?;
    dict.set_item("resolution_note", &c.resolution_note)?;
    Ok(dict.into())
}

/// Convert an yantrikdb-core ThinkResult to a Python dict.
pub fn think_result_to_dict(py: Python<'_>, r: &yantrikdb_core::ThinkResult) -> PyResult<PyObject> {
    let dict = PyDict::new(py);

    let triggers_list = pyo3::types::PyList::empty(py);
    for t in &r.triggers {
        let td = PyDict::new(py);
        td.set_item("trigger_type", &t.trigger_type)?;
        td.set_item("reason", &t.reason)?;
        td.set_item("urgency", t.urgency)?;
        let rids: Vec<&str> = t.source_rids.iter().map(|s| s.as_str()).collect();
        td.set_item("source_rids", rids)?;
        td.set_item("suggested_action", &t.suggested_action)?;
        let ctx = json_to_py(py, &serde_json::json!(t.context))?;
        td.set_item("context", ctx)?;
        triggers_list.append(td)?;
    }
    dict.set_item("triggers", triggers_list)?;

    dict.set_item("consolidation_count", r.consolidation_count)?;
    dict.set_item("conflicts_found", r.conflicts_found)?;
    dict.set_item("patterns_new", r.patterns_new)?;
    dict.set_item("patterns_updated", r.patterns_updated)?;
    dict.set_item("expired_triggers", r.expired_triggers)?;
    dict.set_item("personality_updated", r.personality_updated)?;
    dict.set_item("duration_ms", r.duration_ms)?;
    Ok(dict.into())
}

/// Convert an yantrikdb-core PersistedTrigger to a Python dict.
pub fn persisted_trigger_to_dict(
    py: Python<'_>,
    t: &yantrikdb_core::PersistedTrigger,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("trigger_id", &t.trigger_id)?;
    dict.set_item("trigger_type", &t.trigger_type)?;
    dict.set_item("urgency", t.urgency)?;
    dict.set_item("status", &t.status)?;
    dict.set_item("reason", &t.reason)?;
    dict.set_item("suggested_action", &t.suggested_action)?;
    let rids: Vec<&str> = t.source_rids.iter().map(|s| s.as_str()).collect();
    dict.set_item("source_rids", rids)?;
    dict.set_item("context", json_to_py(py, &t.context)?)?;
    dict.set_item("created_at", t.created_at)?;
    dict.set_item("delivered_at", t.delivered_at)?;
    dict.set_item("acknowledged_at", t.acknowledged_at)?;
    dict.set_item("acted_at", t.acted_at)?;
    dict.set_item("expires_at", t.expires_at)?;
    Ok(dict.into())
}

/// Convert an yantrikdb-core Pattern to a Python dict.
pub fn pattern_to_dict(
    py: Python<'_>,
    p: &yantrikdb_core::Pattern,
    evidence_counts: Option<(i64, i64)>,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("pattern_id", &p.pattern_id)?;
    dict.set_item("pattern_type", &p.pattern_type)?;
    dict.set_item("status", &p.status)?;
    dict.set_item("confidence", p.confidence)?;
    dict.set_item("description", &p.description)?;
    let evidence: Vec<&str> = p.evidence_rids.iter().map(|s| s.as_str()).collect();
    dict.set_item("evidence_rids", evidence)?;
    let entities: Vec<&str> = p.entity_names.iter().map(|s| s.as_str()).collect();
    dict.set_item("entity_names", entities)?;
    dict.set_item("context", json_to_py(py, &p.context)?)?;
    dict.set_item("first_seen", p.first_seen)?;
    dict.set_item("last_confirmed", p.last_confirmed)?;
    dict.set_item("occurrence_count", p.occurrence_count)?;
    // Issue #88: support counts are derived at read time.
    //   evidence_total       = support rows recorded for this pattern,
    //                          INCLUDING the ones counted as tombstoned
    //                          (it answers "how much support was there",
    //                          not "how much is alive")
    //   evidence_tombstoned  = of those, the ones whose memory is tombstoned
    //                          or gone
    //   both None            = this pattern type records no evidence and this
    //                          pattern has no evidence rows; `None` is not the
    //                          same claim as `0`.
    match evidence_counts {
        Some((total, tombstoned)) => {
            dict.set_item("evidence_total", total)?;
            dict.set_item("evidence_tombstoned", tombstoned)?;
        }
        None => {
            dict.set_item("evidence_total", py.None())?;
            dict.set_item("evidence_tombstoned", py.None())?;
        }
    }
    Ok(dict.into())
}

/// Convert an yantrikdb-core PersonalityTrait to a Python dict.
pub fn personality_trait_to_dict(
    py: Python<'_>,
    t: &yantrikdb_core::PersonalityTrait,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("trait_name", &t.trait_name)?;
    dict.set_item("score", t.score)?;
    dict.set_item("confidence", t.confidence)?;
    dict.set_item("sample_count", t.sample_count)?;
    dict.set_item("updated_at", t.updated_at)?;
    Ok(dict.into())
}

/// Convert an yantrikdb-core PersonalityProfile to a Python dict.
pub fn personality_profile_to_dict(
    py: Python<'_>,
    p: &yantrikdb_core::PersonalityProfile,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    let traits: Vec<PyObject> = p
        .traits
        .iter()
        .map(|t| personality_trait_to_dict(py, t))
        .collect::<PyResult<_>>()?;
    dict.set_item("traits", traits)?;
    dict.set_item("updated_at", p.updated_at)?;
    Ok(dict.into())
}

/// Convert serde_json::Value to Python object.
pub fn json_to_py(py: Python<'_>, val: &serde_json::Value) -> PyResult<PyObject> {
    match val {
        serde_json::Value::Null => Ok(py.None()),
        serde_json::Value::Bool(b) => Ok((*b).into_pyobject(py)?.to_owned().into_any().unbind()),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.to_owned().into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.to_owned().into_any().unbind())
            } else {
                Ok(py.None())
            }
        }
        serde_json::Value::String(s) => {
            Ok(s.as_str().into_pyobject(py)?.to_owned().into_any().unbind())
        }
        serde_json::Value::Array(arr) => {
            let list = pyo3::types::PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into())
        }
        serde_json::Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into())
        }
    }
}

/// Convert a Session to a Python dict.
pub fn session_to_dict(py: Python<'_>, s: &yantrikdb_core::Session) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("session_id", &s.session_id)?;
    dict.set_item("namespace", &s.namespace)?;
    dict.set_item("client_id", &s.client_id)?;
    dict.set_item("status", &s.status)?;
    dict.set_item("started_at", s.started_at)?;
    dict.set_item("ended_at", s.ended_at)?;
    dict.set_item("summary", &s.summary)?;
    dict.set_item("avg_valence", s.avg_valence)?;
    dict.set_item("memory_count", s.memory_count)?;
    let topics: Vec<&str> = s.topics.iter().map(|t| t.as_str()).collect();
    dict.set_item("topics", topics)?;
    dict.set_item("metadata", json_to_py(py, &s.metadata)?)?;
    Ok(dict.into())
}

/// Convert a SessionSummary to a Python dict.
pub fn session_summary_to_dict(
    py: Python<'_>,
    s: &yantrikdb_core::SessionSummary,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("session_id", &s.session_id)?;
    dict.set_item("duration_secs", s.duration_secs)?;
    dict.set_item("memory_count", s.memory_count)?;
    dict.set_item("avg_valence", s.avg_valence)?;
    let topics: Vec<&str> = s.topics.iter().map(|t| t.as_str()).collect();
    dict.set_item("topics", topics)?;
    Ok(dict.into())
}

/// Convert an EntityProfile to a Python dict.
pub fn entity_profile_to_dict(
    py: Python<'_>,
    p: &yantrikdb_core::EntityProfile,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("entity", &p.entity)?;
    dict.set_item("entity_type", &p.entity_type)?;
    dict.set_item("mention_count", p.mention_count)?;
    dict.set_item("session_count", p.session_count)?;
    let domains = pyo3::types::PyList::empty(py);
    for dc in &p.domains {
        let dd = PyDict::new(py);
        dd.set_item("domain", &dc.domain)?;
        dd.set_item("count", dc.count)?;
        domains.append(dd)?;
    }
    dict.set_item("domains", domains)?;
    dict.set_item("avg_valence", p.avg_valence)?;
    dict.set_item("valence_trend", p.valence_trend)?;
    dict.set_item("dominant_emotion", &p.dominant_emotion)?;
    dict.set_item("interaction_frequency", p.interaction_frequency)?;
    dict.set_item("last_mentioned_at", p.last_mentioned_at)?;
    dict.set_item("first_seen", p.first_seen)?;
    dict.set_item("window_days", p.window_days)?;
    Ok(dict.into())
}

/// Convert a RelationshipDepth to a Python dict.
pub fn relationship_depth_to_dict(
    py: Python<'_>,
    r: &yantrikdb_core::RelationshipDepth,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("entity", &r.entity)?;
    dict.set_item("entity_type", &r.entity_type)?;
    dict.set_item("sessions_together", r.sessions_together)?;
    dict.set_item("memories_mentioning", r.memories_mentioning)?;
    dict.set_item("avg_valence", r.avg_valence)?;
    let domains: Vec<&str> = r.domains_spanning.iter().map(|s| s.as_str()).collect();
    dict.set_item("domains_spanning", domains)?;
    let rel_types: Vec<&str> = r.relationship_types.iter().map(|s| s.as_str()).collect();
    dict.set_item("relationship_types", rel_types)?;
    dict.set_item("connection_count", r.connection_count)?;
    dict.set_item("depth_score", r.depth_score)?;
    dict.set_item("first_seen", r.first_seen)?;
    dict.set_item("last_seen", r.last_seen)?;
    dict.set_item("interaction_frequency", r.interaction_frequency)?;
    Ok(dict.into())
}

/// Convert a ReclassifyResult to a Python dict.
pub fn reclassify_result_to_dict(
    py: Python<'_>,
    r: &yantrikdb_core::ReclassifyResult,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("conflict_id", &r.conflict_id)?;
    dict.set_item("old_type", &r.old_type)?;
    dict.set_item("new_type", &r.new_type)?;
    let members = pyo3::types::PyList::empty(py);
    for m in &r.learned_members {
        let md = PyDict::new(py);
        md.set_item("token", &m.token)?;
        md.set_item("category_name", &m.category_name)?;
        md.set_item("is_new", m.is_new)?;
        members.append(md)?;
    }
    dict.set_item("learned_members", members)?;
    dict.set_item("category_created", &r.category_created)?;
    Ok(dict.into())
}

/// Convert a SubstitutionCategory to a Python dict.
pub fn substitution_category_to_dict(
    py: Python<'_>,
    c: &yantrikdb_core::SubstitutionCategory,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("id", &c.id)?;
    dict.set_item("name", &c.name)?;
    dict.set_item("conflict_mode", &c.conflict_mode)?;
    dict.set_item("status", &c.status)?;
    dict.set_item("member_count", c.member_count)?;
    dict.set_item("effective_mode", &c.effective_mode)?;
    dict.set_item("mode_source", &c.mode_source)?;
    Ok(dict.into())
}

/// Convert a SubstitutionMember to a Python dict.
pub fn substitution_member_to_dict(
    py: Python<'_>,
    m: &yantrikdb_core::SubstitutionMember,
) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    dict.set_item("id", &m.id)?;
    dict.set_item("category_name", &m.category_name)?;
    dict.set_item("token_normalized", &m.token_normalized)?;
    dict.set_item("token_display", &m.token_display)?;
    dict.set_item("confidence", m.confidence)?;
    dict.set_item("source", &m.source)?;
    dict.set_item("status", &m.status)?;
    Ok(dict.into())
}

/// Convert a Python object to serde_json::Value.
pub fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    if obj.is_none() {
        return Ok(serde_json::Value::Null);
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(serde_json::Value::Bool(b));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(serde_json::json!(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(serde_json::json!(f));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(serde_json::Value::String(s));
    }
    if let Ok(list) = obj.cast::<pyo3::types::PyList>() {
        let arr: Vec<serde_json::Value> = list
            .iter()
            .map(|item| py_to_json(&item))
            .collect::<PyResult<_>>()?;
        return Ok(serde_json::Value::Array(arr));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            map.insert(key, py_to_json(&v)?);
        }
        return Ok(serde_json::Value::Object(map));
    }
    // Fallback: convert to string
    let s = obj.str()?.to_string();
    Ok(serde_json::Value::String(s))
}
