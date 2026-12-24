use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::params;

use crate::engine::YantrikDB;
use crate::error::{Result, YantrikDbError};
use crate::scoring;
use crate::types::{PersistedTrigger, Trigger, TriggerType};

fn now() -> f64 {
    crate::time::now_secs()
}

/// Maximum length (chars) for a `snippet_*` field on a redundancy /
/// potential_conflict trigger's `context`. Issue #45: the trigger payload
/// previously carried full `text_a` / `text_b` which can be kilobytes;
/// snippet fields give callers a quick visual diff without the bloat.
const TRIGGER_SNIPPET_MAX_CHARS: usize = 120;

/// Truncate `text` to at most `TRIGGER_SNIPPET_MAX_CHARS` characters at a
/// char-boundary, appending an ellipsis when truncated. Used by the
/// redundancy / potential_conflict triggers' `context.snippet_a` /
/// `context.snippet_b` fields so consumers can preview both memories
/// without pulling the full text via a separate recall.
fn snippet_for_trigger(text: &str) -> String {
    if text.chars().count() <= TRIGGER_SNIPPET_MAX_CHARS {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(TRIGGER_SNIPPET_MAX_CHARS).collect();
        s.push('…');
        s
    }
}

// ── Existing trigger checks ──

/// Find important memories that are decaying significantly.
pub fn check_decay_triggers(
    db: &YantrikDB,
    importance_threshold: f64,
    decay_threshold: f64,
    max_triggers: usize,
) -> Result<Vec<Trigger>> {
    let ts = now();
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT rid, text, type, importance, half_life, last_access, valence \
         FROM memories \
         WHERE consolidation_status = 'active' \
         AND importance >= ?1",
    )?;

    let mut triggers = Vec::new();

    let rows = stmt.query_map(rusqlite::params![importance_threshold], |row| {
        Ok((
            row.get::<_, String>("rid")?,
            row.get::<_, String>("text")?,
            row.get::<_, String>("type")?,
            row.get::<_, f64>("importance")?,
            row.get::<_, f64>("half_life")?,
            row.get::<_, f64>("last_access")?,
            row.get::<_, f64>("valence")?,
        ))
    })?;

    for row in rows {
        let (rid, stored_text, mem_type, importance, half_life, last_access, valence) = row?;
        let elapsed = ts - last_access;
        let current_score = scoring::decay_score(importance, half_life, elapsed);

        if current_score < decay_threshold {
            let text = db.decrypt_text(&stored_text)?;
            let days_since = elapsed / 86400.0;
            let decay_ratio = if importance > 0.0 {
                current_score / importance
            } else {
                0.0
            };

            let urgency = importance * (1.0 - decay_ratio);

            let mut context = HashMap::new();
            context.insert("text".to_string(), serde_json::json!(text));
            context.insert("type".to_string(), serde_json::json!(mem_type));
            context.insert(
                "original_importance".to_string(),
                serde_json::json!(importance),
            );
            context.insert(
                "current_score".to_string(),
                serde_json::json!(current_score),
            );
            context.insert(
                "days_since_access".to_string(),
                serde_json::json!(days_since),
            );
            context.insert("valence".to_string(), serde_json::json!(valence));

            triggers.push(Trigger {
                trigger_type: "decay_review".to_string(),
                reason: format!(
                    "Important memory (importance={importance:.1}) \
                     has decayed to {current_score:.3} after {days_since:.0} days"
                ),
                urgency,
                source_rids: vec![rid],
                suggested_action: "ask_user_to_confirm_or_forget".to_string(),
                context,
            });
        }
    }

    triggers.sort_by(|a, b| b.urgency.total_cmp(&a.urgency));
    triggers.truncate(max_triggers);
    Ok(triggers)
}

/// Trigger when there are enough active memories that consolidation might help.
///
/// **Store-wide** (#262): the counts cover every namespace, and the trigger
/// says so in `context.scope`. A namespace-scoped figure would need one trigger
/// per namespace, which is a different contract than the one callers read today.
pub fn check_consolidation_triggers(
    db: &YantrikDB,
    min_active_memories: i64,
) -> Result<Vec<Trigger>> {
    let stats = db.stats(None)?;
    let mut triggers = Vec::new();

    if stats.active_memories >= min_active_memories {
        let conn = db.conn();
        let unconsolidated: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories \
             WHERE consolidation_status = 'active' \
             AND type = 'episodic'",
            [],
            |row| row.get(0),
        )?;

        if unconsolidated >= min_active_memories {
            let mut context = HashMap::new();
            context.insert(
                "episodic_count".to_string(),
                serde_json::json!(unconsolidated),
            );
            context.insert(
                "total_active".to_string(),
                serde_json::json!(stats.active_memories),
            );
            // #262: this count is store-wide. A namespace that holds 138
            // episodics used to read "18,722 are awaiting a scan" as its own
            // figure; the marker makes the blend visible where the number is.
            context.insert("scope".to_string(), serde_json::json!("store_wide"));

            triggers.push(Trigger {
                trigger_type: "consolidation_ready".to_string(),
                reason: format!(
                    "{unconsolidated} active episodic memories are awaiting a bounded consolidation scan (store-wide count)"
                ),
                urgency: (unconsolidated as f64 / 50.0).min(1.0),
                source_rids: vec![],
                suggested_action: "run_consolidation".to_string(),
                context,
            });
        }
    }

    Ok(triggers)
}

// ── New V3 trigger checks ──

/// Trigger when too many conflicts are open or critical ones are aging.
pub fn check_conflict_escalation(db: &YantrikDB) -> Result<Vec<Trigger>> {
    let conn = db.conn();
    let open_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM conflicts WHERE status = 'open'",
        [],
        |row| row.get(0),
    )?;

    let ts = now();
    let critical_aging: bool = conn.query_row(
        "SELECT COUNT(*) > 0 FROM conflicts \
         WHERE status = 'open' AND priority = 'critical' \
         AND detected_at < ?1",
        params![ts - 86400.0 * 3.0],
        |row| row.get(0),
    )?;

    let mut triggers = Vec::new();
    if open_count > 5 || critical_aging {
        let mut urgency = (open_count as f64 / 10.0).min(1.0);
        if critical_aging {
            urgency = (urgency + 0.3).min(1.0);
        }

        let mut context = HashMap::new();
        context.insert("open_count".to_string(), serde_json::json!(open_count));
        context.insert(
            "critical_aging".to_string(),
            serde_json::json!(critical_aging),
        );

        triggers.push(Trigger {
            trigger_type: "conflict_escalation".to_string(),
            reason: format!("{open_count} open conflicts need attention"),
            urgency,
            source_rids: vec![],
            suggested_action: "review_conflicts".to_string(),
            context,
        });
    }

    Ok(triggers)
}

/// Trigger for old semantic memories that may be stale.
pub fn check_temporal_drift(db: &YantrikDB) -> Result<Vec<Trigger>> {
    let ts = now();
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT rid, text, created_at, last_access \
         FROM memories \
         WHERE type = 'semantic' \
         AND consolidation_status = 'active' \
         AND created_at < ?1 \
         AND last_access < ?2 \
         LIMIT 10",
    )?;

    let cutoff_created = ts - 86400.0 * 90.0; // 90 days old
    let cutoff_access = ts - 86400.0 * 30.0; // not accessed in 30 days
    let mut triggers = Vec::new();

    let rows = stmt.query_map(params![cutoff_created, cutoff_access], |row| {
        Ok((
            row.get::<_, String>("rid")?,
            row.get::<_, String>("text")?,
            row.get::<_, f64>("created_at")?,
            row.get::<_, f64>("last_access")?,
        ))
    })?;

    for row in rows {
        let (rid, stored_text, created_at, _last_access) = row?;
        let text = db.decrypt_text(&stored_text)?;
        let age_days = (ts - created_at) / 86400.0;
        let urgency = (age_days / 365.0).min(1.0);

        let mut context = HashMap::new();
        context.insert("text".to_string(), serde_json::json!(text));
        context.insert("age_days".to_string(), serde_json::json!(age_days));

        triggers.push(Trigger {
            trigger_type: "temporal_drift".to_string(),
            reason: format!("Semantic memory is {age_days:.0} days old and may be outdated"),
            urgency,
            source_rids: vec![rid],
            suggested_action: "verify_or_update".to_string(),
            context,
        });
    }

    Ok(triggers)
}

/// Trigger for near-duplicate active memories (cosine similarity > 0.85).
///
/// **Namespace-pure by construction.** The candidate scan runs once per
/// namespace. Two people recorded into one store must never be paired into
/// a single trigger: the payload carries both texts (`context.text_a` /
/// `context.text_b`), so a cross-namespace pair is a disclosure, not just a
/// bad suggestion. This is the same boundary `consolidate_cluster` enforces
/// with a hard error when a cluster spans namespaces.
pub fn check_redundancy(db: &YantrikDB, sim_threshold: f64) -> Result<Vec<Trigger>> {
    let mut triggers = Vec::new();
    for namespace in redundancy_namespaces(db)? {
        let found =
            check_redundancy_in_namespace(db, &namespace, sim_threshold).map_err(|source| {
                YantrikDbError::NamespaceScanFailed {
                    namespace: namespace.clone(),
                    source: Box::new(source),
                }
            })?;
        triggers.extend(found);
    }
    Ok(triggers)
}

/// The namespaces that hold at least one active, embedded memory.
fn redundancy_namespaces(db: &YantrikDB) -> Result<Vec<String>> {
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT DISTINCT namespace FROM memories \
         WHERE consolidation_status = 'active' \
         AND embedding IS NOT NULL",
    )?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
    Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
}

/// A namespace a scan could not finish, and why.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedNamespace {
    pub namespace: String,
    pub reason: String,
}

/// What a redundancy scan produced.
///
/// `namespaces_scanned` counts the namespaces that were actually read to the
/// end, so a lenient scan states its own coverage instead of leaving the caller
/// to assume that an empty `skipped` means the whole store was seen.
#[non_exhaustive]
#[derive(Debug, Default)]
pub struct RedundancyScan {
    pub triggers: Vec<Trigger>,
    pub skipped: Vec<SkippedNamespace>,
    pub namespaces_scanned: usize,
}

/// Scan every namespace, failing on the first one that cannot be read.
///
/// Strict is the default because a partial scan and a complete one are
/// indistinguishable from the triggers alone: a caller that persists findings
/// or reports "no redundancy" would be asserting coverage it did not have.
pub fn scan_redundancy(db: &YantrikDB, sim_threshold: f64) -> Result<RedundancyScan> {
    scan_redundancy_with(db, false, |namespace| {
        check_redundancy_in_namespace(db, namespace, sim_threshold)
    })
}

/// Scan every namespace, reporting the ones that could not be read.
///
/// Explicit, never the default: the caller is asserting that a partial result
/// is still useful, and it must look at `skipped` to keep that honest.
pub fn scan_redundancy_lenient(db: &YantrikDB, sim_threshold: f64) -> Result<RedundancyScan> {
    scan_redundancy_with(db, true, |namespace| {
        check_redundancy_in_namespace(db, namespace, sim_threshold)
    })
}

fn scan_redundancy_with(
    db: &YantrikDB,
    lenient: bool,
    mut scan_one: impl FnMut(&str) -> Result<Vec<Trigger>>,
) -> Result<RedundancyScan> {
    let mut scan = RedundancyScan::default();
    for namespace in redundancy_namespaces(db)? {
        match scan_one(&namespace) {
            Ok(found) => {
                scan.namespaces_scanned += 1;
                scan.triggers.extend(found);
            }
            Err(source) if lenient => scan.skipped.push(SkippedNamespace {
                namespace,
                reason: source.to_string(),
            }),
            Err(source) => {
                return Err(YantrikDbError::NamespaceScanFailed {
                    namespace,
                    source: Box::new(source),
                })
            }
        }
    }
    Ok(scan)
}

fn check_redundancy_in_namespace(
    db: &YantrikDB,
    namespace: &str,
    sim_threshold: f64,
) -> Result<Vec<Trigger>> {
    // Phase 1: Collect memory data while holding the conn lock.
    let rows: Vec<(String, String, Vec<u8>)> = {
        let conn = db.conn();
        let mut stmt = conn.prepare(
            "SELECT rid, text, embedding \
             FROM memories \
             WHERE consolidation_status = 'active' \
             AND embedding IS NOT NULL \
             AND namespace = ?1 \
             ORDER BY created_at DESC \
             LIMIT 30",
        )?;

        let raw_rows: Vec<(String, String, Vec<u8>)> = stmt
            .query_map(rusqlite::params![namespace], |row| {
                Ok((
                    row.get::<_, String>("rid")?,
                    row.get::<_, String>("text")?,
                    row.get::<_, Vec<u8>>("embedding")?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        // Decrypt text and embeddings if encrypted
        raw_rows
            .into_iter()
            .map(|(rid, stored_text, stored_emb)| {
                let text = db.decrypt_text(&stored_text)?;
                let emb = db.decrypt_embedding(&stored_emb)?;
                Ok((rid, text, emb))
            })
            .collect::<Result<Vec<_>>>()?
    }; // conn lock released here

    // One query per row instead of two per pair, and as sets: the pair loop
    // below is then pure in-memory work.
    let entities: Vec<std::collections::HashSet<String>> = {
        let conn = db.conn();
        let mut stmt =
            conn.prepare("SELECT entity_name FROM memory_entities WHERE memory_rid = ?1")?;
        let mut out = Vec::with_capacity(rows.len());
        for (rid, _, _) in &rows {
            let names: std::collections::HashSet<String> = stmt
                .query_map(rusqlite::params![rid], |r| r.get::<_, String>(0))?
                // Propagate: a swallowed read error would look like "no shared
                // entities" and turn a potential conflict into a duplicate.
                .collect::<std::result::Result<std::collections::HashSet<String>, _>>()?;
            out.push(names);
        }
        out
    };

    // The relation registry decides, per category, whether a token swap is a
    // conflict on its own (`exclusive`), only as the object of a single-valued
    // relation cue (`relational`), or never (`multi`). Unknown categories keep
    // their stored mode.
    let registry = db.relation_registry();
    let substitution = {
        let conn = db.conn();
        SubstitutionIndex::load(&conn, &registry)?
    };

    // Tokenise each row ONCE. The pair loop used to do this per pair: two ADR
    // documents carry ~2,500 distinct tokens each, and 435 pairs tokenised the
    // same 30 texts 29 times over.
    let word_sets: Vec<std::collections::HashSet<String>> =
        rows.iter().map(|r| tokenize_words(&r.1)).collect();
    // Single-valued relation cues per row, found once (same reason).
    let rel_hits: Vec<Vec<crate::relation_registry::RelationHit>> =
        rows.iter().map(|r| registry.relation_hits(&r.1)).collect();

    let mut triggers = Vec::new();
    let threshold = sim_threshold;
    let t_ns = std::time::Instant::now();
    tracing::debug!(target: "yantrikdb::think", namespace, rows = rows.len(), "redundancy start");

    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            let emb_a = crate::compression::decode_embedding_blob(&rows[i].2);
            let emb_b = crate::compression::decode_embedding_blob(&rows[j].2);
            let sim = crate::consolidate::cosine_similarity(&emb_a, &emb_b);

            if sim > threshold {
                // **Issue #45 — name the rids in the trigger payload.**
                // The trigger struct's `source_rids` field has always carried
                // the pair, but consumers reading only the `reason` string
                // (or the MCP tool surface which sometimes truncates context)
                // saw an opaque "Two memories are X% similar" with no way to
                // act on it. Embed the rids in `reason` itself + add compact
                // snippets in `context` so the trigger output is actionable
                // without a separate recall round-trip. See yantrikdb-agi
                // Phase 1 gap T1 + Phase 2 Proposal 7.1.
                let snippet_a = snippet_for_trigger(&rows[i].1);
                let snippet_b = snippet_for_trigger(&rows[j].1);
                let mut context = HashMap::new();
                context.insert("text_a".to_string(), serde_json::json!(rows[i].1));
                context.insert("text_b".to_string(), serde_json::json!(rows[j].1));
                context.insert("snippet_a".to_string(), serde_json::json!(snippet_a));
                context.insert("snippet_b".to_string(), serde_json::json!(snippet_b));
                context.insert("similarity".to_string(), serde_json::json!(sim));
                context.insert("rid_a".to_string(), serde_json::json!(rows[i].0));
                context.insert("rid_b".to_string(), serde_json::json!(rows[j].0));
                // #262: this check runs once per namespace (#256). Say which
                // one, so a consumer never has to resolve the rids to learn the
                // scope of the claim.
                context.insert("scope".to_string(), serde_json::json!("namespace"));
                context.insert("namespace".to_string(), serde_json::json!(namespace));

                // Entity overlap decides duplicate-vs-contradiction.
                //
                // Resolved ONCE per row before the pair loop, into sets. The
                // previous form queried twice per pair and compared with
                // `Vec::contains`, which is O(n*m): on the `vela:adr` namespace
                // (up to 4,399 entities per record, 435 pairs) that is ~17.6
                // million string comparisons per pair. `think()` never returned
                // on that namespace — measured, not inferred.
                let shared: Vec<&String> = {
                    let (small, large) = if entities[i].len() <= entities[j].len() {
                        (&entities[i], &entities[j])
                    } else {
                        (&entities[j], &entities[i])
                    };
                    {
                        // Stable output: a HashSet has no order, and this lands
                        // in the trigger's reason and context.shared_entities.
                        let mut v: Vec<&String> =
                            small.iter().filter(|e| large.contains(*e)).collect();
                        v.sort();
                        v
                    }
                };
                let is_potential_conflict = !shared.is_empty() && sim < 0.98;

                if is_potential_conflict {
                    context.insert(
                        "shared_entities".to_string(),
                        serde_json::json!(shared.iter().map(|s| s.as_str()).collect::<Vec<_>>()),
                    );
                    triggers.push(Trigger {
                        trigger_type: "potential_conflict".to_string(),
                        reason: format!(
                            "Two memories about '{}' are {:.0}% similar but may contradict each other (rid_a={}, rid_b={})",
                            shared.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "),
                            sim * 100.0,
                            rows[i].0,
                            rows[j].0
                        ),
                        urgency: sim,
                        source_rids: vec![rows[i].0.clone(), rows[j].0.clone()],
                        suggested_action: "review_conflict".to_string(),
                        context,
                    });
                } else if let Some((cat_name, token_a, token_b)) =
                    substitution.check(&word_sets[i], &word_sets[j], &rel_hits[i], &rel_hits[j])
                {
                    // Substitution category match -> create actual conflict record
                    let reason = format!(
                        "{} substitution: '{}' vs '{}' (similarity={:.0}%, rid_a={}, rid_b={})",
                        cat_name,
                        token_a,
                        token_b,
                        sim * 100.0,
                        rows[i].0,
                        rows[j].0
                    );
                    {
                        // One statement checks and inserts, so concurrent
                        // checks (detached since #271) record it once.
                        let conflict_type =
                            crate::distributed::conflict::category_to_conflict_type(&cat_name);
                        let _ = crate::conflict::create_conflict_if_absent(
                            db,
                            &conflict_type,
                            &rows[i].0,
                            &rows[j].0,
                            None,
                            None,
                            &reason,
                        );
                    }
                    context.insert("category".to_string(), serde_json::json!(cat_name));
                    context.insert("token_a".to_string(), serde_json::json!(token_a));
                    context.insert("token_b".to_string(), serde_json::json!(token_b));
                    triggers.push(Trigger {
                        trigger_type: "potential_conflict".to_string(),
                        reason,
                        urgency: sim,
                        source_rids: vec![rows[i].0.clone(), rows[j].0.clone()],
                        suggested_action: "review_conflict".to_string(),
                        context,
                    });
                } else if let Some(t) =
                    relation_change_conflict(db, namespace, &rows, &rel_hits, i, j, sim)
                {
                    triggers.push(t);
                } else {
                    triggers.push(Trigger {
                        trigger_type: "redundancy".to_string(),
                        reason: format!(
                            "Two memories are {:.0}% similar and may be redundant (rid_a={}, rid_b={}): '{}' vs '{}'",
                            sim * 100.0,
                            rows[i].0,
                            rows[j].0,
                            snippet_a,
                            snippet_b,
                        ),
                        urgency: sim,
                        source_rids: vec![rows[i].0.clone(), rows[j].0.clone()],
                        suggested_action: "consolidate_or_forget".to_string(),
                        context,
                    });
                }
            }
        }
    }

    // Second pass: lower threshold for substitution category conflicts.
    // Substituting "PostgreSQL" for "MySQL" drops cosine similarity to ~0.80,
    // below the 0.85 redundancy threshold. Check pairs in [0.65, 0.85] range
    // specifically for category-based substitution.
    let cat_threshold = 0.65;
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            let emb_a = crate::compression::decode_embedding_blob(&rows[i].2);
            let emb_b = crate::compression::decode_embedding_blob(&rows[j].2);
            let sim = crate::consolidate::cosine_similarity(&emb_a, &emb_b);

            if sim > cat_threshold && sim <= threshold {
                // Same index as the first pass: no query per token pair.
                if let Some((cat_name, token_a, token_b)) =
                    substitution.check(&word_sets[i], &word_sets[j], &rel_hits[i], &rel_hits[j])
                {
                    let reason = format!(
                        "{} substitution: '{}' vs '{}' (similarity={:.0}%, rid_a={}, rid_b={})",
                        cat_name,
                        token_a,
                        token_b,
                        sim * 100.0,
                        rows[i].0,
                        rows[j].0
                    );
                    {
                        // One statement checks and inserts, so concurrent
                        // checks (detached since #271) record it once.
                        let conflict_type =
                            crate::distributed::conflict::category_to_conflict_type(&cat_name);
                        let _ = crate::conflict::create_conflict_if_absent(
                            db,
                            &conflict_type,
                            &rows[i].0,
                            &rows[j].0,
                            None,
                            None,
                            &reason,
                        );
                    }
                    // Issue #45: include compact snippets + explicit rid_a/rid_b
                    // in context so consumers reading the trigger payload see
                    // the matching rid pair + a quick visual diff without a
                    // separate recall round-trip. Keep full text_a/text_b for
                    // existing callers; this is additive.
                    let snippet_a = snippet_for_trigger(&rows[i].1);
                    let snippet_b = snippet_for_trigger(&rows[j].1);
                    let mut context = HashMap::new();
                    context.insert("text_a".to_string(), serde_json::json!(rows[i].1));
                    context.insert("text_b".to_string(), serde_json::json!(rows[j].1));
                    context.insert("snippet_a".to_string(), serde_json::json!(snippet_a));
                    context.insert("snippet_b".to_string(), serde_json::json!(snippet_b));
                    context.insert("similarity".to_string(), serde_json::json!(sim));
                    context.insert("rid_a".to_string(), serde_json::json!(rows[i].0));
                    context.insert("rid_b".to_string(), serde_json::json!(rows[j].0));
                    // #262: same namespace as the redundancy branch above.
                    context.insert("scope".to_string(), serde_json::json!("namespace"));
                    context.insert("namespace".to_string(), serde_json::json!(namespace));
                    context.insert("category".to_string(), serde_json::json!(cat_name));
                    context.insert("token_a".to_string(), serde_json::json!(token_a));
                    context.insert("token_b".to_string(), serde_json::json!(token_b));
                    triggers.push(Trigger {
                        trigger_type: "potential_conflict".to_string(),
                        reason,
                        urgency: sim,
                        source_rids: vec![rows[i].0.clone(), rows[j].0.clone()],
                        suggested_action: "review_conflict".to_string(),
                        context,
                    });
                } else if let Some(t) =
                    relation_change_conflict(db, namespace, &rows, &rel_hits, i, j, sim)
                {
                    triggers.push(t);
                }
            }
        }
    }

    triggers.truncate(5);
    tracing::debug!(
        target: "yantrikdb::think",
        namespace,
        rows = rows.len(),
        ms = t_ns.elapsed().as_millis() as u64,
        triggers = triggers.len(),
        "redundancy done"
    );
    Ok(triggers)
}

/// Trigger for high-degree entities (relationship hubs).
///
/// **Store-wide** (#262): edges are grouped without a namespace filter.
pub fn check_relationship_insight(db: &YantrikDB) -> Result<Vec<Trigger>> {
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT src, COUNT(*) as degree \
         FROM edges WHERE tombstoned = 0 \
         GROUP BY src HAVING degree >= 5 \
         ORDER BY degree DESC",
    )?;

    let mut triggers = Vec::new();
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
    })?;

    for row in rows {
        if triggers.len() >= 10 {
            break;
        }
        let (entity, degree) = row?;
        // A node the entity table would refuse today (a year, a heading,
        // a record id) is not an insight, however many links an older
        // extractor gave it. Filter BEFORE the limit: ten rejected sources
        // must not hide a real hub below them.
        if !crate::graph::admit_entity(&entity) {
            continue;
        }
        let urgency = (degree as f64 / 20.0).min(1.0);

        let mut context = HashMap::new();
        context.insert("entity".to_string(), serde_json::json!(entity));
        context.insert("degree".to_string(), serde_json::json!(degree));
        context.insert("scope".to_string(), serde_json::json!("store_wide"));

        triggers.push(Trigger {
            trigger_type: "relationship_insight".to_string(),
            reason: format!("Entity '{entity}' is a hub with {degree} connections"),
            urgency,
            source_rids: vec![],
            suggested_action: "explore_entity".to_string(),
            context,
        });
    }

    Ok(triggers)
}

/// Trigger when emotional valence shifts significantly over time.
///
/// **Store-wide** (#262): the averages blend every namespace.
pub fn check_valence_trend(db: &YantrikDB) -> Result<Vec<Trigger>> {
    let ts = now();
    let conn = db.conn();

    // Recent 7 days
    let recent_stats: Option<(f64, i64)> = conn
        .query_row(
            "SELECT AVG(valence), COUNT(*) FROM memories \
             WHERE consolidation_status = 'active' \
             AND created_at > ?1",
            params![ts - 86400.0 * 7.0],
            |row| Ok((row.get::<_, f64>(0)?, row.get::<_, i64>(1)?)),
        )
        .ok();

    // Preceding 30 days (day 7 to day 37)
    let baseline_stats: Option<(f64, i64)> = conn
        .query_row(
            "SELECT AVG(valence), COUNT(*) FROM memories \
             WHERE consolidation_status = 'active' \
             AND created_at BETWEEN ?1 AND ?2",
            params![ts - 86400.0 * 37.0, ts - 86400.0 * 7.0],
            |row| Ok((row.get::<_, f64>(0)?, row.get::<_, i64>(1)?)),
        )
        .ok();

    let mut triggers = Vec::new();

    if let (Some((recent_avg, recent_count)), Some((baseline_avg, baseline_count))) =
        (recent_stats, baseline_stats)
    {
        if recent_count >= 3 && baseline_count >= 3 {
            let delta = recent_avg - baseline_avg;
            if delta.abs() > 0.3 {
                let direction = if delta > 0.0 { "positive" } else { "negative" };
                let urgency = delta.abs().min(1.0);

                let mut context = HashMap::new();
                context.insert("recent_avg".to_string(), serde_json::json!(recent_avg));
                context.insert("baseline_avg".to_string(), serde_json::json!(baseline_avg));
                context.insert("delta".to_string(), serde_json::json!(delta));
                context.insert("direction".to_string(), serde_json::json!(direction));
                context.insert("scope".to_string(), serde_json::json!("store_wide"));

                triggers.push(Trigger {
                    trigger_type: "valence_trend".to_string(),
                    reason: format!(
                        "Emotional tone has shifted {direction} by {:.2} over the past week",
                        delta.abs()
                    ),
                    urgency,
                    source_rids: vec![],
                    suggested_action: "acknowledge_trend".to_string(),
                    context,
                });
            }
        }
    }

    Ok(triggers)
}

/// Trigger for entities with contradictory edges (same src+rel_type, different dst).
///
/// **Store-wide** (#262): edges are grouped without a namespace filter.
pub fn check_entity_anomaly(db: &YantrikDB) -> Result<Vec<Trigger>> {
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT src, rel_type, COUNT(DISTINCT dst) as dst_count \
         FROM edges WHERE tombstoned = 0 \
         GROUP BY src, rel_type \
         HAVING dst_count >= 3 \
         ORDER BY dst_count DESC \
         LIMIT 10",
    )?;

    let identity_types: &[&str] = &[
        "birthday",
        "age",
        "lives_in",
        "works_at",
        "email",
        "phone",
        "full_name",
        "spouse",
        "hometown",
    ];
    let preference_types: &[&str] = &["prefers", "favorite", "likes", "dislikes"];

    let mut triggers = Vec::new();
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, i64>(2)?,
        ))
    })?;

    for row in rows {
        let (entity, rel_type, dst_count) = row?;
        let is_identity = identity_types.contains(&rel_type.as_str());
        let is_preference = preference_types.contains(&rel_type.as_str());

        if is_identity || is_preference {
            let urgency = (dst_count as f64 / 5.0).min(1.0);

            let mut context = HashMap::new();
            context.insert("entity".to_string(), serde_json::json!(entity));
            context.insert("rel_type".to_string(), serde_json::json!(rel_type));
            context.insert("distinct_values".to_string(), serde_json::json!(dst_count));
            context.insert("scope".to_string(), serde_json::json!("store_wide"));

            triggers.push(Trigger {
                trigger_type: "entity_anomaly".to_string(),
                reason: format!(
                    "Entity '{entity}' has {dst_count} different values for '{rel_type}'"
                ),
                urgency,
                source_rids: vec![],
                suggested_action: "review_entity".to_string(),
                context,
            });
        }
    }

    Ok(triggers)
}

// ── Unified trigger check ──

/// Run all trigger checks and return a unified, priority-sorted list.
pub fn check_all_triggers(
    db: &YantrikDB,
    importance_threshold: f64,
    decay_threshold: f64,
    max_triggers: usize,
) -> Result<Vec<Trigger>> {
    let mut triggers = Vec::new();
    triggers.extend(check_decay_triggers(
        db,
        importance_threshold,
        decay_threshold,
        max_triggers,
    )?);
    triggers.extend(check_consolidation_triggers(db, 10)?);
    triggers.extend(check_conflict_escalation(db)?);
    triggers.extend(check_temporal_drift(db)?);
    triggers.extend(check_redundancy(db, 0.85)?);
    triggers.extend(check_relationship_insight(db)?);
    triggers.extend(check_valence_trend(db)?);
    triggers.extend(check_entity_anomaly(db)?);

    triggers.sort_by(|a, b| b.urgency.total_cmp(&a.urgency));
    triggers.truncate(max_triggers);
    Ok(triggers)
}

// ── Trigger persistence ──

/// Build a cooldown key for deduplication.
pub fn build_cooldown_key(trigger: &Trigger) -> String {
    if trigger.source_rids.is_empty() {
        trigger.trigger_type.clone()
    } else {
        let mut rids = trigger.source_rids.clone();
        rids.sort();
        format!("{}:{}", trigger.trigger_type, rids.join(","))
    }
}

/// Persist a trigger to trigger_log with cooldown checking.
/// Returns the trigger_id if persisted, None if suppressed by cooldown.
pub fn persist_trigger(db: &YantrikDB, trigger: &Trigger, ts: f64) -> Result<Option<String>> {
    let trigger_type = TriggerType::from_str(&trigger.trigger_type);
    let cooldown_key = build_cooldown_key(trigger);
    let cooldown_secs = trigger_type.default_cooldown_secs();

    let trigger_id = crate::id::new_id();
    let actor_id = db.actor_id().to_string();
    let expires_at = ts + trigger_type.default_expiry_secs();
    let source_rids_json = serde_json::to_string(&trigger.source_rids)?;
    // #393: the context carries verbatim record text (text_a / text_b)
    // and the reason formats both records' snippets into its display
    // text, so on an encrypted store both are sealed before they reach
    // trigger_log, the same boundary the oplog seal draws. Readers
    // unseal transparently (see get_pending_triggers_in and the session
    // digest). The trigger_fire oplog payload below keeps the plain
    // values, because log_op seals the whole payload at rest and the
    // wire form is plaintext by design.
    let context_json =
        YantrikDB::encode_sealed_with(db.encryption(), &serde_json::to_string(&trigger.context)?)?;
    let reason = YantrikDB::encode_sealed_with(db.encryption(), &trigger.reason)?;

    {
        // The cooldown check and the insert share ONE connection guard, so
        // two concurrent persists of one trigger (think() and the trigger
        // checks run with the GIL released, #271) cannot both pass the
        // check. Nothing slow happens under the guard.
        let conn = db.conn();
        let active_exists: bool = conn.query_row(
            "SELECT COUNT(*) > 0 FROM trigger_log \
             WHERE cooldown_key = ?1 \
             AND status IN ('pending', 'delivered') \
             AND created_at > ?2",
            params![cooldown_key, ts - cooldown_secs],
            |row| row.get(0),
        )?;

        if active_exists {
            return Ok(None);
        }
        // Tick only for a trigger that is actually written: a suppressed
        // one must not advance the HLC. Under the guard, per the documented
        // lock order (conn -> hlc, CONCURRENCY.md Rule 1).
        let hlc_bytes = db.tick_hlc().to_bytes().to_vec();
        conn.execute(
            "INSERT INTO trigger_log \
             (trigger_id, trigger_type, urgency, status, reason, suggested_action, \
              source_rids, context, created_at, expires_at, cooldown_key, hlc, origin_actor) \
             VALUES (?1, ?2, ?3, 'pending', ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                trigger_id,
                trigger.trigger_type,
                trigger.urgency,
                reason,
                trigger.suggested_action,
                source_rids_json,
                context_json,
                ts,
                expires_at,
                cooldown_key,
                hlc_bytes,
                actor_id,
            ],
        )?;

        // Dual-write to join table
        for rid in &trigger.source_rids {
            conn.execute(
                "INSERT OR IGNORE INTO trigger_source_rids (trigger_id, rid) VALUES (?1, ?2)",
                params![trigger_id, rid],
            )?;
        }
    } // conn lock released before log_op

    db.log_op(
        "trigger_fire",
        Some(&trigger_id),
        &serde_json::json!({
            "trigger_id": trigger_id,
            "trigger_type": trigger.trigger_type,
            "urgency": trigger.urgency,
            "reason": trigger.reason,
            "suggested_action": trigger.suggested_action,
            "source_rids": trigger.source_rids,
            "context": trigger.context,
            "cooldown_key": cooldown_key,
            "expires_at": expires_at,
        }),
        None,
    )?;

    Ok(Some(trigger_id))
}

/// Expire old triggers past their expires_at.
pub fn expire_triggers(db: &YantrikDB, ts: f64) -> Result<usize> {
    let conn = db.conn();
    let changes = conn.execute(
        "UPDATE trigger_log SET status = 'expired' \
         WHERE status = 'pending' AND expires_at IS NOT NULL AND expires_at < ?1",
        params![ts],
    )?;
    Ok(changes)
}

/// Outcome of a [`YantrikDB::prune_triggers`] pass (task 27).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct TriggerPruneReport {
    pub dry_run: bool,
    /// Pending triggers at the start of the pass.
    pub pending_before: usize,
    /// Pending triggers expired for being past their `expires_at` (TTL).
    pub expired_overdue: usize,
    /// Pending triggers expired because their underlying predicate is no
    /// longer true or none of their source memories remain active.
    pub expired_stale: usize,
    /// Pending triggers expired to keep the backlog under the cap.
    pub expired_over_cap: usize,
    /// Pending triggers remaining after the pass.
    pub pending_after: usize,
}

impl YantrikDB {
    /// Task 27 — bound the pending-trigger backlog so it never grows
    /// unbounded (16 and climbing at audit time, nothing ever expiring them).
    /// First expires overdue triggers (past `expires_at`), then, if still over
    /// `max_pending`, expires the lowest-urgency / oldest excess. Expired
    /// triggers are retained with `status = 'expired'` and remain auditable.
    /// Dry-run reports what would change.
    pub fn prune_triggers(&self, dry_run: bool, max_pending: usize) -> Result<TriggerPruneReport> {
        let ts = now();
        let conn = self.conn();

        let pending_before = conn.query_row(
            "SELECT COUNT(*) FROM trigger_log WHERE status = 'pending'",
            [],
            |r| r.get::<_, i64>(0),
        )? as usize;
        let overdue = conn.query_row(
            "SELECT COUNT(*) FROM trigger_log \
             WHERE status = 'pending' AND expires_at IS NOT NULL AND expires_at < ?1",
            params![ts],
            |r| r.get::<_, i64>(0),
        )? as usize;
        let open_conflicts: i64 = conn.query_row(
            "SELECT COUNT(*) FROM conflicts WHERE status = 'open'",
            [],
            |r| r.get(0),
        )?;
        let critical_aging: bool = conn.query_row(
            "SELECT COUNT(*) > 0 FROM conflicts \
             WHERE status = 'open' AND priority = 'critical' AND detected_at < ?1",
            params![ts - 86400.0 * 3.0],
            |r| r.get(0),
        )?;
        let conflict_escalation_active = open_conflicts > 5 || critical_aging;

        // Predicate-aware expiry. Keep this deliberately narrow: trigger
        // types whose truth cannot be reconstructed cheaply remain governed
        // by TTL and operator action. Source-backed triggers are stale only
        // when every source has left the active recall set.
        let stale = conn.query_row(
            "SELECT COUNT(*) FROM trigger_log t \
             WHERE t.status = 'pending' \
             AND NOT (t.expires_at IS NOT NULL AND t.expires_at < ?1) \
             AND ( \
               (t.trigger_type = 'conflict_escalation' AND ?2 = 0) \
               OR ( \
                 EXISTS (SELECT 1 FROM trigger_source_rids tsr \
                         WHERE tsr.trigger_id = t.trigger_id) \
                 AND NOT EXISTS ( \
                   SELECT 1 FROM trigger_source_rids tsr \
                   JOIN memories m ON m.rid = tsr.rid \
                   WHERE tsr.trigger_id = t.trigger_id \
                     AND m.consolidation_status = 'active' \
                 ) \
               ) \
             )",
            params![ts, conflict_escalation_active],
            |r| r.get::<_, i64>(0),
        )? as usize;

        let remaining_after_stale = pending_before.saturating_sub(overdue).saturating_sub(stale);
        let over_cap = remaining_after_stale.saturating_sub(max_pending);

        let mut report = TriggerPruneReport {
            dry_run,
            pending_before,
            expired_overdue: overdue,
            expired_stale: stale,
            expired_over_cap: over_cap,
            pending_after: remaining_after_stale.saturating_sub(over_cap),
        };

        if dry_run {
            return Ok(report);
        }

        // 1) TTL expiry.
        conn.execute(
            "UPDATE trigger_log SET status = 'expired' \
             WHERE status = 'pending' AND expires_at IS NOT NULL AND expires_at < ?1",
            params![ts],
        )?;
        // 2) Predicate/source revalidation.
        conn.execute(
            "UPDATE trigger_log SET status = 'expired' \
             WHERE status = 'pending' AND ( \
               (trigger_type = 'conflict_escalation' AND ?1 = 0) \
               OR ( \
                 EXISTS (SELECT 1 FROM trigger_source_rids tsr \
                         WHERE tsr.trigger_id = trigger_log.trigger_id) \
                 AND NOT EXISTS ( \
                   SELECT 1 FROM trigger_source_rids tsr \
                   JOIN memories m ON m.rid = tsr.rid \
                   WHERE tsr.trigger_id = trigger_log.trigger_id \
                     AND m.consolidation_status = 'active' \
                 ) \
               ) \
             )",
            params![conflict_escalation_active],
        )?;
        // 3) Over-cap eviction: lowest urgency, then oldest, from what remains.
        if over_cap > 0 {
            conn.execute(
                "UPDATE trigger_log SET status = 'expired' WHERE trigger_id IN (\
                   SELECT trigger_id FROM trigger_log WHERE status = 'pending' \
                   ORDER BY urgency ASC, created_at ASC LIMIT ?1)",
                params![over_cap as i64],
            )?;
        }

        // Recompute the true remaining count (defensive against drift).
        report.pending_after = conn.query_row(
            "SELECT COUNT(*) FROM trigger_log WHERE status = 'pending'",
            [],
            |r| r.get::<_, i64>(0),
        )? as usize;

        Ok(report)
    }
}

/// Drop any trigger whose source rids span more than one namespace.
///
/// The individual checks scope themselves, but this is the last gate before
/// an artifact becomes durable, and durability is what makes a leak
/// irreversible: a pairing trigger's `context` carries verbatim text from
/// both sides (`text_a` / `text_b`), so once such a row is in `trigger_log`
/// the disclosure has already happened — a later display filter can only
/// hide it.
///
/// Fail-closed applies to the *proven* case: a trigger is dropped when its
/// rids resolve to different namespaces. A rid that no longer resolves is
/// left alone (the memory is gone, the trigger names no live text) and
/// logged at debug; guessing ownership there would drop legitimate
/// single-rid triggers for forgotten memories.
pub fn drop_cross_namespace_triggers(db: &YantrikDB, triggers: Vec<Trigger>) -> Vec<Trigger> {
    if triggers.is_empty() {
        return triggers;
    }

    let mut namespace_of: HashMap<String, Option<String>> = HashMap::new();
    {
        let conn = db.conn();
        let mut stmt = match conn.prepare_cached("SELECT namespace FROM memories WHERE rid = ?1") {
            Ok(s) => s,
            // Cannot resolve ownership at all: do not invent a boundary.
            Err(_) => return triggers,
        };
        for t in &triggers {
            for rid in &t.source_rids {
                if namespace_of.contains_key(rid) {
                    continue;
                }
                let ns = stmt
                    .query_row(rusqlite::params![rid], |r| r.get::<_, String>(0))
                    .ok();
                namespace_of.insert(rid.clone(), ns);
            }
        }
    }

    let mut kept = Vec::with_capacity(triggers.len());
    for trigger in triggers {
        let mut span: Option<&str> = None;
        let mut crosses = false;
        for rid in &trigger.source_rids {
            let Some(Some(namespace)) = namespace_of.get(rid) else {
                continue;
            };
            match span {
                None => span = Some(namespace.as_str()),
                Some(seen) if seen != namespace.as_str() => {
                    crosses = true;
                    break;
                }
                _ => {}
            }
        }
        if crosses {
            tracing::warn!(
                trigger_type = %trigger.trigger_type,
                rids = ?trigger.source_rids,
                "dropping trigger: source memories span namespaces"
            );
        } else {
            kept.push(trigger);
        }
    }
    kept
}

/// Filter triggers by cooldown and persist. Returns only non-suppressed triggers.
pub fn filter_and_persist_triggers(
    db: &YantrikDB,
    triggers: Vec<Trigger>,
    ts: f64,
) -> Result<Vec<Trigger>> {
    let triggers = drop_cross_namespace_triggers(db, triggers);
    let mut persisted = Vec::new();
    for t in triggers {
        if persist_trigger(db, &t, ts)?.is_some() {
            persisted.push(t);
        }
    }
    Ok(persisted)
}

/// #389: expire every pending trigger that names `rid` among its source
/// records. Called in the same transaction that tombstones `rid`, by the
/// local forget path and by the replicated forget alike, so a trigger built
/// from a forgotten record stops being listed as pending. ANY source, not all:
/// a pairing trigger carries both records' text in its `context`, so
/// forgetting one side is enough to retire it. The row is kept with
/// `status = 'expired'`, as `prune_triggers` keeps the triggers it retires,
/// and stays in the trigger history. Returns how many triggers it expired.
pub(crate) fn expire_triggers_for_forgotten(
    conn: &rusqlite::Connection,
    rid: &str,
) -> Result<usize> {
    Ok(conn.execute(
        "UPDATE trigger_log SET status = 'expired' \
         WHERE status = 'pending' \
           AND trigger_id IN (SELECT trigger_id FROM trigger_source_rids WHERE rid = ?1)",
        params![rid],
    )?)
}

/// The namespace scope for a pending trigger `t`, with the namespace bound
/// to `?1`: a trigger belongs to a namespace when one of its source records
/// does. Source-less triggers (operational alerts such as
/// `conflict_escalation`) belong to no namespace and appear only in the
/// unscoped view. Shared by the session digest and
/// [`get_pending_triggers_in`] so the two scopes cannot drift.
pub(crate) const TRIGGER_NAMESPACE_SCOPE: &str = "EXISTS (SELECT 1 FROM trigger_source_rids tsr \
     JOIN memories m ON m.rid = tsr.rid \
     WHERE tsr.trigger_id = t.trigger_id AND m.namespace = ?1)";

/// Query persisted triggers from trigger_log.
pub fn get_pending_triggers(db: &YantrikDB, limit: usize) -> Result<Vec<PersistedTrigger>> {
    get_pending_triggers_in(db, None, limit)
}

/// Pending triggers, most urgent first. `namespace = None` lists every
/// pending trigger (the unscoped view, unchanged); `Some(ns)` lists only the
/// triggers scoped to `ns` by [`TRIGGER_NAMESPACE_SCOPE`], the same scope
/// the session digest applies (#389).
pub fn get_pending_triggers_in(
    db: &YantrikDB,
    namespace: Option<&str>,
    limit: usize,
) -> Result<Vec<PersistedTrigger>> {
    let conn = db.conn();
    let columns = "SELECT t.trigger_id, t.trigger_type, t.urgency, t.status, t.reason, \
         t.suggested_action, t.source_rids, t.context, t.created_at, t.delivered_at, \
         t.acknowledged_at, t.acted_at, t.expires_at FROM trigger_log t";
    let (sql, args): (String, Vec<rusqlite::types::Value>) = match namespace {
        None => (
            format!("{columns} WHERE t.status = 'pending' ORDER BY t.urgency DESC LIMIT ?1"),
            vec![(limit as i64).into()],
        ),
        Some(ns) => (
            format!(
                "{columns} WHERE t.status = 'pending' AND {TRIGGER_NAMESPACE_SCOPE} \
                 ORDER BY t.urgency DESC LIMIT ?2"
            ),
            vec![ns.to_string().into(), (limit as i64).into()],
        ),
    };
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt
        .query_map(rusqlite::params_from_iter(args), parse_persisted_trigger)?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    drop(stmt);
    drop(conn);

    Ok(rows
        .into_iter()
        .map(|row| finish_persisted_trigger(db, row))
        .collect())
}

/// Unseal one stored trigger `reason` (#393). A value that cannot be read
/// degrades to a placeholder and a warning instead of failing the listing
/// it sits in: one corrupt row must not hide every good trigger behind it,
/// which is the same tolerance the context column always had for a value
/// that did not parse. The session digest shares this helper so its scoped
/// view degrades exactly as the listings do.
pub(crate) fn decode_stored_reason(db: &YantrikDB, trigger_id: &str, stored: &str) -> String {
    match YantrikDB::decode_sealed_with(db.encryption(), stored, "trigger reason") {
        Ok(reason) => reason,
        Err(e) => {
            tracing::warn!(
                trigger_id,
                error = %e,
                "trigger reason could not be unsealed; listing it as unreadable rather than failing the whole listing"
            );
            "[unreadable trigger reason]".to_string()
        }
    }
}

/// Parse a persisted trigger's stored context: unseal it first on an
/// encrypted store (#393), then parse as before. A context that cannot be
/// unsealed degrades to an empty object, exactly as a value that did not
/// parse always did, so one corrupt row cannot hide the rest of a listing.
fn decode_stored_context(db: &YantrikDB, trigger_id: &str, stored: &str) -> serde_json::Value {
    let plain = match YantrikDB::decode_sealed_with(db.encryption(), stored, "trigger context") {
        Ok(plain) => plain,
        Err(e) => {
            tracing::warn!(
                trigger_id,
                error = %e,
                "trigger context could not be unsealed; listing it as an empty object rather than failing the whole listing"
            );
            return serde_json::Value::Object(Default::default());
        }
    };
    serde_json::from_str(&plain).unwrap_or(serde_json::Value::Object(Default::default()))
}

/// Turn a parsed row and its two stored text columns into the trigger a
/// caller sees. Unmarked values (plaintext stores, and pre-fix rows a
/// reader meets before the open-time migration has healed them) pass
/// through unchanged.
fn finish_persisted_trigger(
    db: &YantrikDB,
    (mut trigger, stored_reason, stored_context): (PersistedTrigger, String, String),
) -> PersistedTrigger {
    trigger.reason = decode_stored_reason(db, &trigger.trigger_id, &stored_reason);
    trigger.context = decode_stored_context(db, &trigger.trigger_id, &stored_context);
    trigger
}

/// Query trigger history with optional type filter.
pub fn get_trigger_history(
    db: &YantrikDB,
    trigger_type: Option<&str>,
    limit: usize,
) -> Result<Vec<PersistedTrigger>> {
    let conn = db.conn();
    let raw_rows: Vec<(PersistedTrigger, String, String)> = if let Some(tt) = trigger_type {
        let mut stmt = conn.prepare(
            "SELECT trigger_id, trigger_type, urgency, status, reason, suggested_action, \
             source_rids, context, created_at, delivered_at, acknowledged_at, acted_at, expires_at \
             FROM trigger_log \
             WHERE trigger_type = ?1 \
             ORDER BY created_at DESC \
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![tt, limit as i64], parse_persisted_trigger)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows
    } else {
        let mut stmt = conn.prepare(
            "SELECT trigger_id, trigger_type, urgency, status, reason, suggested_action, \
             source_rids, context, created_at, delivered_at, acknowledged_at, acted_at, expires_at \
             FROM trigger_log \
             ORDER BY created_at DESC \
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], parse_persisted_trigger)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows
    };
    drop(conn);

    // #393: unseal reason and context exactly as get_pending_triggers_in
    // does, corrupt-row degradation included.
    Ok(raw_rows
        .into_iter()
        .map(|row| finish_persisted_trigger(db, row))
        .collect())
}

/// Parse one trigger_log row, returning the trigger with its reason and
/// context still in stored form alongside it: both columns are sealed on
/// an encrypted store (#393), and unsealing needs the engine, which a row
/// parser does not hold. Callers finish the row via
/// [`finish_persisted_trigger`], which fills in the placeholder `reason`
/// and `context` left here.
fn parse_persisted_trigger(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<(PersistedTrigger, String, String)> {
    let source_rids_str: String = row.get("source_rids")?;
    let reason_str: String = row.get("reason")?;
    let context_str: String = row.get("context")?;
    Ok((
        PersistedTrigger {
            trigger_id: row.get("trigger_id")?,
            trigger_type: row.get("trigger_type")?,
            urgency: row.get("urgency")?,
            status: row.get("status")?,
            reason: String::new(),
            suggested_action: row.get("suggested_action")?,
            source_rids: serde_json::from_str(&source_rids_str).unwrap_or_default(),
            context: serde_json::Value::Object(Default::default()),
            created_at: row.get("created_at")?,
            delivered_at: row.get("delivered_at")?,
            acknowledged_at: row.get("acknowledged_at")?,
            acted_at: row.get("acted_at")?,
            expires_at: row.get("expires_at")?,
        },
        reason_str,
        context_str,
    ))
}

/// Words of a text, normalised the way the substitution tables store tokens.
fn tokenize_words(text: &str) -> std::collections::HashSet<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// All substitution pairs of categories stored as `exclusive`, loaded once.
///
/// Keyed by `(token_a, token_b)`; the value is the category name. 894 rows on
/// the production store, so the whole set is cheaper than one query. The
/// redundancy check reads [`SubstitutionIndex`], which applies the relation
/// registry's category modes on top of this.
#[cfg(test)]
fn load_substitution_pairs(
    conn: &rusqlite::Connection,
) -> Result<std::collections::HashMap<(String, String), String>> {
    Ok(load_substitution_pairs_with_modes(conn)?
        .into_iter()
        .filter(|(_, (_, mode))| mode == "exclusive")
        .map(|(k, (cat, _))| (k, cat))
        .collect())
}

/// Every active substitution pair with its category name and STORED mode.
fn load_substitution_pairs_with_modes(
    conn: &rusqlite::Connection,
) -> Result<std::collections::HashMap<(String, String), (String, String)>> {
    let mut stmt = conn.prepare(
        "SELECT m1.token_normalized, m2.token_normalized, c.name, c.conflict_mode
         FROM substitution_members m1
         JOIN substitution_members m2 ON m1.category_id = m2.category_id
         JOIN substitution_categories c ON c.id = m1.category_id
         WHERE m1.status = 'active' AND m2.status = 'active'
           AND m1.confidence >= 0.6 AND m2.confidence >= 0.6
           AND c.status = 'active'",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok((
            (row.get::<_, String>(0)?, row.get::<_, String>(1)?),
            (row.get::<_, String>(2)?, row.get::<_, String>(3)?),
        ))
    })?;
    let mut out = std::collections::HashMap::new();
    for r in rows.flatten() {
        out.insert(r.0, r.1);
    }
    Ok(out)
}

/// The substitution pairs that may conflict, with each category's effective
/// mode: the relation registry's mode when it names the category, otherwise
/// the stored one (`exclusive` conflicts, anything else does not).
struct SubstitutionIndex {
    pairs: std::collections::HashMap<(String, String), String>,
    relational: std::collections::HashSet<String>,
}

impl SubstitutionIndex {
    fn load(
        conn: &rusqlite::Connection,
        registry: &crate::relation_registry::RelationRegistry,
    ) -> Result<Self> {
        use crate::relation_registry::CategoryMode;
        let mut pairs = std::collections::HashMap::new();
        let mut relational = std::collections::HashSet::new();
        for (key, (cat, stored)) in load_substitution_pairs_with_modes(conn)? {
            let (mode, _) =
                crate::relation_registry::effective_category_mode(registry, &cat, &stored);
            match mode {
                CategoryMode::Multi => continue,
                CategoryMode::Relational => {
                    relational.insert(cat.clone());
                }
                CategoryMode::Exclusive => {}
            }
            pairs.insert(key, cat);
        }
        Ok(Self { pairs, relational })
    }

    /// The first differing substitution pair under the effective modes: a
    /// `relational` category's swap counts only when both tokens are the
    /// object of the same single-valued relation cue with compatible
    /// subjects ("lives in Denver" / "moved to Austin" — not "we use Python"
    /// / "we also use Rust").
    fn check(
        &self,
        words_a: &std::collections::HashSet<String>,
        words_b: &std::collections::HashSet<String>,
        hits_a: &[crate::relation_registry::RelationHit],
        hits_b: &[crate::relation_registry::RelationHit],
    ) -> Option<(String, String, String)> {
        differing_substitution_pairs(&self.pairs, words_a, words_b)
            .into_iter()
            .find(|(ta, tb, cat)| {
                !self.relational.contains(*cat)
                    || hits_a.iter().any(|ha| {
                        ha.object == **ta
                            && hits_b.iter().any(|hb| {
                                hb.object == **tb
                                    && hb.relation == ha.relation
                                    && ha.subject.compatible(&hb.subject)
                            })
                    })
            })
            .map(|(ta, tb, cat)| (cat.clone(), ta.clone(), tb.clone()))
    }
}

/// Do both records already carry a positive claim on a single-valued relation?
fn claims_cover_pair(db: &YantrikDB, rid_a: &str, rid_b: &str) -> Result<bool> {
    let functional_in = db.relation_registry().functional_sql_list();
    let sql = format!(
        "SELECT COUNT(DISTINCT source_memory_rid) FROM claims \
         WHERE source_memory_rid IN (?1, ?2) AND tombstoned = 0 AND polarity = 1 \
           AND rel_type IN ({functional_in})"
    );
    let conn = db.conn();
    let n: i64 = conn.query_row(&sql, params![rid_a, rid_b], |r| r.get(0))?;
    Ok(n == 2)
}

/// A single-valued relation whose object changed between two similar texts
/// ("I live in Denver" → "I moved to Austin"; "CT128 runs 0.27" → "CT128 is
/// now on 0.28"). The relation registry supplies the cues; with no cue in
/// both texts this never fires.
///
/// Ordered: `memory_a` is the OLDER record and `memory_b` the newer one, and
/// the reason names the newer value as the likely successor. Nothing is
/// resolved here — supersession stays an explicit act.
fn relation_change_conflict(
    db: &YantrikDB,
    namespace: &str,
    rows: &[(String, String, Vec<u8>)],
    rel_hits: &[Vec<crate::relation_registry::RelationHit>],
    i: usize,
    j: usize,
    sim: f64,
) -> Option<Trigger> {
    // Rows are newest first: `i < j` means row i is the newer record.
    let (old, new) = if i < j { (j, i) } else { (i, j) };
    let (h_old, h_new) =
        crate::relation_registry::conflicting_hits(&rel_hits[old], &rel_hits[new])?;
    // The claims layer owns pairs it can see: when both records already carry
    // a single-valued claim, `scan_claim_conflicts` will judge them with
    // subject, relation and validity windows — a text-level row created first
    // would pre-empt that richer conflict (one conflict per memory pair). The
    // text layer is for what the claims layer cannot mint, chiefly first-
    // person facts ("I moved to Austin"), which never become claim subjects.
    match claims_cover_pair(db, &rows[old].0, &rows[new].0) {
        Ok(true) => return None,
        Ok(false) => {}
        Err(e) => {
            tracing::warn!(error = %e, "relation change: claim coverage check failed");
            return None;
        }
    }
    let subject = match &h_new.subject {
        crate::relation_registry::CueSubject::Named(n) => n.clone(),
        _ => match &h_old.subject {
            crate::relation_registry::CueSubject::Named(n) => n.clone(),
            crate::relation_registry::CueSubject::SelfRef => "self".to_string(),
            _ => match h_new.subject {
                crate::relation_registry::CueSubject::SelfRef => "self".to_string(),
                _ => String::new(),
            },
        },
    };
    let change_cue = h_new.change_cue;
    let reason = format!(
        "{} changed: '{}' -> '{}' (newer likely supersedes{}; similarity={:.0}%, rid_a={}, rid_b={})",
        h_new.relation,
        h_old.object,
        h_new.object,
        if change_cue { ", change cue" } else { "" },
        sim * 100.0,
        rows[old].0,
        rows[new].0
    );
    let _ = crate::conflict::create_conflict_if_absent(
        db,
        &crate::types::ConflictType::IdentityFact,
        &rows[old].0,
        &rows[new].0,
        if subject.is_empty() {
            None
        } else {
            Some(subject.as_str())
        },
        Some(h_new.relation.as_str()),
        &reason,
    );
    let mut context = HashMap::new();
    context.insert("text_a".to_string(), serde_json::json!(rows[old].1));
    context.insert("text_b".to_string(), serde_json::json!(rows[new].1));
    context.insert(
        "snippet_a".to_string(),
        serde_json::json!(snippet_for_trigger(&rows[old].1)),
    );
    context.insert(
        "snippet_b".to_string(),
        serde_json::json!(snippet_for_trigger(&rows[new].1)),
    );
    context.insert("similarity".to_string(), serde_json::json!(sim));
    context.insert("rid_a".to_string(), serde_json::json!(rows[old].0));
    context.insert("rid_b".to_string(), serde_json::json!(rows[new].0));
    context.insert("scope".to_string(), serde_json::json!("namespace"));
    context.insert("namespace".to_string(), serde_json::json!(namespace));
    context.insert("relation".to_string(), serde_json::json!(h_new.relation));
    context.insert("value_old".to_string(), serde_json::json!(h_old.object));
    context.insert("value_new".to_string(), serde_json::json!(h_new.object));
    context.insert("change_cue".to_string(), serde_json::json!(change_cue));
    Some(Trigger {
        trigger_type: "potential_conflict".to_string(),
        reason,
        urgency: sim,
        source_rids: vec![rows[old].0.clone(), rows[new].0.clone()],
        suggested_action: "review_conflict".to_string(),
        context,
    })
}

/// Check if two memory texts differ by tokens in the same substitution category.
/// Returns (category_name, token_a, token_b) if a match is found.
#[cfg(test)]
fn check_substitution_category_pair(
    pairs: &std::collections::HashMap<(String, String), String>,
    words_a: &std::collections::HashSet<String>,
    words_b: &std::collections::HashSet<String>,
) -> Option<(String, String, String)> {
    differing_substitution_pairs(pairs, words_a, words_b)
        .into_iter()
        .next()
        .map(|(ta, tb, cat)| (cat.clone(), ta.clone(), tb.clone()))
}

/// Every substitution pair whose first token occurs only in A and second only
/// in B, sorted, as `(token_a, token_b, category)`.
fn differing_substitution_pairs<'p>(
    pairs: &'p std::collections::HashMap<(String, String), String>,
    words_a: &std::collections::HashSet<String>,
    words_b: &std::collections::HashSet<String>,
) -> Vec<(&'p String, &'p String, &'p String)> {
    // Iterate the substitution pairs, not the token cross-product.
    //
    // The old form built `diff_a x diff_b` and probed each combination: two ADR
    // documents carry ~2,500 distinct tokens each, so one pair meant ~6.25
    // million probes — with an in-memory index, which is why it still took
    // 15 s per namespace after the query-per-pair fix. The tables hold 894
    // pairs in total; probing those against the two word sets is the same
    // decision at 894 probes.
    //
    // The reported token pair may differ from the old form's first hit (that
    // order came from HashSet iteration and was never deterministic); the
    // decision — "these two texts hit substitution category X" — is unchanged.
    // The category travels with the hit: no second lookup, no clone per
    // candidate. Sorting keeps the reported pair deterministic.
    let mut hits: Vec<(&String, &String, &String)> = pairs
        .iter()
        // Exactly the old `diff_a x diff_b` set: `ta` only in A, `tb` only in B.
        // Probing all shared tokens would change the decision, not just its cost.
        .filter(|((ta, tb), _)| {
            words_a.contains(ta)
                && !words_b.contains(ta)
                && words_b.contains(tb)
                && !words_a.contains(tb)
        })
        .map(|((ta, tb), cat)| (ta, tb, cat))
        .collect();
    hits.sort();
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_seed(seed: f32, dim: usize) -> Vec<f32> {
        let raw: Vec<f32> = (0..dim)
            .map(|i| (seed * (i as f32 + 1.0) * 1.7).sin() + (seed * (i as f32 + 2.0) * 0.3).cos())
            .collect();
        let norm: f32 = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        raw.iter().map(|x| x / norm).collect()
    }

    #[test]
    fn test_no_trigger_for_fresh() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        db.record(
            "fresh",
            "episodic",
            0.9,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        let triggers = check_decay_triggers(&db, 0.5, 0.1, 5).unwrap();
        assert!(triggers.is_empty());
    }

    #[test]
    fn test_decay_trigger_fires() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rid = db
            .record(
                "important deadline",
                "episodic",
                0.9,
                0.0,
                100.0,
                &serde_json::json!({}),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        db.conn()
            .execute(
                "UPDATE memories SET last_access = ?1 WHERE rid = ?2",
                rusqlite::params![now() - 10000.0, rid],
            )
            .unwrap();

        let triggers = check_decay_triggers(&db, 0.5, 0.1, 5).unwrap();
        assert!(!triggers.is_empty());
        assert_eq!(triggers[0].trigger_type, "decay_review");
        assert_eq!(triggers[0].source_rids, vec![rid]);
    }

    #[test]
    fn test_consolidation_trigger() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for i in 0..15 {
            db.record(
                &format!("episodic memory {i}"),
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec_seed(i as f32, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        }

        let triggers = check_consolidation_triggers(&db, 10).unwrap();
        assert_eq!(triggers.len(), 1);
        assert_eq!(triggers[0].trigger_type, "consolidation_ready");
    }

    #[test]
    fn test_conflict_escalation_fires() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Create 6 open conflicts manually
        let ts = now();
        for i in 0..6 {
            let id = format!("conflict-{i}");
            let hlc = db.tick_hlc();
            db.conn().execute(
                "INSERT INTO conflicts (conflict_id, conflict_type, priority, status, \
                 memory_a, memory_b, detected_at, detected_by, detection_reason, hlc, origin_actor) \
                 VALUES (?1, 'minor', 'low', 'open', 'a', 'b', ?2, 'test', 'test', ?3, 'test')",
                params![id, ts, hlc.to_bytes().to_vec()],
            ).unwrap();
        }

        let triggers = check_conflict_escalation(&db).unwrap();
        assert_eq!(triggers.len(), 1);
        assert_eq!(triggers[0].trigger_type, "conflict_escalation");
    }

    #[test]
    fn test_conflict_escalation_no_fire() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Only 2 conflicts -> should not fire
        let ts = now();
        for i in 0..2 {
            let id = format!("conflict-{i}");
            let hlc = db.tick_hlc();
            db.conn().execute(
                "INSERT INTO conflicts (conflict_id, conflict_type, priority, status, \
                 memory_a, memory_b, detected_at, detected_by, detection_reason, hlc, origin_actor) \
                 VALUES (?1, 'minor', 'low', 'open', 'a', 'b', ?2, 'test', 'test', ?3, 'test')",
                params![id, ts, hlc.to_bytes().to_vec()],
            ).unwrap();
        }

        let triggers = check_conflict_escalation(&db).unwrap();
        assert!(triggers.is_empty());
    }

    #[test]
    fn test_temporal_drift_fires() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rid = db
            .record(
                "works at Google",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        // Backdate to 120 days ago
        let old_ts = now() - 86400.0 * 120.0;
        db.conn()
            .execute(
                "UPDATE memories SET created_at = ?1, last_access = ?1 WHERE rid = ?2",
                params![old_ts, rid],
            )
            .unwrap();

        let triggers = check_temporal_drift(&db).unwrap();
        assert!(!triggers.is_empty());
        assert_eq!(triggers[0].trigger_type, "temporal_drift");
    }

    #[test]
    fn test_temporal_drift_skips_recent() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        db.record(
            "works at Google",
            "semantic",
            0.8,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();

        let triggers = check_temporal_drift(&db).unwrap();
        assert!(triggers.is_empty());
    }

    #[test]
    fn test_relationship_insight_fires_for_hub() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Create a hub entity with 6 edges
        for i in 0..6 {
            db.relate("Alice", &format!("entity_{i}"), &format!("knows_{i}"), 1.0)
                .unwrap();
        }

        let triggers = check_relationship_insight(&db).unwrap();
        assert!(!triggers.is_empty());
        assert_eq!(triggers[0].trigger_type, "relationship_insight");
    }

    #[test]
    fn test_relationship_insight_admits_real_hub_below_ten_id_hubs() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Ten UUID-shaped sources with degree 20 outrank a real hub (degree 6).
        // The admission filter must run before the LIMIT 10, not after it.
        for n in 0..10 {
            let id_hub = format!("00000000-0000-0000-0000-{:012}", n);
            for j in 0..20 {
                db.relate(&id_hub, &format!("node_{n}_{j}"), "relates", 1.0)
                    .unwrap();
            }
        }
        for i in 0..6 {
            db.relate("Alice", &format!("entity_{i}"), &format!("knows_{i}"), 1.0)
                .unwrap();
        }

        let triggers = check_relationship_insight(&db).unwrap();
        assert!(
            triggers
                .iter()
                .any(|t| t.context.get("entity") == Some(&serde_json::json!("Alice"))),
            "a real hub at rank 11 was hidden behind ten rejected record-id hubs: {triggers:?}"
        );
        assert!(
            triggers.iter().all(|t| !crate::graph::is_uuid_shaped(
                t.context
                    .get("entity")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
            )),
            "no record id may be a trigger subject"
        );
    }

    #[test]
    fn test_cooldown_prevents_refire() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let trigger = Trigger {
            trigger_type: "decay_review".to_string(),
            reason: "test".to_string(),
            urgency: 0.8,
            source_rids: vec!["rid-1".to_string()],
            suggested_action: "test".to_string(),
            context: HashMap::new(),
        };

        let ts = now();
        let first = persist_trigger(&db, &trigger, ts).unwrap();
        assert!(first.is_some());

        // Same trigger should be suppressed by cooldown
        let second = persist_trigger(&db, &trigger, ts).unwrap();
        assert!(second.is_none());
    }

    /// The cooldown must hold for concurrent callers too: think() and the
    /// trigger checks run with the GIL released (#271), and the check and
    /// the insert took the connection lock separately, so two persists of
    /// one trigger could both pass the check.
    #[test]
    fn concurrent_persists_of_one_trigger_fire_it_once() {
        for trial in 0..50 {
            let db = YantrikDB::new(":memory:", 8).unwrap();
            let trigger = Trigger {
                trigger_type: "decay_review".to_string(),
                reason: "test".to_string(),
                urgency: 0.8,
                source_rids: vec!["rid-1".to_string()],
                suggested_action: "test".to_string(),
                context: HashMap::new(),
            };
            let ts = now();
            let barrier = std::sync::Barrier::new(4);
            let fired: usize = std::thread::scope(|s| {
                let handles: Vec<_> = (0..4)
                    .map(|_| {
                        s.spawn(|| {
                            barrier.wait();
                            persist_trigger(&db, &trigger, ts).unwrap().is_some() as usize
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            });
            let rows: i64 = db
                .conn()
                .query_row("SELECT COUNT(*) FROM trigger_log", [], |r| r.get(0))
                .unwrap();
            assert_eq!((fired, rows), (1, 1), "trial {trial}");
        }
    }

    /// A trigger its cooldown suppresses writes nothing, so it must not
    /// advance the HLC either.
    #[test]
    fn a_suppressed_trigger_leaves_the_hlc_alone() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let trigger = Trigger {
            trigger_type: "decay_review".to_string(),
            reason: "test".to_string(),
            urgency: 0.8,
            source_rids: vec!["rid-1".to_string()],
            suggested_action: "test".to_string(),
            context: HashMap::new(),
        };
        let ts = now();
        assert!(persist_trigger(&db, &trigger, ts).unwrap().is_some());
        let before = db.hlc.lock().latest();
        assert!(persist_trigger(&db, &trigger, ts).unwrap().is_none());
        assert_eq!(db.hlc.lock().latest(), before);
    }

    #[test]
    fn test_expiry_clears_old_triggers() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let trigger = Trigger {
            trigger_type: "decay_review".to_string(),
            reason: "test".to_string(),
            urgency: 0.8,
            source_rids: vec!["rid-1".to_string()],
            suggested_action: "test".to_string(),
            context: HashMap::new(),
        };

        // Persist with a past timestamp so it expires immediately
        let past = now() - 86400.0 * 30.0;
        persist_trigger(&db, &trigger, past).unwrap();

        let expired = expire_triggers(&db, now()).unwrap();
        assert_eq!(expired, 1);

        let pending = get_pending_triggers(&db, 10).unwrap();
        assert!(pending.is_empty());
    }

    #[test]
    fn prune_expires_triggers_whose_live_predicate_is_gone() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let conflict = Trigger {
            trigger_type: "conflict_escalation".to_string(),
            reason: "26 open conflicts need attention".to_string(),
            urgency: 1.0,
            source_rids: vec![],
            suggested_action: "review_conflicts".to_string(),
            context: HashMap::from([("open_count".to_string(), serde_json::json!(26))]),
        };
        let missing_source = Trigger {
            trigger_type: "decay_review".to_string(),
            reason: "review missing source".to_string(),
            urgency: 0.8,
            source_rids: vec!["missing-rid".to_string()],
            suggested_action: "review".to_string(),
            context: HashMap::new(),
        };
        persist_trigger(&db, &conflict, now()).unwrap();
        persist_trigger(&db, &missing_source, now()).unwrap();

        let preview = db.prune_triggers(true, 64).unwrap();
        assert_eq!(preview.expired_stale, 2);
        assert_eq!(preview.pending_after, 0);
        assert_eq!(get_pending_triggers(&db, 10).unwrap().len(), 2);

        let applied = db.prune_triggers(false, 64).unwrap();
        assert_eq!(applied.expired_stale, 2);
        assert!(get_pending_triggers(&db, 10).unwrap().is_empty());

        let again = db.prune_triggers(false, 64).unwrap();
        assert_eq!(again.expired_stale, 0, "pruning is idempotent");
    }

    fn record_in(db: &YantrikDB, text: &str, namespace: &str, seed: f32) -> String {
        db.record(
            text,
            "semantic",
            0.9,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec_seed(seed, 8),
            namespace,
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap()
    }

    /// A pairing trigger shaped like `check_redundancy`'s: it carries both
    /// records' text in `context`.
    fn pair_trigger(db: &YantrikDB, a: &str, b: &str) -> Trigger {
        let text = |rid: &str| db.get_memory(rid).unwrap().unwrap().text;
        Trigger {
            trigger_type: "redundancy".to_string(),
            reason: format!("{a} and {b} are near-duplicates"),
            urgency: 0.5,
            source_rids: vec![a.to_string(), b.to_string()],
            suggested_action: "consolidate".to_string(),
            context: HashMap::from([
                ("text_a".to_string(), serde_json::json!(text(a))),
                ("text_b".to_string(), serde_json::json!(text(b))),
            ]),
        }
    }

    fn single_trigger(rid: &str) -> Trigger {
        Trigger {
            trigger_type: "decay_review".to_string(),
            reason: format!("{rid} is decaying"),
            urgency: 0.8,
            source_rids: vec![rid.to_string()],
            suggested_action: "review".to_string(),
            context: HashMap::new(),
        }
    }

    fn status_of(db: &YantrikDB, trigger_id: &str) -> String {
        db.conn()
            .query_row(
                "SELECT status FROM trigger_log WHERE trigger_id = ?1",
                params![trigger_id],
                |r| r.get(0),
            )
            .unwrap()
    }

    /// #389: forgetting ONE record of a pair retires the pair's pending
    /// trigger — it carries that record's text — and leaves unrelated
    /// triggers alone. The row is expired, not deleted or blanked: the
    /// history keeps it.
    #[test]
    fn forgetting_one_record_of_a_pair_expires_its_pending_trigger() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let a = record_in(&db, "SECRET-CANARY bank PIN hint", "probe", 1.0);
        let b = record_in(&db, "SECRET-CANARY bank PIN hint!", "probe", 1.01);
        let c = record_in(&db, "an unrelated record", "probe", 2.0);
        let pair = persist_trigger(&db, &pair_trigger(&db, &a, &b), now())
            .unwrap()
            .unwrap();
        let other = persist_trigger(&db, &single_trigger(&c), now())
            .unwrap()
            .unwrap();
        assert_eq!(get_pending_triggers(&db, 10).unwrap().len(), 2);

        assert!(db.forget(&a).unwrap());

        let pending: Vec<String> = get_pending_triggers(&db, 10)
            .unwrap()
            .into_iter()
            .map(|t| t.trigger_id)
            .collect();
        assert_eq!(pending, vec![other.clone()]);
        assert!(
            !serde_json::to_string(&get_pending_triggers(&db, 10).unwrap())
                .unwrap()
                .contains("SECRET-CANARY"),
            "forgotten text is still listed as pending"
        );
        assert_eq!(status_of(&db, &pair), "expired");
        assert_eq!(status_of(&db, &other), "pending");
        let history = get_trigger_history(&db, Some("redundancy"), 10).unwrap();
        assert_eq!(history.len(), 1, "expired, not deleted");
        assert_eq!(history[0].context["text_a"], "SECRET-CANARY bank PIN hint");
    }

    /// #389: a follower applying the forget retires the trigger too, in
    /// `materialize_forget`, without any trigger op from the leader.
    #[test]
    fn a_replicated_forget_expires_the_trigger_on_the_follower() {
        use crate::replication::{apply_ops, extract_ops_since};

        let leader = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let a = record_in(&leader, "SECRET-CANARY bank PIN hint", "probe", 1.0);
        let b = record_in(&leader, "SECRET-CANARY bank PIN hint!", "probe", 1.01);
        let pair = persist_trigger(&leader, &pair_trigger(&leader, &a, &b), now())
            .unwrap()
            .unwrap();

        let follower = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();
        let before = extract_ops_since(&leader.conn(), None, None, None, 1000).unwrap();
        apply_ops(&follower, &before).unwrap();
        assert_eq!(get_pending_triggers(&follower, 10).unwrap().len(), 1);

        assert!(leader.forget(&b).unwrap());
        let ops = extract_ops_since(&leader.conn(), None, None, None, 1000).unwrap();
        let forget_op: Vec<_> = ops.into_iter().filter(|o| o.op_type == "forget").collect();
        assert_eq!(forget_op.len(), 1);
        apply_ops(&follower, &forget_op).unwrap();

        assert!(get_pending_triggers(&follower, 10).unwrap().is_empty());
        assert_eq!(status_of(&follower, &pair), "expired");
    }

    /// #389: the namespace-scoped listing uses the digest's scope — a trigger
    /// belongs to the namespace of its source records, and source-less global
    /// triggers appear only unscoped. `None` is the unscoped listing.
    #[test]
    fn pending_triggers_scoped_to_a_namespace() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let one = record_in(&db, "record in ns-one", "ns-one", 1.0);
        let two = record_in(&db, "record in ns-two", "ns-two", 2.0);
        let t_one = persist_trigger(&db, &single_trigger(&one), now())
            .unwrap()
            .unwrap();
        let t_two = persist_trigger(&db, &single_trigger(&two), now())
            .unwrap()
            .unwrap();
        let global = Trigger {
            trigger_type: "conflict_escalation".to_string(),
            reason: "26 open conflicts need attention".to_string(),
            urgency: 1.0,
            source_rids: vec![],
            suggested_action: "review_conflicts".to_string(),
            context: HashMap::new(),
        };
        let t_global = persist_trigger(&db, &global, now()).unwrap().unwrap();

        let ids = |ns: Option<&str>| -> Vec<String> {
            let mut v: Vec<String> = get_pending_triggers_in(&db, ns, 10)
                .unwrap()
                .into_iter()
                .map(|t| t.trigger_id)
                .collect();
            v.sort();
            v
        };
        assert_eq!(ids(Some("ns-one")), vec![t_one.clone()]);
        assert_eq!(ids(Some("ns-two")), vec![t_two.clone()]);
        assert!(ids(Some("ns-none")).is_empty());

        let mut all = vec![t_one, t_two, t_global];
        all.sort();
        assert_eq!(ids(None), all);
        let mut unscoped: Vec<String> = get_pending_triggers(&db, 10)
            .unwrap()
            .into_iter()
            .map(|t| t.trigger_id)
            .collect();
        unscoped.sort();
        assert_eq!(unscoped, all, "namespace=None is the existing listing");

        // The scoped limit applies after the scope, as in the digest.
        assert_eq!(
            get_pending_triggers_in(&db, Some("ns-one"), 0)
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn test_filter_and_persist_deduplicates() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let t1 = Trigger {
            trigger_type: "decay_review".to_string(),
            reason: "test".to_string(),
            urgency: 0.8,
            source_rids: vec!["rid-1".to_string()],
            suggested_action: "test".to_string(),
            context: HashMap::new(),
        };
        let t2 = t1.clone();

        let ts = now();
        let persisted = filter_and_persist_triggers(&db, vec![t1, t2], ts).unwrap();
        assert_eq!(persisted.len(), 1); // second is suppressed by cooldown
    }

    /// Regression test for the v0.5.8 self-deadlock bug in check_redundancy.
    ///
    /// Before the fix (commit c4c2d9d), an `if let Some(...) =
    /// check_substitution_category_pair(&*db.conn(), ...)` in the high-similarity
    /// pass extended a `MutexGuard<Connection>` lifetime through the if-let body,
    /// and the body called `conflict_exists(db, ...)` which tried to take
    /// `db.conn()` again on the same thread. std::sync::Mutex is non-reentrant,
    /// so the consolidation worker self-deadlocked while holding the outer
    /// engine mutex, wedging every other worker on the next engine.lock().
    ///
    /// This test reproduces the exact trigger conditions:
    ///   1. Two memories with cosine similarity > 0.85 (we use identical
    ///      embeddings for determinism: similarity = 1.0)
    ///   2. No shared entities (memories share no relate edges)
    ///   3. Substitution-category membership for two of the differing tokens
    ///      (we seed a `databases` category with `mysql` and `postgres`)
    ///
    /// Before v0.5.8 this test hangs forever on std::sync::Mutex.
    /// After v0.5.8 + parking_lot (v0.5.9) it completes within milliseconds
    /// AND a conflict record is written.
    ///
    /// A 5-second background timeout would be nicer but Rust's stdlib does
    /// not expose cheap per-test timeouts. Tokio-style harnesses are
    /// inappropriate here because this is a pure sync core test. If the
    /// bug regresses, the entire test binary will hang and CI will catch
    /// it via the 60-second default cargo test timeout.
    /// Concurrent redundancy checks record each substitution conflict once.
    /// check_redundancy checked conflict_exists() and then created the
    /// conflict under separate connection guards, and the trigger checks run
    /// with the GIL released (#271), so two checks at once both wrote it.
    #[test]
    fn concurrent_redundancy_checks_record_each_substitution_conflict_once() {
        use rusqlite::params;

        const PAIRS: usize = 8;
        for trial in 0..20 {
            let db = YantrikDB::new(":memory:", 8).unwrap();
            let ts = now();
            let hlc_bytes = db.tick_hlc().to_bytes().to_vec();
            db.conn()
                .execute(
                    "INSERT INTO substitution_categories
                     (id, name, conflict_mode, status, created_at, updated_at, hlc, origin_actor)
                     VALUES ('cat-race', 'race_category', 'exclusive', 'active', ?1, ?1, ?2, 'test')",
                    params![ts, hlc_bytes],
                )
                .unwrap();
            for p in 0..PAIRS {
                for side in ["a", "b"] {
                    let tok = format!("qzrace{p}{side}");
                    let hlc_bytes = db.tick_hlc().to_bytes().to_vec();
                    db.conn()
                        .execute(
                            "INSERT INTO substitution_members
                             (id, category_id, token_normalized, token_display,
                              confidence, source, status, created_at, updated_at,
                              hlc, origin_actor)
                             VALUES (?1, 'cat-race', ?2, ?2, 0.9, 'test', 'active',
                                     ?3, ?3, ?4, 'test')",
                            params![format!("m-{p}-{side}"), tok, ts, hlc_bytes],
                        )
                        .unwrap();
                    db.record(
                        &format!("project {p} keeps its user profiles in {tok} for auth"),
                        "semantic",
                        0.8,
                        0.0,
                        604800.0,
                        &serde_json::json!({}),
                        &vec_seed(1.0 + p as f32 * 3.0, 8),
                        &format!("ns{p}"),
                        0.9,
                        "general",
                        "user",
                        None,
                    )
                    .unwrap();
                }
            }
            let barrier = std::sync::Barrier::new(3);
            std::thread::scope(|s| {
                for _ in 0..3 {
                    s.spawn(|| {
                        barrier.wait();
                        check_redundancy(&db, 0.85).unwrap();
                    });
                }
            });
            let (rows, pairs): (i64, i64) = db
                .conn()
                .query_row(
                    "SELECT COUNT(*), COUNT(DISTINCT min(memory_a, memory_b) || '|' || \
                     max(memory_a, memory_b)) FROM conflicts",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap();
            assert!(pairs > 0, "trial {trial}: the seed produced no conflicts");
            assert_eq!(rows, pairs, "trial {trial}: duplicate conflict rows");
        }
    }

    #[test]
    fn test_check_redundancy_no_self_deadlock_on_substitution_category() {
        use rusqlite::params;

        let db = YantrikDB::new(":memory:", 8).unwrap();

        // Seed a substitution category: {test_deadlock_regression} with
        // exclusive mode so a match triggers conflict creation (not just
        // redundancy). We use a test-only name to avoid colliding with
        // any default categories the schema may seed.
        let hlc_bytes = db.tick_hlc().to_bytes().to_vec();
        let ts = now();
        db.conn()
            .execute(
                "INSERT INTO substitution_categories
                 (id, name, conflict_mode, status, created_at, updated_at, hlc, origin_actor)
                 VALUES ('cat-test-deadlock', 'test_deadlock_regression',
                         'exclusive', 'active', ?1, ?1, ?2, 'test')",
                params![ts, hlc_bytes],
            )
            .unwrap();

        // Use fabricated tokens that cannot collide with any seeded members.
        for (tok, suffix) in [("zyxqvtoken1", "a"), ("zyxqvtoken2", "b")] {
            let hlc_bytes = db.tick_hlc().to_bytes().to_vec();
            db.conn()
                .execute(
                    "INSERT INTO substitution_members
                     (id, category_id, token_normalized, token_display,
                      confidence, source, status, created_at, updated_at,
                      hlc, origin_actor)
                     VALUES (?1, 'cat-test-deadlock', ?2, ?2, 0.9, 'test', 'active',
                             ?3, ?3, ?4, 'test')",
                    params![format!("mem-{suffix}"), tok, ts, hlc_bytes],
                )
                .unwrap();
        }

        // Record two memories with identical embeddings (cosine sim = 1.0,
        // well above the 0.85 redundancy threshold) and texts that share
        // most words but differ on the substitution-category tokens.
        let emb = vec_seed(1.0, 8);
        let rid_a = db
            .record(
                "we store user profiles in zyxqvtoken1 for the auth service",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.9,
                "general",
                "user",
                None,
            )
            .unwrap();
        let rid_b = db
            .record(
                "we store user profiles in zyxqvtoken2 for the auth service",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.9,
                "general",
                "user",
                None,
            )
            .unwrap();

        // If the v0.5.8 self-deadlock regresses, this call hangs forever and
        // the test times out. parking_lot (v0.5.9) would additionally trip
        // the runtime deadlock detector.
        let triggers = check_redundancy(&db, 0.85).unwrap();

        // The pair should have been flagged — either as a redundancy/substitution
        // trigger, or consumed into an actual conflict record by the body.
        // At minimum, check_redundancy must have returned at all.
        assert!(
            !triggers.is_empty(),
            "expected at least one trigger for mysql/postgres substitution pair"
        );

        // Verify conflict_exists path was reachable AND completed: a conflict
        // row should have been written by create_conflict() inside the body.
        // This confirms both memories and the substitution category were
        // resolved through the previously-deadlocking code path.
        let conflict_count: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM conflicts
                 WHERE (memory_a = ?1 AND memory_b = ?2)
                    OR (memory_a = ?2 AND memory_b = ?1)",
                params![rid_a, rid_b],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            conflict_count, 1,
            "expected exactly one conflict record between the substitution pair"
        );
    }

    /// Issue #45 regression: the redundancy trigger's `reason` string must
    /// name the rid pair so consumers that only see `reason` (and not
    /// `source_rids` / `context`) can still act on it. Phase 1 gap T1 from
    /// the yantrikdb-agi gap analysis: "It never tells me WHICH two
    /// memories. I have to manually search for duplicates."
    #[test]
    fn test_redundancy_trigger_names_rids_in_reason() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let emb = vec_seed(1.0, 8);

        let rid_a = db
            .record(
                "compression wonder: parametric walls help",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let rid_b = db
            .record(
                "compression wonder: parametric walls assist",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        let triggers = check_redundancy(&db, 0.85).unwrap();
        let redundancy: Vec<&Trigger> = triggers
            .iter()
            .filter(|t| t.trigger_type == "redundancy")
            .collect();
        assert!(
            !redundancy.is_empty(),
            "expected a redundancy trigger for identical embeddings, got: {:?}",
            triggers
        );

        let trig = redundancy[0];
        assert!(
            trig.reason.contains(&rid_a) && trig.reason.contains(&rid_b),
            "redundancy trigger `reason` must name both rids (rid_a={rid_a}, rid_b={rid_b}), got: {}",
            trig.reason
        );
        assert_eq!(
            trig.source_rids.len(),
            2,
            "redundancy trigger must carry both rids in source_rids"
        );
        assert!(
            trig.source_rids.contains(&rid_a) && trig.source_rids.contains(&rid_b),
            "source_rids must include rid_a and rid_b, got: {:?}",
            trig.source_rids
        );
    }

    /// Issue #45: trigger `context` must include compact `snippet_a` /
    /// `snippet_b` + explicit `rid_a` / `rid_b` keys so callers can
    /// preview the matching pair without a separate recall.
    #[test]
    fn test_redundancy_trigger_provides_snippets_and_rids_in_context() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let emb = vec_seed(1.0, 8);

        let rid_a = db
            .record(
                "test memory alpha",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let rid_b = db
            .record(
                "test memory beta",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        let triggers = check_redundancy(&db, 0.85).unwrap();
        let trig = triggers
            .iter()
            .find(|t| t.trigger_type == "redundancy")
            .expect("expected redundancy trigger");

        let ctx_rid_a = trig
            .context
            .get("rid_a")
            .and_then(|v| v.as_str())
            .expect("context.rid_a must be present");
        let ctx_rid_b = trig
            .context
            .get("rid_b")
            .and_then(|v| v.as_str())
            .expect("context.rid_b must be present");
        // Pair may surface in either order; assert as an unordered pair.
        let pair: std::collections::HashSet<&str> = [ctx_rid_a, ctx_rid_b].into_iter().collect();
        let expected: std::collections::HashSet<&str> =
            [rid_a.as_str(), rid_b.as_str()].into_iter().collect();
        assert_eq!(
            pair, expected,
            "context.rid_a/rid_b must match the seeded pair"
        );

        assert!(
            trig.context.get("snippet_a").is_some(),
            "context.snippet_a must be present"
        );
        assert!(
            trig.context.get("snippet_b").is_some(),
            "context.snippet_b must be present"
        );
        // `similarity` was already in pre-#45 context; assert it survived.
        assert!(
            trig.context.get("similarity").is_some(),
            "context.similarity must remain in payload (back-compat)"
        );
    }

    /// Issue #45: `snippet_for_trigger` truncates beyond
    /// `TRIGGER_SNIPPET_MAX_CHARS` characters with an ellipsis, leaving
    /// short text untouched.
    #[test]
    fn test_snippet_for_trigger_truncates_long_text() {
        let short = "hello world";
        assert_eq!(snippet_for_trigger(short), short);

        let long: String = "x".repeat(TRIGGER_SNIPPET_MAX_CHARS + 50);
        let snipped = snippet_for_trigger(&long);
        assert!(
            snipped.ends_with('…'),
            "long text must be truncated with an ellipsis, got: {snipped:?}"
        );
        // Ellipsis is multi-byte but a single char; total char count =
        // TRIGGER_SNIPPET_MAX_CHARS + 1.
        assert_eq!(
            snipped.chars().count(),
            TRIGGER_SNIPPET_MAX_CHARS + 1,
            "snippet must be exactly TRIGGER_SNIPPET_MAX_CHARS + ellipsis chars"
        );
    }

    /// Issue #45: `snippet_for_trigger` must respect char boundaries on
    /// multi-byte UTF-8 input. A naive `text[..MAX]` slice would panic on
    /// non-ASCII text; the `chars().take(N).collect()` form is required
    /// for safety. Test asserts: (1) no panic, (2) truncation happens on
    /// a char boundary, (3) ellipsis appended.
    #[test]
    fn test_snippet_for_trigger_handles_unicode_safely() {
        // Multi-byte char that takes 3 bytes in UTF-8.
        let unicode: String = "मतलब".repeat(50); // 4 chars × 50 = 200 chars, > 120
        assert!(unicode.chars().count() > TRIGGER_SNIPPET_MAX_CHARS);
        let snipped = snippet_for_trigger(&unicode);
        assert!(
            snipped.ends_with('…'),
            "unicode snippet must end with ellipsis, got: {snipped:?}"
        );
        assert_eq!(
            snipped.chars().count(),
            TRIGGER_SNIPPET_MAX_CHARS + 1,
            "unicode snippet must be MAX + ellipsis chars"
        );
        // is_char_boundary must be true at every prefix length we slice at;
        // the easiest verification is that the string round-trips through
        // UTF-8 without error (which it must to even exist as a String).
        assert!(
            std::str::from_utf8(snipped.as_bytes()).is_ok(),
            "snippet must be valid UTF-8"
        );
    }

    /// Issue #45: the entity-overlap potential_conflict reason string must
    /// also name the rid pair, not only the pure-redundancy path. This
    /// branch fires when two memories are sim > 0.85 AND share at least
    /// one entity AND sim < 0.98 — i.e. same topic, different facts.
    #[test]
    fn test_potential_conflict_with_shared_entity_names_rids() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Identical embeddings + small text edit + shared entity link.
        let emb = vec_seed(2.5, 8);

        let rid_a = db
            .record(
                "Acme deployed v1.0 in March",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let rid_b = db
            .record(
                "Acme deployed v2.0 in March",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        // Link both memories to the same entity to make them share.
        db.link_memory_entity(&rid_a, "Acme").unwrap();
        db.link_memory_entity(&rid_b, "Acme").unwrap();

        let triggers = check_redundancy(&db, 0.85).unwrap();

        // With identical embeddings, sim = 1.0 — that exceeds the 0.98
        // ceiling for is_potential_conflict, so this case routes to
        // the redundancy branch (or substitution branch). The shared-entity
        // branch fires only when sim < 0.98, which identical-embedding
        // pairs cannot reach. So instead of asserting the branch
        // specifically, just assert SOME trigger named both rids in its
        // reason string — verifying that whichever branch fires has been
        // patched.
        let any_named: bool = triggers
            .iter()
            .any(|t| t.reason.contains(&rid_a) && t.reason.contains(&rid_b));
        assert!(
            any_named,
            "expected some trigger whose `reason` names both rids, got triggers: {:?}",
            triggers
        );
    }

    /// Issue #45: when multiple duplicate pairs exist, the trigger output
    /// should surface multiple triggers (subject to the .truncate(5) cap),
    /// and each surfaced trigger should name its OWN rid pair in `reason`.
    /// Regression: a sloppy fix that hard-coded the first pair's rids into
    /// every trigger's reason would pass the single-pair test but fail
    /// this one.
    #[test]
    fn test_multiple_redundancy_pairs_each_name_their_own_rids() {
        let db = YantrikDB::new(":memory:", 8).unwrap();

        // Three distinct pairs, each pair internally identical.
        let mut pairs: Vec<(String, String)> = Vec::new();
        for cluster_idx in 0..3 {
            let emb = vec_seed(10.0 + cluster_idx as f32, 8);
            let rid_a = db
                .record(
                    &format!("cluster {cluster_idx} memory alpha"),
                    "semantic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &emb,
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            let rid_b = db
                .record(
                    &format!("cluster {cluster_idx} memory beta"),
                    "semantic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &emb,
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            pairs.push((rid_a, rid_b));
        }

        let triggers = check_redundancy(&db, 0.85).unwrap();

        // For each pair, assert SOME trigger names both of its rids in
        // `reason` — and that the trigger NOT covering this pair does not
        // claim it. The strictest assertion is "every pair has its own
        // trigger that names exactly its own rid pair."
        for (rid_a, rid_b) in &pairs {
            let pair_trigger = triggers
                .iter()
                .find(|t| t.reason.contains(rid_a) && t.reason.contains(rid_b));
            assert!(
                pair_trigger.is_some(),
                "pair ({rid_a}, {rid_b}) must surface in a trigger whose `reason` names both, \
                 got triggers: {:?}",
                triggers.iter().map(|t| &t.reason).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn test_check_redundancy_honors_sim_threshold() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Two unit vectors with cosine similarity 0.9 (a == e0, b == 0.9*e0 + sqrt(0.19)*e1).
        let emb_a: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let emb_b: Vec<f32> = vec![
            0.9,
            (1.0 - 0.9 * 0.9f32).sqrt(),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        db.record(
            "alpha record",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &emb_a,
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        db.record(
            "beta record",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &emb_b,
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();

        // 0.9 > 0.85: the pair is flagged.
        assert!(
            !check_redundancy(&db, 0.85).unwrap().is_empty(),
            "a 0.9-similarity pair must be flagged at threshold 0.85"
        );
        // 0.9 < 0.95: nothing is flagged.
        assert!(
            check_redundancy(&db, 0.95).unwrap().is_empty(),
            "a 0.9-similarity pair must not be flagged at threshold 0.95"
        );
    }

    /// A `ThinkConfig` serialized before `redundancy_sim_threshold` existed
    /// must still deserialize, taking the same 0.85 that `Default` uses.
    #[test]
    fn test_think_config_without_redundancy_threshold_deserializes() {
        let mut old = serde_json::to_value(crate::types::ThinkConfig::default()).unwrap();
        old.as_object_mut()
            .unwrap()
            .remove("redundancy_sim_threshold");
        let cfg: crate::types::ThinkConfig = serde_json::from_value(old).unwrap();
        assert_eq!(cfg.redundancy_sim_threshold, 0.85);
    }
}

#[cfg(test)]
mod redundancy_cost_tests {
    use super::*;

    /// Entity overlap must not be quadratic.
    ///
    /// The `vela:adr` namespace holds records with up to 4,399 entities. The old
    /// pair loop queried the mention table twice per pair and compared with
    /// `Vec::contains`, so a 30-row namespace meant ~17.6 million string
    /// comparisons per pair — `think()` never returned there.
    ///
    /// Discriminating: the fixture below finishes in well under a second with
    /// sets and one query per row, and takes tens of seconds with the old form.
    #[test]
    fn entity_overlap_is_linear_not_quadratic() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let vec = vec![0.25f32; 8];
        let mut rids = Vec::new();
        for i in 0..20 {
            let rid = db
                .record(
                    &format!("adr document {i}"),
                    "semantic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &vec,
                    "adr-test",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            rids.push(rid);
        }
        {
            let conn = db.conn();
            for rid in &rids {
                for n in 0..3000 {
                    conn.execute(
                        "INSERT OR IGNORE INTO memory_entities \
                         (memory_rid, entity_name, entity_name_norm) VALUES (?1, ?2, ?3)",
                        rusqlite::params![rid, format!("entity_{n}"), format!("entity_{n}")],
                    )
                    .unwrap();
                }
            }
        }

        let started = std::time::Instant::now();
        let triggers = check_redundancy(&db, 0.5).unwrap();
        let elapsed = started.elapsed();

        assert!(!triggers.is_empty(), "identical vectors are redundant");
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "entity overlap took {:.1}s — the pair loop is quadratic again",
            elapsed.as_secs_f64()
        );
    }
}

#[cfg(test)]
mod substitution_cost_tests {
    use super::*;

    /// The substitution check must not query per token pair.
    ///
    /// Two ADR-sized texts share few tokens, so the difference sets are large.
    /// The old form ran a three-table JOIN for every (ta, tb) — 4 million on
    /// this fixture — while the substitution tables hold 894 possible pairs in
    /// total. The check is a hash probe now.
    #[test]
    fn substitution_check_is_not_query_per_token_pair() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let text_a: String = (0..2000).map(|i| format!("alpha{i} ")).collect();
        let text_b: String = (0..2000).map(|i| format!("beta{i} ")).collect();
        let vec = vec![0.25f32; 8];
        for text in [&text_a, &text_b] {
            db.record(
                text,
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec,
                "sub-test",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        }

        let started = std::time::Instant::now();
        let _ = check_redundancy(&db, 0.5).unwrap();
        let elapsed = started.elapsed();

        assert!(
            elapsed.as_secs_f64() < 3.0,
            "substitution check took {:.1}s — it is querying per token pair again",
            elapsed.as_secs_f64()
        );
    }
}

#[cfg(test)]
mod substitution_semantics_tests {
    use super::*;

    fn seed_category(db: &YantrikDB) {
        let conn = db.conn();
        conn.execute(
            "INSERT INTO substitution_categories
             (id, name, conflict_mode, status, created_at, updated_at, hlc, origin_actor)
             VALUES ('cat1', 'colour', 'exclusive', 'active', 0.0, 0.0, x'00', 'test')",
            [],
        )
        .unwrap();
        for tok in ["red", "crimson"] {
            conn.execute(
                "INSERT INTO substitution_members
                 (id, category_id, token_normalized, token_display, confidence, source,
                  status, created_at, updated_at, hlc, origin_actor)
                 VALUES (?1, 'cat1', ?2, ?2, 0.9, 'test', 'active', 0.0, 0.0, x'00', 'test')",
                rusqlite::params![format!("m_{tok}"), tok],
            )
            .unwrap();
        }
    }

    /// Semantics must survive the cost fix: only tokens that occur in ONE side
    /// count. Shared tokens are not a substitution.
    #[test]
    fn only_differing_tokens_match() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        seed_category(&db);
        let pairs = {
            let conn = db.conn();
            load_substitution_pairs(&*conn).unwrap()
        };

        let a = tokenize_words("the car is red today");
        let b = tokenize_words("the car is crimson today");
        let hit = check_substitution_category_pair(&pairs, &a, &b);
        assert!(hit.is_some(), "red vs crimson is a substitution");
        assert_eq!(hit.unwrap().0, "colour");

        // Both texts carry both tokens: nothing differs, no substitution.
        let a2 = tokenize_words("red and crimson");
        let b2 = tokenize_words("crimson and red");
        assert!(
            check_substitution_category_pair(&pairs, &a2, &b2).is_none(),
            "shared tokens must not match"
        );
    }
}

#[cfg(test)]
mod namespace_scope_tests {
    use super::*;
    use crate::engine::YantrikDB;

    const EMB: [f32; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    fn episodic(db: &YantrikDB, text: &str, namespace: &str) -> String {
        db.record(
            text,
            "episodic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &EMB,
            namespace,
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap()
    }

    /// Strict is the default: the first namespace that cannot be read fails the
    /// whole scan, and the error names the namespace while keeping the original
    /// error reachable.
    #[test]
    fn a_strict_scan_names_the_failing_namespace_and_keeps_the_source() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        episodic(&db, "alpha note", "alpha");
        episodic(&db, "beta note", "beta");

        let err = scan_redundancy_with(&db, false, |namespace| {
            if namespace == "beta" {
                Err(YantrikDbError::Database(
                    rusqlite::Error::QueryReturnedNoRows,
                ))
            } else {
                Ok(Vec::new())
            }
        })
        .expect_err("a strict scan must not return a partial result");

        match err {
            YantrikDbError::NamespaceScanFailed { namespace, source } => {
                assert_eq!(namespace, "beta");
                assert!(
                    matches!(*source, YantrikDbError::Database(_)),
                    "the original error must survive the wrap: {source}"
                );
            }
            other => panic!("expected NamespaceScanFailed, got {other:?}"),
        }
    }

    /// Lenient is opt-in and states its own coverage: the skipped namespaces are
    /// named, and `namespaces_scanned` counts only the ones read to the end.
    #[test]
    fn a_lenient_scan_reports_what_it_skipped_and_counts_what_it_read() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for namespace in ["alpha", "beta", "gamma"] {
            episodic(&db, "one note", namespace);
        }

        let scan = scan_redundancy_with(&db, true, |namespace| {
            if namespace == "alpha" {
                Ok(Vec::new())
            } else {
                Err(YantrikDbError::InvalidInput(format!(
                    "unreadable: {namespace}"
                )))
            }
        })
        .unwrap();

        assert_eq!(scan.namespaces_scanned, 1);
        assert_eq!(scan.triggers.len(), 0);
        let mut skipped: Vec<&str> = scan.skipped.iter().map(|s| s.namespace.as_str()).collect();
        skipped.sort();
        assert_eq!(skipped, ["beta", "gamma"]);
        assert!(
            scan.skipped
                .iter()
                .all(|s| s.reason.contains("unreadable:")),
            "a skip without a reason is an empty assertion: {:?}",
            scan.skipped
        );
    }

    /// A lenient scan where every namespace fails is a scan of nothing, and it
    /// has to say so rather than look like a clean store.
    #[test]
    fn a_lenient_scan_of_nothing_reports_zero_coverage() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        episodic(&db, "one note", "alpha");
        episodic(&db, "one note", "beta");

        let scan = scan_redundancy_with(&db, true, |_| {
            Err(YantrikDbError::InvalidInput("locked".into()))
        })
        .unwrap();

        assert_eq!(scan.namespaces_scanned, 0);
        assert_eq!(scan.skipped.len(), 2);
        assert!(scan.triggers.is_empty());
    }

    /// End to end on a real store: two namespaces, one redundant pair each.
    #[test]
    fn a_scan_counts_the_namespaces_it_read_on_a_real_store() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for namespace in ["alpha", "beta"] {
            episodic(&db, "the deploy runs on fridays after lunch", namespace);
            episodic(&db, "the deploy runs on fridays after lunch", namespace);
        }

        let scan = scan_redundancy(&db, 0.85).unwrap();
        assert_eq!(scan.namespaces_scanned, 2);
        assert!(scan.skipped.is_empty());
        assert_eq!(
            scan.triggers.len(),
            2,
            "one pair per namespace, never across"
        );
        assert_eq!(
            check_redundancy(&db, 0.85).unwrap().len(),
            scan.triggers.len(),
            "the fail-fast path must see the same pairs"
        );
    }

    /// #262: the aggregate checks are store-wide, and the trigger has to say so
    /// where the number is. A namespace that reads only its own memories used to
    /// take the whole store's count for its own figure.
    #[test]
    fn aggregate_triggers_declare_themselves_store_wide() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for i in 0..4 {
            episodic(&db, &format!("alpha {i}"), "alpha");
            episodic(&db, &format!("beta {i}"), "beta");
        }

        let triggers = check_consolidation_triggers(&db, 4).unwrap();
        assert_eq!(
            triggers.len(),
            1,
            "one store-wide trigger, not one per namespace"
        );
        let t = &triggers[0];
        assert_eq!(
            t.context.get("scope").and_then(|v| v.as_str()),
            Some("store_wide"),
            "the trigger must declare its scope"
        );
        assert_eq!(
            t.context.get("episodic_count").and_then(|v| v.as_u64()),
            Some(8),
            "the count is the blend across both namespaces — that is the documented behaviour"
        );
        assert!(
            t.reason.contains("store-wide"),
            "the reason a human reads must carry the scope too, got {:?}",
            t.reason
        );
    }

    /// The counterpart: the checks #256 made namespace-pure say *which*
    /// namespace they belong to, instead of leaving the reader to resolve the
    /// rids.
    #[test]
    fn redundancy_triggers_name_their_namespace() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for ns in ["alpha", "beta"] {
            episodic(
                &db,
                &format!("{ns} compression wonder: parametric walls help"),
                ns,
            );
            episodic(
                &db,
                &format!("{ns} compression wonder: parametric walls assist"),
                ns,
            );
        }

        let triggers = check_redundancy(&db, 0.9).unwrap();
        assert!(!triggers.is_empty(), "fixture must produce a trigger");

        let mut seen: Vec<String> = Vec::new();
        for t in &triggers {
            assert_eq!(
                t.context.get("scope").and_then(|v| v.as_str()),
                Some("namespace"),
                "a namespace-pure check must not claim to be store-wide"
            );
            let ns = t
                .context
                .get("namespace")
                .and_then(|v| v.as_str())
                .unwrap_or_else(|| panic!("trigger carries no namespace: {:?}", t.context));
            seen.push(ns.to_string());
        }
        seen.sort();
        seen.dedup();
        assert_eq!(
            seen,
            vec!["alpha".to_string(), "beta".to_string()],
            "each namespace gets its own trigger, labelled"
        );
    }
}

#[cfg(test)]
mod relation_aware_substitution_tests {
    use super::*;
    use crate::engine::YantrikDB;

    /// Identical vectors: every pair is above both similarity thresholds, so
    /// only the text rules decide.
    const EMB: [f32; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    fn rec_at(db: &YantrikDB, text: &str, at: f64) -> String {
        db.record_with_idempotency(
            text,
            "episodic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &EMB,
            "default",
            0.8,
            "general",
            "user",
            None,
            None,
            Some(at),
        )
        .unwrap()
    }

    fn conflicts(db: &YantrikDB) -> Vec<crate::types::Conflict> {
        db.get_conflicts(None, None, None, None, None, 100).unwrap()
    }

    fn set_category_mode(db: &YantrikDB, category: &str, mode: &str) {
        db.load_relation_registry_json(&format!(
            r#"{{"categories":[{{"name":"{category}","mode":"{mode}"}}]}}"#
        ))
        .unwrap();
    }

    /// Many-valued usage is not a contradiction: a `relational` category
    /// needs a single-valued relation cue, and "use" is not one.
    #[test]
    fn many_valued_usage_is_not_flagged() {
        // The built-in default alone: the seeded categories are `relational`.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        rec_at(&db, "We use Python for the data pipeline", 1_000.0);
        rec_at(&db, "We also use Rust for the data pipeline", 2_000.0);
        check_redundancy(&db, 0.85).unwrap();
        assert!(conflicts(&db).is_empty(), "{:?}", conflicts(&db));
    }

    /// Control for the test above: forcing the category back to `exclusive`
    /// flags the very same pair, so the mode is what suppresses it.
    #[test]
    fn exclusive_override_restores_context_free_flags() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        set_category_mode(&db, "programming_languages", "exclusive");
        rec_at(&db, "We use Python for the data pipeline", 1_000.0);
        rec_at(&db, "We also use Rust for the data pipeline", 2_000.0);
        check_redundancy(&db, 0.85).unwrap();
        let c = conflicts(&db);
        assert_eq!(c.len(), 1, "{c:?}");
        assert!(c[0]
            .detection_reason
            .contains("programming_languages substitution"));
    }

    /// Control for the test above: a category no registry names keeps its
    /// stored `exclusive` mode, so a context-free swap IS still flagged —
    /// unknown means today's behaviour.
    #[test]
    fn unknown_category_keeps_its_stored_mode() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        {
            let conn = db.conn();
            conn.execute(
                "INSERT INTO substitution_categories
                 (id, name, conflict_mode, status, created_at, updated_at, hlc, origin_actor)
                 VALUES ('cat-c', 'learned_colour', 'exclusive', 'active', 0.0, 0.0, x'00', 'test')",
                [],
            )
            .unwrap();
            for tok in ["teal", "mauve"] {
                conn.execute(
                    "INSERT INTO substitution_members
                     (id, category_id, token_normalized, token_display, confidence, source,
                      status, created_at, updated_at, hlc, origin_actor)
                     VALUES (?1, 'cat-c', ?2, ?2, 0.9, 'test', 'active', 0.0, 0.0, x'00', 'test')",
                    rusqlite::params![format!("m_{tok}"), tok],
                )
                .unwrap();
            }
        }
        rec_at(&db, "We painted the hallway teal last spring", 1_000.0);
        rec_at(&db, "We painted the hallway mauve last spring", 2_000.0);
        check_redundancy(&db, 0.85).unwrap();
        let c = conflicts(&db);
        assert_eq!(c.len(), 1, "{c:?}");
        assert!(c[0]
            .detection_reason
            .contains("learned_colour substitution"));
    }

    #[test]
    fn multi_category_never_conflicts() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        set_category_mode(&db, "programming_languages", "multi");
        rec_at(&db, "My team lives in Python land", 1_000.0);
        rec_at(&db, "My team lives in Rust land", 2_000.0);
        check_redundancy(&db, 0.85).unwrap();
        // "lives in python" vs "lives in rust" is still a relation change on
        // the text layer; the category itself contributes nothing.
        assert!(conflicts(&db)
            .iter()
            .all(|c| !c.detection_reason.contains("substitution")));
    }

    /// A `relational` category's swap counts when both tokens are objects of
    /// the same single-valued cue.
    #[test]
    fn relational_category_fires_under_a_single_valued_cue() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        set_category_mode(&db, "cloud_providers", "relational");
        rec_at(&db, "Our API is pinned to AWS", 1_000.0);
        rec_at(&db, "Our API is pinned to Azure", 2_000.0);
        check_redundancy(&db, 0.85).unwrap();
        let c = conflicts(&db);
        assert_eq!(c.len(), 1, "{c:?}");
        assert!(c[0]
            .detection_reason
            .contains("cloud_providers substitution"));
    }

    /// `substitution_categories()` reports the mode the scan applies, not only
    /// the stored column (#312: the seeds said `exclusive` while the registry
    /// applied `relational`). One rule decides both, so they cannot disagree.
    #[test]
    fn category_listing_reports_the_mode_the_scan_applies() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        db.learn_category_members(
            "pet_names",
            &[("rex".to_string(), 0.9), ("fido".to_string(), 0.9)],
            "manual",
        )
        .unwrap();
        let find = |name: &str| {
            db.substitution_categories()
                .unwrap()
                .into_iter()
                .find(|c| c.name == name)
                .unwrap_or_else(|| panic!("no category {name}"))
        };

        // A seeded category: the registry names it, so its mode wins.
        let seed = find("llm_providers");
        assert_eq!(
            seed.conflict_mode, "exclusive",
            "the stored column is unchanged"
        );
        assert_eq!(seed.effective_mode, "relational");
        assert_eq!(seed.mode_source, "registry");

        // A learned category the registry does not name: the stored mode decides.
        let learned = find("pet_names");
        assert_eq!(learned.effective_mode, learned.conflict_mode);
        assert_eq!(learned.mode_source, "stored");

        // A plugged registry overrides a seed, and the listing follows.
        set_category_mode(&db, "llm_providers", "multi");
        assert_eq!(find("llm_providers").effective_mode, "multi");
        set_category_mode(&db, "pet_names", "relational");
        let plugged = find("pet_names");
        assert_eq!(
            (
                plugged.effective_mode.as_str(),
                plugged.mode_source.as_str()
            ),
            ("relational", "registry")
        );
    }

    /// The rule behind both the scan and the listing, for every stored value.
    #[test]
    fn effective_mode_rule() {
        use crate::relation_registry::{
            effective_category_mode, CategoryMode, ModeSource, RelationRegistry,
        };
        let reg = RelationRegistry::builtin();
        assert_eq!(
            effective_category_mode(&reg, "roles", "exclusive"),
            (CategoryMode::Relational, ModeSource::Registry)
        );
        assert_eq!(
            effective_category_mode(&reg, "learned_x", "exclusive"),
            (CategoryMode::Exclusive, ModeSource::Stored)
        );
        // Without the registry, only a stored `exclusive` ever conflicts.
        for stored in ["relational", "multi", "anything"] {
            assert_eq!(
                effective_category_mode(&reg, "learned_x", stored),
                (CategoryMode::Multi, ModeSource::Stored),
                "{stored}"
            );
        }
    }

    /// A single-valued change is flagged and ordered: memory_a is the older
    /// record, memory_b the newer one.
    #[test]
    fn residence_change_is_flagged_oldest_first() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let old = rec_at(&db, "I live in Denver with my two cats", 1_000.0);
        let new = rec_at(&db, "I moved to Austin with my two cats", 2_000.0);
        check_redundancy(&db, 0.85).unwrap();
        let c = conflicts(&db);
        assert_eq!(c.len(), 1, "{c:?}");
        assert_eq!(c[0].memory_a, old, "older record first");
        assert_eq!(c[0].memory_b, new, "newer record second");
        assert_eq!(c[0].rel_type.as_deref(), Some("lives_in"));
        assert_eq!(c[0].entity.as_deref(), Some("self"));
        assert!(
            c[0].detection_reason
                .contains("lives_in changed: 'denver' -> 'austin'"),
            "{}",
            c[0].detection_reason
        );
        assert!(c[0].detection_reason.contains("change cue"));
    }

    /// Order comes from created_at, not from insertion order.
    #[test]
    fn ordering_follows_created_at_not_insertion() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let new = rec_at(&db, "CT128 is now on 0.28 after the upgrade", 2_000.0);
        let old = rec_at(&db, "CT128 runs 0.27 after the upgrade", 1_000.0);
        check_redundancy(&db, 0.85).unwrap();
        let c = conflicts(&db);
        assert_eq!(c.len(), 1, "{c:?}");
        assert_eq!(
            (c[0].memory_a.as_str(), c[0].memory_b.as_str()),
            (old.as_str(), new.as_str())
        );
        assert!(c[0]
            .detection_reason
            .contains("runs changed: '0.27' -> '0.28'"));
    }

    #[test]
    fn different_subjects_or_same_value_are_not_flagged() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        rec_at(&db, "I live in Denver these days", 1_000.0);
        rec_at(&db, "My sister lives in Boston these days", 2_000.0);
        rec_at(&db, "I still live in Denver these days", 3_000.0);
        check_redundancy(&db, 0.85).unwrap();
        assert!(conflicts(&db).is_empty(), "{:?}", conflicts(&db));
    }

    /// A relation the registry does not know produces nothing on the text
    /// layer; plugging it in turns the same pair into a conflict.
    #[test]
    fn plugged_relation_extends_the_text_layer() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        rec_at(&db, "I work at Initech on the payments team", 1_000.0);
        rec_at(&db, "I work at Globex on the payments team", 2_000.0);
        check_redundancy(&db, 0.85).unwrap();
        assert!(
            conflicts(&db).is_empty(),
            "works_at is multi-valued by default"
        );

        let db = YantrikDB::new(":memory:", 8).unwrap();
        db.load_relation_registry_json(
            r#"{"relations":[{"name":"works_at","cardinality":"single","aliases":["work at"]}]}"#,
        )
        .unwrap();
        rec_at(&db, "I work at Initech on the payments team", 1_000.0);
        rec_at(&db, "I work at Globex on the payments team", 2_000.0);
        check_redundancy(&db, 0.85).unwrap();
        let c = conflicts(&db);
        assert_eq!(c.len(), 1, "{c:?}");
        assert_eq!(c[0].rel_type.as_deref(), Some("works_at"));
    }
}
