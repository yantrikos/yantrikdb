use rusqlite::params;

use crate::error::Result;
use crate::types::*;

use super::{now, YantrikDB};

/// Upper bound on memories scanned per `think()` for attribute-value claim
/// extraction (v0.7.23 prototype). Bounded so the opt-in pass stays O(1) per
/// call on large stores; recent memories are processed first.
const ATTR_CLAIM_SCAN_LIMIT: usize = 500;

/// One step in the life of a trigger.
struct TriggerStep {
    status: &'static str,
    time_column: &'static str,
    /// The states it can be taken from, as an SQL list.
    from: &'static str,
    op: &'static str,
    /// What the op calls the time.
    time_key: &'static str,
}

impl TriggerStep {
    const DELIVER: Self = Self {
        status: "delivered",
        time_column: "delivered_at",
        from: "'pending'",
        op: "trigger_deliver",
        time_key: "delivered_at",
    };
    const ACKNOWLEDGE: Self = Self {
        status: "acknowledged",
        time_column: "acknowledged_at",
        from: "'delivered'",
        op: "trigger_ack",
        time_key: "acknowledged_at",
    };
    const ACT: Self = Self {
        status: "acted",
        time_column: "acted_at",
        from: "'delivered', 'acknowledged'",
        op: "trigger_act",
        time_key: "acted_at",
    };
    const DISMISS: Self = Self {
        status: "dismissed",
        time_column: "acted_at",
        from: "'pending', 'delivered', 'acknowledged'",
        op: "trigger_dismiss",
        time_key: "dismissed_at",
    };
}

impl YantrikDB {
    // ── Cognition loop (V3) ──

    /// **v0.7.23 prototype.** Extract "<subject> is <value>" assertions from
    /// recent active memories and write them into the claim layer via
    /// [`Self::ingest_claim`], so the existing
    /// [`crate::conflict::scan_claim_conflicts`] detector fires on attribute-
    /// value updates made through the free-text `record()` path.
    ///
    /// Idempotent: `ingest_claim`'s `ON CONFLICT(src,dst,rel_type,extractor,
    /// polarity,namespace)` scoping dedups identical re-extractions, so
    /// re-running across `think()` calls does not multiply claims. Returns the
    /// number of `(subject, value)` claims ingested this pass. Best-effort per
    /// memory: a single malformed claim is skipped, not propagated.
    pub(crate) fn ingest_attribute_claims(
        &self,
        namespace: Option<&str>,
        max_memories: usize,
    ) -> Result<usize> {
        // Snapshot (rid, text, namespace) under the conn lock, then release it
        // BEFORE calling ingest_claim (which acquires the conn lock itself).
        let rows: Vec<(String, String, String)> = {
            let conn = self.conn();
            let scope = crate::conflict::and_namespace(namespace, "namespace = ?2");
            let mut stmt = conn.prepare(&format!(
                "SELECT rid, text, namespace FROM memories \
                 WHERE consolidation_status = 'active'{scope} \
                 ORDER BY created_at DESC LIMIT ?1"
            ))?;
            let args = crate::conflict::with_namespace(&[&max_memories], &namespace);
            let mapped = stmt.query_map(&*args, |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            mapped.collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut ingested = 0usize;
        for (rid, text, namespace) in rows {
            for claim in crate::cognition::attribute_claims::extract_attribute_value_claims(&text) {
                match self.ingest_claim(
                    &claim.subject,
                    &claim.rel,
                    &claim.value,
                    &namespace,
                    1,          // polarity: positive assertion
                    "asserted", // modality
                    None,       // valid_from
                    None,       // valid_to
                    "attr_value_v1",
                    Some("0.1.0"),
                    "medium",   // confidence_band
                    Some(&rid), // provenance
                    None,       // span_start
                    None,       // span_end
                    1.0,        // weight
                ) {
                    Ok(_) => ingested += 1,
                    Err(e) => tracing::warn!(
                        rid = %rid, error = %e,
                        "ingest_attribute_claims: skipped a claim"
                    ),
                }
            }
        }
        Ok(ingested)
    }

    /// Run the full cognition loop: trigger detection, conflict scanning,
    /// consolidation, and pattern mining. Returns a prioritized list of triggers
    /// and summary of actions taken.
    ///
    /// Two options limit it to one namespace: `config.consolidation_namespace`
    /// the consolidation (with its `min_active_memories` gate and scan cursor),
    /// `config.scan_namespace` the conflict scans and the trigger checks, and
    /// then no patterns are mined. The other phases are store-wide.
    #[tracing::instrument(skip(self, config))]
    pub fn think(&self, config: &ThinkConfig) -> Result<ThinkResult> {
        let start = crate::time::Instant::now();
        let ts = now();
        let consolidation_ns = config
            .consolidation_namespace
            .as_deref()
            .map(super::record::normalize_namespace);
        let scan_ns = config
            .scan_namespace
            .as_deref()
            .map(super::record::normalize_namespace);

        // Phase -1 (#95): materialize what the caller just wrote, BEFORE
        // anything reads it.
        //
        // Every phase below reads derived state — the conflict scans read
        // `claims`, consolidation reads `memory_entities`, the trigger checks
        // read `entities`. None of that exists at `record()` time any more:
        // the foreground write enqueues `OP_MATERIALIZE_RECORD_POST` and the
        // extraction runs on the background materializer pool's 100 ms idle
        // timer. So `record(); record(); think()` was a race, and the caller
        // lost it by default — the documented contradiction example returned
        // `conflicts_found: 0` immediately and `1` after a `sleep`, on
        // identical input. Draining here makes think() read a store that
        // contains the writes that preceded it, which is the contract every
        // caller already assumed it had.
        //
        // FIRST STATEMENT ON PURPOSE, and it must stay first. The drain
        // dispatches into materializers that take the conn lock, which is not
        // reentrant — running it after any phase that holds a guard would
        // deadlock. Nothing above this line takes one.
        //
        // Bounded and best-effort: `drain_materializer_backlog` caps the work
        // (see its docs for the backlog tradeoff), and a drain FAILURE must
        // not abort cognition. A store that cannot materialize is exactly a
        // store that still needs its triggers expired and its existing
        // conflicts scanned — degrading to the old racy behaviour beats
        // returning an error from a maintenance call.
        match self.drain_materializer_backlog() {
            Ok(0) => {}
            Ok(n) => tracing::debug!(applied = n, "think: drained materializer backlog"),
            Err(e) => tracing::warn!(
                error = %e,
                "think: materializer drain failed; scanning possibly-stale derived state"
            ),
        }

        // #142: `conflicts_found` used to sum only the two Phase-2 scans, but
        // Phase 1's `check_redundancy` ALSO persists conflicts (learned
        // substitution categories, via create_conflict) and returns only its
        // triggers — so a real, stored conflict reported as 0. Counting rows
        // written across the whole cycle makes the number mean "what think()
        // actually persisted", and stays correct when a fourth writer appears.
        let conflicts_before: i64 = if config.run_conflict_scan {
            self.conn()
                .query_row("SELECT COUNT(*) FROM conflicts", [], |r| r.get(0))
                .unwrap_or(0)
        } else {
            0
        };

        // Phase 0: expire old triggers.
        //
        // The count is public: it reaches the Python result dict, the CLI's
        // "Expired triggers:", the MCP tool and maintenance.think_triggers_expired.
        // It is timed separately here instead of inside the run_check! block.
        let phase_t0 = crate::time::Instant::now();
        let expired = crate::triggers::expire_triggers(self, ts)?;
        tracing::debug!(
            target: "yantrikdb::think",
            phase = "expire_triggers",
            ms = phase_t0.elapsed().as_millis() as u64,
            "think phase"
        );

        // Phase 1: Run all trigger checks
        //
        // These run UNCONDITIONALLY — they are not behind the run_* switches —
        // so a "think with everything off" still executes them. The timing
        // below exists to name the one that dominates on a large store.
        let mut all_triggers = Vec::new();
        macro_rules! run_check {
            ($label:expr, $call:expr) => {{
                let t0 = crate::time::Instant::now();
                let out = $call;
                tracing::debug!(
                    target: "yantrikdb::think",
                    phase = $label,
                    ms = t0.elapsed().as_millis() as u64,
                    "think phase"
                );
                all_triggers.extend(out);
            }};
        }
        run_check!(
            "decay",
            crate::triggers::check_decay_triggers_in(
                self,
                scan_ns,
                config.importance_threshold,
                config.decay_threshold,
                config.max_triggers,
            )?
        );
        // "Ready to consolidate" is only news to a caller running a store-wide
        // consolidation pass. With the pass off nothing would ever clear it,
        // and when scoped to one namespace `check_consolidation_triggers`
        // counts the whole store, so a scoped caller would receive a trigger it
        // cannot clear (#462).
        if config.run_consolidation && consolidation_ns.is_none() {
            run_check!(
                "consolidation",
                crate::triggers::check_consolidation_triggers(self, config.min_active_memories)?
            );
        }
        if scan_ns.is_none() {
            run_check!(
                "conflict_escalation",
                crate::triggers::check_conflict_escalation(self)?
            );
        }
        run_check!(
            "temporal_drift",
            crate::triggers::check_temporal_drift_in(self, scan_ns)?
        );
        run_check!(
            "redundancy",
            crate::triggers::check_redundancy_in(self, scan_ns, config.redundancy_sim_threshold)?
        );
        // These speak of the whole store.
        if scan_ns.is_none() {
            run_check!(
                "relationship_insight",
                crate::triggers::check_relationship_insight(self)?
            );
            run_check!("valence_trend", crate::triggers::check_valence_trend(self)?);
            run_check!(
                "entity_anomaly",
                crate::triggers::check_entity_anomaly(self)?
            );
        }

        // Phase 1.9 (v0.7.23 prototype): bridge free-text attribute-value
        // facts into the claim layer so the conflict scan below can see
        // "<subject> is <value>" updates made via plain record(). Opt-in and
        // skipped under encryption (stored text is ciphertext). Best-effort:
        // a failure here must not abort the cognition loop.
        if config.extract_attribute_claims && config.run_conflict_scan && !self.is_encrypted() {
            if let Err(e) = self.ingest_attribute_claims(scan_ns, ATTR_CLAIM_SCAN_LIMIT) {
                tracing::warn!(error = %e, "attribute-claim extraction pass failed");
            }
        }

        // Phase 2: Scan for conflicts BEFORE consolidation
        // (so contradictions are flagged before similar memories get merged)
        // Uses consolidation_limit to cap work per call (incremental processing).
        let conflicts_found = if config.run_conflict_scan {
            crate::conflict::scan_conflicts_in(self, scan_ns, config.consolidation_limit)?;
            // RFC 006 Phase 1: also scan claim-based conflicts (scoped, with severity + reason codes)
            crate::conflict::scan_claim_conflicts_in(self, scan_ns, config.consolidation_limit)?;
            // Delta over the whole cycle rather than the sum of these two scans'
            // return values — see the note at `conflicts_before`. Saturating
            // because consolidation can tombstone rows, and a negative "found"
            // would be worse than an undercount.
            let after: i64 = self
                .conn()
                .query_row("SELECT COUNT(*) FROM conflicts", [], |r| r.get(0))
                .unwrap_or(conflicts_before);
            (after - conflicts_before).max(0) as usize
        } else {
            0
        };

        // Phase 2.5: Check if any substitution categories are ready for gossip expansion
        all_triggers.extend(self.check_gossip_triggers()?);

        // Phase 3: Run consolidation if configured
        let consolidation_count = if config.run_consolidation {
            let stats = self.stats(consolidation_ns)?;
            if stats.active_memories >= config.min_active_memories {
                let results = crate::consolidate::consolidate_in(
                    self,
                    consolidation_ns,
                    config.consolidation_sim_threshold,
                    config.consolidation_time_window_days,
                    config.consolidation_min_cluster,
                    config.consolidation_limit,
                    config.consolidation_require_entity_overlap,
                    false,
                )?;
                results.len()
            } else {
                0
            }
        } else {
            0
        };

        // Phase 4: Mine patterns
        //
        // Not in a scoped call: patterns are counted over the whole store, and
        // each is reported only once, by the call that finds it.
        let pattern_result = if config.run_pattern_mining && scan_ns.is_none() {
            crate::patterns::mine_patterns(self, &PatternConfig::default())?
        } else {
            PatternMiningResult {
                new_patterns: 0,
                updated_patterns: 0,
                stale_patterns: 0,
            }
        };

        // Phase 4.5: Adaptive learning — the v0.10 Item 2 self-sufficient
        // loop. Typed report (persisted to meta.last_learning_report by
        // run_learning itself) so a learner FAILURE is observable rather
        // than silently identical to "not enough evidence".
        match self.run_learning() {
            Ok(report) if report.outcome == "swapped" || report.outcome == "rolled_back" => {
                all_triggers.push(Trigger {
                    trigger_type: "weights_updated".to_string(),
                    reason: format!(
                        "Ranking weights {} (generation {}): {}",
                        report.outcome, report.generation, report.detail
                    ),
                    urgency: 0.3,
                    source_rids: vec![],
                    suggested_action: "acknowledge".to_string(),
                    context: std::collections::HashMap::new(),
                });
            }
            Ok(_) => {} // abstained (insufficient/no-new evidence) or rejected
            Err(e) => {
                tracing::warn!(error = %e, "learning loop failed");
            }
        }

        // Phase 5: Generate pattern_discovered triggers for new patterns
        // Cross-domain and entity_bridge patterns get higher urgency ("surprise" triggers)
        if pattern_result.new_patterns > 0 {
            let new_patterns = crate::patterns::get_patterns(self, None, Some("active"), 10)?;
            for p in new_patterns {
                let mut context = std::collections::HashMap::new();
                context.insert(
                    "pattern_type".to_string(),
                    serde_json::json!(p.pattern_type),
                );
                context.insert("confidence".to_string(), serde_json::json!(p.confidence));
                context.insert("description".to_string(), serde_json::json!(p.description));

                // Cross-domain patterns are "surprise" discoveries — boost urgency
                let (urgency, trigger_type, action) = match p.pattern_type.as_str() {
                    "cross_domain" => {
                        // Extract domain info from context for richer trigger
                        if let Some(ctx) = p.context.as_object() {
                            if let (Some(da), Some(db)) = (
                                ctx.get("domain_a").and_then(|v| v.as_str()),
                                ctx.get("domain_b").and_then(|v| v.as_str()),
                            ) {
                                context.insert("domain_a".to_string(), serde_json::json!(da));
                                context.insert("domain_b".to_string(), serde_json::json!(db));
                            }
                        }
                        (
                            (p.confidence * 0.8).max(0.5),
                            "surprise_connection",
                            "explore_cross_domain",
                        )
                    }
                    "entity_bridge" => {
                        // Entity bridges reveal hidden connectors between domains
                        (
                            (p.confidence * 0.7).max(0.4),
                            "entity_bridge_discovered",
                            "explore_entity_bridge",
                        )
                    }
                    _ => (p.confidence * 0.5, "pattern_discovered", "explore_pattern"),
                };

                // Add session context if available
                let active_sessions = self.active_sessions.read();
                if !active_sessions.is_empty() {
                    let session_ids: Vec<&String> = active_sessions.values().collect();
                    context.insert(
                        "active_sessions".to_string(),
                        serde_json::json!(session_ids),
                    );
                }

                all_triggers.push(Trigger {
                    trigger_type: trigger_type.to_string(),
                    reason: format!("New pattern discovered: {}", p.description),
                    urgency,
                    source_rids: p.evidence_rids,
                    suggested_action: action.to_string(),
                    context,
                });
            }
        }

        // Phase 5.5: Session awareness triggers
        // Check for gaps between sessions and surface context from last session
        {
            let conn = self.conn();
            let mut session_stmt = conn.prepare(
                "SELECT session_id, client_id, ended_at, summary, avg_valence, memory_count, topics \
                 FROM sessions WHERE status = 'ended' \
                 ORDER BY ended_at DESC LIMIT 1",
            )?;
            if let Ok((
                session_id,
                client_id,
                ended_at,
                summary,
                avg_valence,
                memory_count,
                topics_json,
            )) = session_stmt.query_row([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, f64>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<f64>>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, String>(6)?,
                ))
            }) {
                let gap_hours = (ts - ended_at) / 3600.0;
                let topics: Vec<String> = serde_json::from_str(&topics_json).unwrap_or_default();

                // Generate session awareness trigger if there's a meaningful gap
                if gap_hours > 4.0 {
                    let mut context = std::collections::HashMap::new();
                    context.insert("last_session_id".to_string(), serde_json::json!(session_id));
                    context.insert("client_id".to_string(), serde_json::json!(client_id));
                    context.insert("gap_hours".to_string(), serde_json::json!(gap_hours));
                    context.insert(
                        "last_session_memory_count".to_string(),
                        serde_json::json!(memory_count),
                    );
                    context.insert("last_session_topics".to_string(), serde_json::json!(topics));
                    if let Some(ref s) = summary {
                        context.insert("last_session_summary".to_string(), serde_json::json!(s));
                    }
                    if let Some(v) = avg_valence {
                        context.insert("last_session_valence".to_string(), serde_json::json!(v));
                    }

                    let urgency = if gap_hours > 72.0 {
                        0.7
                    } else if gap_hours > 24.0 {
                        0.5
                    } else {
                        0.3
                    };
                    let reason = if gap_hours > 24.0 {
                        format!(
                            "It's been {:.0} hours since your last session. Last time: {} memories stored{}.",
                            gap_hours,
                            memory_count,
                            summary.as_ref().map(|s| format!(" — {}", s)).unwrap_or_default(),
                        )
                    } else {
                        format!(
                            "Welcome back ({:.0}h gap). Last session: {} memories{}.",
                            gap_hours,
                            memory_count,
                            if !topics.is_empty() {
                                format!(
                                    " about {}",
                                    topics
                                        .iter()
                                        .take(3)
                                        .cloned()
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                )
                            } else {
                                String::new()
                            },
                        )
                    };

                    all_triggers.push(Trigger {
                        trigger_type: "session_awareness".to_string(),
                        reason,
                        urgency,
                        source_rids: vec![],
                        suggested_action: "acknowledge".to_string(),
                        context,
                    });
                }
            }
        }

        // Phase 6: Deduplicate, cooldown-filter, persist triggers
        if let Some(ns) = scan_ns {
            all_triggers = crate::triggers::only_in_namespace(self, all_triggers, ns)?;
        }
        let filtered = crate::triggers::filter_and_persist_triggers(self, all_triggers, ts)?;

        // Phase 7: Sort by urgency, truncate
        let mut final_triggers = filtered;
        final_triggers.sort_by(|a, b| b.urgency.total_cmp(&a.urgency));
        final_triggers.truncate(config.max_triggers);

        // Phase 7: Derive personality traits
        let personality_updated = if config.run_personality {
            crate::personality::derive_personality(self).is_ok()
        } else {
            false
        };

        // Record last_think_at — and settle the maintenance-debt ledger when
        // this pass actually LOOKED at the accumulated writes. The conflict
        // scan (entity + claim) is the pass that reads new content, so only
        // a think with run_conflict_scan clears `writes_since_think`; a
        // think called with the scan disabled still stamps last_think_at
        // (pre-existing behavior, unchanged) but leaves the write debt
        // standing — nothing examined those writes, so the ledger must keep
        // saying so. The ledger counts the writes of all namespaces, so a scan
        // of one of them settles nothing either (#483).
        {
            let conn = self.conn();
            if config.run_conflict_scan && scan_ns.is_none() {
                Self::clear_maintenance_debt_on(&conn, ts)?;
            } else {
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_think_at', ?1)",
                    params![ts.to_string()],
                )?;
            }
        }

        // Log think op (informational, not materialized on remote)
        self.log_op(
            "think",
            None,
            &serde_json::json!({
                "triggers_count": final_triggers.len(),
                "consolidation_count": consolidation_count,
                "conflicts_found": conflicts_found,
                "new_patterns": pattern_result.new_patterns,
            }),
            None,
        )?;

        let duration_ms = start.elapsed_ms();

        Ok(ThinkResult {
            triggers: final_triggers,
            consolidation_count,
            conflicts_found,
            patterns_new: pattern_result.new_patterns,
            patterns_updated: pattern_result.updated_patterns,
            expired_triggers: expired,
            personality_updated,
            duration_ms,
        })
    }

    // ── Gossip expansion triggers (V14) ──

    /// Check substitution categories that are ready for LLM gossip expansion.
    ///
    /// Conditions per category:
    /// - At least 3 confirmed members (source in seed/user_confirmed)
    /// - No gossip trigger for this category in last 7 days
    fn check_gossip_triggers(&self) -> Result<Vec<Trigger>> {
        let mut triggers = Vec::new();
        let conn = self.conn();

        // Find categories with enough confirmed members AND at least one non-seed member
        // (seed-only categories don't need gossip expansion until the user has interacted)
        let mut stmt = conn.prepare(
            "SELECT c.id, c.name,
                    COUNT(*) as confirmed_count,
                    GROUP_CONCAT(m.token_display, ', ') as member_list
             FROM substitution_categories c
             JOIN substitution_members m ON m.category_id = c.id
             WHERE c.status IN ('active', 'provisional')
               AND m.status = 'active'
               AND m.source IN ('seed', 'user_confirmed')
             GROUP BY c.id
             HAVING confirmed_count >= 3
               AND SUM(CASE WHEN m.source != 'seed' THEN 1 ELSE 0 END) >= 1",
        )?;

        let candidates: Vec<(String, String, i64, String)> = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let cooldown_secs = 7.0 * 86400.0; // 7 days

        for (cat_id, cat_name, _count, member_list) in candidates {
            let cooldown_key = format!("gossip_{}", cat_name);

            // Check cooldown
            let recent: bool = conn
                .query_row(
                    "SELECT COUNT(*) > 0 FROM trigger_log
                 WHERE cooldown_key = ?1 AND created_at > ?2",
                    params![cooldown_key, crate::time::now_secs() - cooldown_secs],
                    |row| row.get(0),
                )
                .unwrap_or(false);

            if recent {
                continue;
            }

            let members: Vec<String> = member_list.split(", ").map(|s| s.to_string()).collect();

            let mut context = std::collections::HashMap::new();
            context.insert("category_id".to_string(), serde_json::json!(cat_id));
            context.insert("category_name".to_string(), serde_json::json!(cat_name));
            context.insert("confirmed_members".to_string(), serde_json::json!(members));

            triggers.push(Trigger {
                trigger_type: "gossip_expand_category".to_string(),
                urgency: 0.3,
                reason: format!(
                    "Category '{}' has {} confirmed members and is ready for vocabulary expansion",
                    cat_name,
                    members.len()
                ),
                suggested_action: format!(
                    "Ask LLM to suggest additional members for the '{}' category",
                    cat_name
                ),
                source_rids: vec![],
                context,
            });
        }

        Ok(triggers)
    }

    // ── Trigger lifecycle API ──

    /// Mark a trigger as delivered (surfaced to host app).
    pub fn deliver_trigger(&self, trigger_id: &str) -> Result<bool> {
        self.step_trigger(trigger_id, None, &TriggerStep::DELIVER)
    }

    /// Mark a trigger as acknowledged (user saw it).
    pub fn acknowledge_trigger(&self, trigger_id: &str) -> Result<bool> {
        self.step_trigger(trigger_id, None, &TriggerStep::ACKNOWLEDGE)
    }

    /// Mark a trigger as acted upon.
    pub fn act_on_trigger(&self, trigger_id: &str) -> Result<bool> {
        self.step_trigger(trigger_id, None, &TriggerStep::ACT)
    }

    /// Dismiss a trigger (user doesn't want to act on it).
    pub fn dismiss_trigger(&self, trigger_id: &str) -> Result<bool> {
        self.step_trigger(trigger_id, None, &TriggerStep::DISMISS)
    }

    /// [`Self::deliver_trigger`] for a caller that works in one namespace.
    ///
    /// The four `_in` variants fail with `InvalidInput` and change nothing when
    /// the trigger is not one that [`Self::get_pending_triggers_in`] would list
    /// for `namespace` (#483). An unknown id returns `false`, as without a
    /// namespace. `None` is the unscoped call. This is a check against mixing
    /// up namespaces, not access control: the caller names the namespace.
    pub fn deliver_trigger_in(&self, trigger_id: &str, namespace: Option<&str>) -> Result<bool> {
        self.step_trigger(trigger_id, namespace, &TriggerStep::DELIVER)
    }

    /// [`Self::acknowledge_trigger`] in one namespace; see
    /// [`Self::deliver_trigger_in`].
    pub fn acknowledge_trigger_in(
        &self,
        trigger_id: &str,
        namespace: Option<&str>,
    ) -> Result<bool> {
        self.step_trigger(trigger_id, namespace, &TriggerStep::ACKNOWLEDGE)
    }

    /// [`Self::act_on_trigger`] in one namespace; see
    /// [`Self::deliver_trigger_in`].
    pub fn act_on_trigger_in(&self, trigger_id: &str, namespace: Option<&str>) -> Result<bool> {
        self.step_trigger(trigger_id, namespace, &TriggerStep::ACT)
    }

    /// [`Self::dismiss_trigger`] in one namespace; see
    /// [`Self::deliver_trigger_in`].
    pub fn dismiss_trigger_in(&self, trigger_id: &str, namespace: Option<&str>) -> Result<bool> {
        self.step_trigger(trigger_id, namespace, &TriggerStep::DISMISS)
    }

    fn step_trigger(
        &self,
        trigger_id: &str,
        namespace: Option<&str>,
        step: &TriggerStep,
    ) -> Result<bool> {
        let ts = now();
        let changes = {
            let conn = self.conn();
            if let Some(ns) = namespace.map(super::record::normalize_namespace) {
                let outside: bool = conn.query_row(
                    &format!(
                        "SELECT EXISTS (SELECT 1 FROM trigger_log t \
                         WHERE t.trigger_id = ?2 AND NOT {})",
                        crate::triggers::TRIGGER_NAMESPACE_SCOPE
                    ),
                    params![ns, trigger_id],
                    |row| row.get(0),
                )?;
                if outside {
                    return Err(crate::error::YantrikDbError::InvalidInput(format!(
                        "trigger {trigger_id} is not in namespace '{ns}'"
                    )));
                }
            }
            conn.execute(
                &format!(
                    "UPDATE trigger_log SET status = '{}', {} = ?1 \
                     WHERE trigger_id = ?2 AND status IN ({})",
                    step.status, step.time_column, step.from
                ),
                params![ts, trigger_id],
            )?
        };
        if changes > 0 {
            self.log_op(
                step.op,
                Some(trigger_id),
                &serde_json::json!({"trigger_id": trigger_id, step.time_key: ts}),
                None,
            )?;
        }
        Ok(changes > 0)
    }

    /// Get pending triggers sorted by urgency.
    pub fn get_pending_triggers(&self, limit: usize) -> Result<Vec<PersistedTrigger>> {
        crate::triggers::get_pending_triggers(self, limit)
    }

    /// Pending triggers sorted by urgency, scoped to `namespace` the way the
    /// session digest scopes them: a trigger is listed when one of its source
    /// records is in `namespace`; source-less (global) triggers are listed
    /// only when `namespace` is `None`, which is exactly
    /// [`Self::get_pending_triggers`].
    pub fn get_pending_triggers_in(
        &self,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<PersistedTrigger>> {
        crate::triggers::get_pending_triggers_in(self, namespace, limit)
    }

    /// Get trigger history with optional type filter.
    pub fn get_trigger_history(
        &self,
        trigger_type: Option<&str>,
        limit: usize,
    ) -> Result<Vec<PersistedTrigger>> {
        crate::triggers::get_trigger_history(self, trigger_type, limit)
    }

    // ── Personality API (V11) ──

    /// Get the current personality profile without recomputing.
    pub fn get_personality(&self) -> Result<crate::types::PersonalityProfile> {
        crate::personality::get_personality(self)
    }

    /// Force recompute personality traits from memory signals.
    pub fn derive_personality(&self) -> Result<crate::types::PersonalityProfile> {
        crate::personality::derive_personality(self)
    }

    /// Manually override a personality trait score (for testing).
    pub fn set_personality_trait(&self, name: &str, score: f64) -> Result<bool> {
        crate::personality::set_personality_trait(self, name, score)
    }

    /// Get detected patterns.
    pub fn get_patterns(
        &self,
        pattern_type: Option<&str>,
        status: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Pattern>> {
        crate::patterns::get_patterns(self, pattern_type, status, limit)
    }

    /// `(total, tombstoned)` evidence rows for one pattern, read at query time.
    pub fn pattern_evidence_counts(&self, pattern_id: &str) -> Result<(i64, i64)> {
        crate::patterns::pattern_evidence_counts(self, pattern_id)
    }

    /// The tokens that may not carry an `entity_bridge` or `entity_hub`
    /// pattern in this store (#324): the built-in default, this store's
    /// `add` and `keep`, and the effective list the miners apply.
    pub fn pattern_entity_stopwords(&self) -> Result<crate::types::PatternEntityStopwords> {
        let conn = self.conn();
        let (add, keep) = crate::patterns::read_store_stopwords(&conn)?;
        let effective = crate::patterns::effective_stopwords(&add, &keep);
        Ok(crate::types::PatternEntityStopwords {
            builtin: crate::patterns::BUILTIN_PATTERN_ENTITY_STOPWORDS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            add,
            keep,
            effective: effective.into_iter().collect(),
        })
    }

    /// Durably set this store's pattern-entity stopwords (#324), replacing
    /// both lists. `add` extends the built-in default; `keep` exempts tokens
    /// from it (`keep=["pdf"]` where a PDF is a real subject). Calling it
    /// twice with the same lists changes nothing.
    ///
    /// Entries are trimmed, whitespace-collapsed and lowercased, and match a
    /// whole entity name case-insensitively: `json` refuses `JSON` and `Json`
    /// but not `JSON Schema`. Refused: an empty entry, one with no letter, one
    /// over 64 characters, more than 2,000 entries in total, and a token in
    /// both lists. On error the stored value is unchanged.
    ///
    /// Only patterns change: the entities, their links, claims and recall are
    /// untouched. The next mining run retires active bridge and hub patterns
    /// on a refused token (status `stale`, `context.retired_reason`), and
    /// brings back, as the same row, any whose token is no longer refused.
    pub fn set_pattern_entity_stopwords(&self, add: &[String], keep: &[String]) -> Result<()> {
        let add = crate::patterns::validate_stopwords("add", add)?;
        let keep = crate::patterns::validate_stopwords("keep", keep)?;
        if add.len() + keep.len() > crate::patterns::STOPWORD_MAX_ENTRIES {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "pattern entity stopwords: {} entries, at most {} allowed",
                add.len() + keep.len(),
                crate::patterns::STOPWORD_MAX_ENTRIES
            )));
        }
        if let Some(both) = add.iter().find(|t| keep.contains(t)) {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "pattern entity stopwords: {both:?} is in both `add` and `keep`"
            )));
        }
        let value = serde_json::json!({ "add": add, "keep": keep }).to_string();
        self.conn().execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            rusqlite::params![crate::patterns::PATTERN_ENTITY_STOPWORDS_META, value],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod think_expiry_tests {
    use super::*;

    /// `think()` must report how many triggers it expired.
    ///
    /// The count is public: it reaches the Python result dict, the CLI's
    /// "Expired triggers:", the MCP tool and `maintenance.think_triggers_expired`.
    /// When Phase 0 moved into the timing macro the count was dropped and
    /// nothing in the suite noticed.
    #[test]
    fn think_reports_the_expired_trigger_count() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let past = crate::time::now_secs() - 3600.0;
        {
            let conn = db.conn();
            for i in 0..3 {
                conn.execute(
                    "INSERT INTO trigger_log
                     (trigger_id, trigger_type, urgency, status, reason, suggested_action,
                      source_rids, context, created_at, expires_at, hlc, origin_actor)
                     VALUES (?1, 'decay', 0.5, 'pending', 'test', 'review',
                             '[]', '{}', ?2, ?3, x'00', 'test')",
                    rusqlite::params![format!("trig_{i}"), past - 60.0, past],
                )
                .unwrap();
            }
        }

        let config = ThinkConfig {
            run_consolidation: false,
            run_conflict_scan: false,
            run_pattern_mining: false,
            run_personality: false,
            ..Default::default()
        };
        let result = db.think(&config).unwrap();
        assert_eq!(
            result.expired_triggers, 3,
            "the expiry count must reach the caller"
        );

        // And it is a real count: a second run has nothing left to expire.
        let again = db.think(&config).unwrap();
        assert_eq!(again.expired_triggers, 0);
    }
}
