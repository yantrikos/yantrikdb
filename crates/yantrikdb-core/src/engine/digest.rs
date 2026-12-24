//! Session-start digest — wake up already knowing (task 38).
//!
//! Session start otherwise means a blank agent composing good recall queries
//! from nothing — and boot quality then depends on that session's
//! query-writing skill, which is the documented substrate-underuse drift
//! failure mode by construction. This materializes a single, token-budgeted
//! briefing the host can inject at session start so continuity is ambient:
//! the narrative chain head (who I am, from the last verified entry), the live
//! high-importance decisions, the open conflicts and pending triggers that
//! need attention, and when hygiene last ran.
//!
//! Everything here is assembled from primitives built across this program
//! (chain_head, get_conflicts, get_pending_triggers, last_maintenance_cycle),
//! so the digest is a thin, cheap composition — not a new subsystem.

use rusqlite::params;

use crate::error::Result;

use super::YantrikDB;

/// How much the digest pulls in. Kept small so the briefing fits a tight
/// token budget at session start.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SessionDigestConfig {
    /// The append-only identity/narrative chain to read the head of.
    pub narrative_namespace: Option<String>,
    /// **v0.9.3 isolation scope (sol converged plan item 2).** When set, the
    /// digest's CONTENT aggregates (top decisions, open conflicts + count)
    /// are filtered to this namespace, so a multi-tenant host composing one
    /// digest per tenant never mixes another tenant's memories in. `None`
    /// keeps the original explicit-global behavior (single-tenant embedded
    /// use, where the caller owns the whole database anyway). Pending
    /// triggers are scoped through their source-rid join. Source-less global
    /// maintenance triggers appear only in an explicitly global digest.
    pub namespace: Option<String>,
    pub max_decisions: usize,
    pub max_conflicts: usize,
    pub max_triggers: usize,
    /// Max characters of each memory's text to include as a snippet.
    pub snippet_chars: usize,
    /// v0.10 Item 1c (trace T10): expansion switch. The digest main view
    /// follows the status read policy — superseded records are excluded
    /// from `top_decisions` on policy-active databases. Setting this to
    /// `true` re-admits them, stamped with `current_status` +
    /// `superseded_by`, for history/archaeology packets. No-op on
    /// legacy-policy databases (everything already included).
    pub include_superseded: bool,
}

impl Default for SessionDigestConfig {
    fn default() -> Self {
        Self {
            narrative_namespace: None,
            namespace: None,
            max_decisions: 8,
            max_conflicts: 5,
            max_triggers: 5,
            snippet_chars: 240,
            include_superseded: false,
        }
    }
}

/// A memory rendered for the digest — just enough to orient.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DigestEntry {
    pub rid: String,
    pub snippet: String,
    pub importance: f64,
    pub created_at: f64,
    pub namespace: String,
    /// v0.10 Item 1c: chain-derived status (Active unless the record has
    /// a selected inbound supersedes edge — only visible when the packet
    /// was built with `include_superseded`).
    pub current_status: crate::types::RecordStatus,
    /// Successor rid when `current_status` is Superseded.
    pub superseded_by: Option<String>,
    /// v0.10 Item 1c (T10 "D-with-flag"): the record participates in an
    /// OPEN conflict. Disputed records stay in the main view — a dispute
    /// is a flag, not a demotion; the engine never silently picks a
    /// winner.
    pub disputed: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DigestConflict {
    pub conflict_id: String,
    pub conflict_type: String,
    pub priority: String,
    pub memory_a: String,
    pub memory_b: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DigestTrigger {
    pub trigger_id: String,
    pub trigger_type: String,
    pub urgency: f64,
    pub reason: String,
}

/// v0.10 Item 1c — one status transition visible to a resuming session.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StatusTransition {
    /// The record whose status changed.
    pub rid: String,
    pub from: crate::types::RecordStatus,
    pub to: crate::types::RecordStatus,
    /// The successor that caused the transition (supersession).
    pub by_rid: Option<String>,
    /// When the transition was committed (link `created_at`; injectable
    /// clock under the testing feature).
    pub at: f64,
}

/// v0.10 Item 1c — "what changed since T" for resuming sessions
/// (trace T10 assertion 3).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ChangesSince {
    pub since: f64,
    /// Active records created after `since`, oldest first.
    pub new_records: Vec<DigestEntry>,
    /// Status transitions committed after `since`, oldest first.
    pub status_transitions: Vec<StatusTransition>,
}

/// The session-start briefing.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SessionDigest {
    /// Head of the narrative chain (the latest verified self-entry), if a
    /// narrative namespace was configured and non-empty.
    pub narrative_head: Option<DigestEntry>,
    /// Live high-importance memories — the decisions worth inheriting.
    pub top_decisions: Vec<DigestEntry>,
    /// Open conflicts needing resolution (also their total count).
    pub open_conflicts: Vec<DigestConflict>,
    pub open_conflict_count: usize,
    /// Pending triggers due (also their total count).
    pub pending_triggers: Vec<DigestTrigger>,
    pub pending_trigger_count: usize,
    /// JSON summary of the last maintenance cycle, if any has run.
    pub last_maintenance: Option<String>,
}

impl YantrikDB {
    /// Materialize the session-start digest. One call, host-injected at boot.
    pub fn session_digest(&self, config: &SessionDigestConfig) -> Result<SessionDigest> {
        let mut digest = SessionDigest::default();
        let snip = |s: &str, n: usize| -> String { s.chars().take(n).collect::<String>() };

        // Narrative chain head — the latest verified self-entry.
        if let Some(ns) = config.narrative_namespace.as_deref() {
            if let Some(head) = self.chain_head(ns)? {
                digest.narrative_head = Some(DigestEntry {
                    snippet: snip(&head.text, config.snippet_chars),
                    rid: head.rid,
                    importance: head.importance,
                    created_at: head.created_at,
                    namespace: head.namespace,
                    // The narrative chain is append-only by convention;
                    // chain_head already resolves to its tip.
                    current_status: Default::default(),
                    superseded_by: None,
                    disputed: false,
                });
            }
        }

        // Top live decisions — highest importance, most recent first. Read
        // directly so we can rank by importance (list_records ranks by rid).
        // v0.9.3: scoped to config.namespace when set (isolation contract).
        //
        // v0.10 Item 1c (trace T10): the main view is status-led — on
        // policy-active databases, superseded records don't spend the
        // packet's token budget re-teaching stale decisions. They come
        // back (stamped) only behind config.include_superseded.
        let exclude_superseded = self.status_read_policy() && !config.include_superseded;
        {
            let not_superseded = if exclude_superseded {
                " AND NOT EXISTS (SELECT 1 FROM record_links l \
                   WHERE l.target_rid = memories.rid AND l.link_type = 'supersedes' \
                   AND l.status = 'active' AND l.selection_state = 'selected')"
            } else {
                ""
            };
            let conn = self.conn();
            let (sql, ns_param) = match config.namespace.as_deref() {
                Some(ns) => (
                    format!(
                        "SELECT rid, text, importance, created_at, namespace FROM memories \
                         WHERE consolidation_status = 'active' AND importance >= 0.7 \
                         AND namespace = ?2{not_superseded} \
                         ORDER BY importance DESC, created_at DESC LIMIT ?1"
                    ),
                    Some(ns.to_string()),
                ),
                None => (
                    format!(
                        "SELECT rid, text, importance, created_at, namespace FROM memories \
                         WHERE consolidation_status = 'active' AND importance >= 0.7\
                         {not_superseded} \
                         ORDER BY importance DESC, created_at DESC LIMIT ?1"
                    ),
                    None,
                ),
            };
            let mut stmt = conn.prepare(&sql)?;
            let map_row = |r: &rusqlite::Row| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, String>(4)?,
                ))
            };
            let rows = match &ns_param {
                Some(ns) => stmt
                    .query_map(params![config.max_decisions as i64, ns], map_row)?
                    .collect::<std::result::Result<Vec<_>, _>>()?,
                None => stmt
                    .query_map(params![config.max_decisions as i64], map_row)?
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            };
            drop(stmt);

            // v0.10 Item 1c stamps. Disputed (T10 "D-with-flag"): the
            // record participates in an open conflict — flagged, never
            // dropped. Superseded stamping only matters on expansion
            // packets (the main view already excluded those rows).
            let mut disputed_stmt = conn.prepare(
                "SELECT EXISTS(SELECT 1 FROM conflicts \
                 WHERE status = 'open' AND (memory_a = ?1 OR memory_b = ?1))",
            )?;
            let mut successor_stmt = conn.prepare(
                "SELECT source_rid FROM record_links WHERE target_rid = ?1 \
                 AND link_type = 'supersedes' \
                 AND status = 'active' AND selection_state = 'selected' \
                 LIMIT 1",
            )?;
            let mut stamped: Vec<(bool, Option<String>)> = Vec::with_capacity(rows.len());
            for (rid, _, _, _, _) in &rows {
                let disputed: bool = disputed_stmt.query_row(params![rid], |r| r.get(0))?;
                let successor: Option<String> = if exclude_superseded {
                    None // main view: superseded rows are already gone
                } else {
                    use rusqlite::OptionalExtension;
                    successor_stmt
                        .query_row(params![rid], |r| r.get(0))
                        .optional()?
                };
                stamped.push((disputed, successor));
            }
            drop(disputed_stmt);
            drop(successor_stmt);
            drop(conn);

            for ((rid, enc_text, importance, created_at, namespace), (disputed, successor)) in
                rows.into_iter().zip(stamped)
            {
                let text = self.decrypt_text(&enc_text).unwrap_or(enc_text);
                digest.top_decisions.push(DigestEntry {
                    snippet: snip(&text, config.snippet_chars),
                    rid,
                    importance,
                    created_at,
                    namespace,
                    current_status: if successor.is_some() {
                        crate::types::RecordStatus::Superseded
                    } else {
                        Default::default()
                    },
                    superseded_by: successor,
                    disputed,
                });
            }
        }

        // Open conflicts needing attention + total count.
        // v0.9.3: when a namespace scope is set, conflicts are filtered via
        // their memory_a's namespace (the conflicts table itself carries no
        // namespace column; memory_a and memory_b share one by construction
        // since conflict detection compares within a namespace).
        match config.namespace.as_deref() {
            Some(ns) => {
                let conn = self.conn();
                let mut stmt = conn.prepare(
                    "SELECT c.conflict_id, c.conflict_type, c.priority, c.memory_a, c.memory_b \
                     FROM conflicts c \
                     WHERE c.status = 'open' AND EXISTS (\
                       SELECT 1 FROM memories m WHERE m.rid = c.memory_a AND m.namespace = ?1) \
                     ORDER BY c.detected_at DESC LIMIT ?2",
                )?;
                digest.open_conflicts = stmt
                    .query_map(params![ns, config.max_conflicts as i64], |r| {
                        Ok(DigestConflict {
                            conflict_id: r.get(0)?,
                            conflict_type: r.get(1)?,
                            priority: r.get(2)?,
                            memory_a: r.get(3)?,
                            memory_b: r.get(4)?,
                        })
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                digest.open_conflict_count = conn.query_row(
                    "SELECT COUNT(*) FROM conflicts c \
                     WHERE c.status = 'open' AND EXISTS (\
                       SELECT 1 FROM memories m WHERE m.rid = c.memory_a AND m.namespace = ?1)",
                    params![ns],
                    |r| r.get::<_, i64>(0),
                )? as usize;
            }
            None => {
                let conflicts =
                    self.get_conflicts(Some("open"), None, None, None, None, config.max_conflicts)?;
                digest.open_conflicts = conflicts
                    .into_iter()
                    .map(|c| DigestConflict {
                        conflict_id: c.conflict_id,
                        conflict_type: c.conflict_type,
                        priority: c.priority,
                        memory_a: c.memory_a,
                        memory_b: c.memory_b,
                    })
                    .collect();
                digest.open_conflict_count = {
                    let conn = self.conn();
                    conn.query_row(
                        "SELECT COUNT(*) FROM conflicts WHERE status = 'open'",
                        [],
                        |r| r.get::<_, i64>(0),
                    )? as usize
                };
            }
        }

        // Pending triggers due + total count. A scoped digest must not leak a
        // reason assembled from another namespace's memories. Source-less
        // alerts are global operational state and therefore belong only to
        // the explicitly global view.
        match config.namespace.as_deref() {
            Some(ns) => {
                let conn = self.conn();
                let scope_predicate = crate::triggers::TRIGGER_NAMESPACE_SCOPE;
                let mut stmt = conn.prepare(&format!(
                    "SELECT t.trigger_id, t.trigger_type, t.urgency, t.reason \
                     FROM trigger_log t WHERE t.status = 'pending' AND {scope_predicate} \
                     ORDER BY t.urgency DESC LIMIT ?2"
                ))?;
                let stored: Vec<DigestTrigger> = stmt
                    .query_map(params![ns, config.max_triggers as i64], |r| {
                        Ok(DigestTrigger {
                            trigger_id: r.get(0)?,
                            trigger_type: r.get(1)?,
                            urgency: r.get(2)?,
                            reason: r.get(3)?,
                        })
                    })?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                // #393: reason is sealed at rest on an encrypted store,
                // because a redundancy reason carries both records'
                // snippets. This scoped view is the one trigger reader
                // with its own SQL, so it unseals through the same helper
                // the listings use, placeholder for a corrupt row
                // included, and the digest keeps showing real display
                // text to a keyed reader.
                digest.pending_triggers = stored
                    .into_iter()
                    .map(|mut t| {
                        t.reason =
                            crate::triggers::decode_stored_reason(self, &t.trigger_id, &t.reason);
                        t
                    })
                    .collect();
                digest.pending_trigger_count = conn.query_row(
                    &format!(
                        "SELECT COUNT(*) FROM trigger_log t \
                         WHERE t.status = 'pending' AND {scope_predicate}"
                    ),
                    params![ns],
                    |r| r.get::<_, i64>(0),
                )? as usize;
            }
            None => {
                let triggers = crate::triggers::get_pending_triggers(self, config.max_triggers)?;
                digest.pending_triggers = triggers
                    .into_iter()
                    .map(|t| DigestTrigger {
                        trigger_id: t.trigger_id,
                        trigger_type: t.trigger_type,
                        urgency: t.urgency,
                        reason: t.reason,
                    })
                    .collect();
                digest.pending_trigger_count = {
                    let conn = self.conn();
                    conn.query_row(
                        "SELECT COUNT(*) FROM trigger_log WHERE status = 'pending'",
                        [],
                        |r| r.get::<_, i64>(0),
                    )? as usize
                };
            }
        }

        // When hygiene last ran.
        digest.last_maintenance = self.last_maintenance_cycle()?;

        Ok(digest)
    }

    /// v0.10 Item 1c — trace T10 assertion 3: "what changed since T".
    ///
    /// Returns exactly the records created and the status transitions
    /// committed after `since` (epoch seconds), optionally scoped to a
    /// namespace. Built for the resuming-session case: instead of
    /// re-reading the whole packet, a host asks "what moved while I was
    /// away". Timestamps come from `time::now_secs` at write time, so
    /// the testing feature's injectable clock makes this deterministic.
    ///
    /// Status transitions currently cover supersession (Active →
    /// Superseded, with the successor rid). A retraction re-promotes the
    /// record on the read path immediately, but `record_links` keeps no
    /// retraction timestamp, so retractions are not (yet) reported here.
    pub fn what_changed_since(
        &self,
        since: f64,
        namespace: Option<&str>,
        snippet_chars: usize,
    ) -> Result<ChangesSince> {
        let snip = |s: &str, n: usize| -> String { s.chars().take(n).collect::<String>() };
        let mut changes = ChangesSince {
            since,
            ..Default::default()
        };

        let conn = self.conn();

        // New records after T (active only; tombstoned/consolidated rows
        // are lifecycle, not content the resuming session must learn).
        //
        // Chain status and disputed-ness are looked up per reported rid rather
        // than derived from the transition scan below. The successor of a
        // record created after `since` does NOT necessarily have an edge after
        // `since`: `record_with_idempotency` takes a caller-supplied
        // `created_at`, so a future-dated record can be superseded by an edge
        // that is already older than `since` when it is read.
        let (rec_sql, transitions_sql) = match namespace {
            Some(_) => (
                "SELECT m.rid, m.text, m.importance, m.created_at, m.namespace, \
                        EXISTS(SELECT 1 FROM conflicts c WHERE c.status = 'open' \
                               AND (c.memory_a = m.rid OR c.memory_b = m.rid)), \
                        (SELECT l.source_rid FROM record_links l \
                          WHERE l.target_rid = m.rid AND l.link_type = 'supersedes' \
                            AND l.status = 'active' AND l.selection_state = 'selected' \
                          ORDER BY l.created_at DESC LIMIT 1) \
                   FROM memories m \
                  WHERE m.created_at > ?1 AND m.consolidation_status = 'active' \
                    AND m.namespace = ?2 ORDER BY m.created_at ASC",
                "SELECT l.target_rid, l.source_rid, l.created_at \
                 FROM record_links l JOIN memories m ON m.rid = l.target_rid \
                 WHERE l.link_type = 'supersedes' AND l.status = 'active' \
                 AND l.selection_state = 'selected' AND l.created_at > ?1 \
                 AND m.namespace = ?2 ORDER BY l.created_at ASC",
            ),
            None => (
                "SELECT m.rid, m.text, m.importance, m.created_at, m.namespace, \
                        EXISTS(SELECT 1 FROM conflicts c WHERE c.status = 'open' \
                               AND (c.memory_a = m.rid OR c.memory_b = m.rid)), \
                        (SELECT l.source_rid FROM record_links l \
                          WHERE l.target_rid = m.rid AND l.link_type = 'supersedes' \
                            AND l.status = 'active' AND l.selection_state = 'selected' \
                          ORDER BY l.created_at DESC LIMIT 1) \
                   FROM memories m \
                  WHERE m.created_at > ?1 AND m.consolidation_status = 'active' \
                  ORDER BY m.created_at ASC",
                "SELECT l.target_rid, l.source_rid, l.created_at \
                 FROM record_links l \
                 WHERE l.link_type = 'supersedes' AND l.status = 'active' \
                 AND l.selection_state = 'selected' AND l.created_at > ?1 \
                 ORDER BY l.created_at ASC",
            ),
        };

        let mut rec_stmt = conn.prepare(rec_sql)?;
        let map_rec = |r: &rusqlite::Row| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, f64>(2)?,
                r.get::<_, f64>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, bool>(5)?,
                r.get::<_, Option<String>>(6)?,
            ))
        };
        let rec_rows = match namespace {
            Some(ns) => rec_stmt
                .query_map(params![since, ns], map_rec)?
                .collect::<std::result::Result<Vec<_>, _>>()?,
            None => rec_stmt
                .query_map(params![since], map_rec)?
                .collect::<std::result::Result<Vec<_>, _>>()?,
        };
        drop(rec_stmt);

        let mut tr_stmt = conn.prepare(transitions_sql)?;
        let map_tr = |r: &rusqlite::Row| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, f64>(2)?,
            ))
        };
        let tr_rows = match namespace {
            Some(ns) => tr_stmt
                .query_map(params![since, ns], map_tr)?
                .collect::<std::result::Result<Vec<_>, _>>()?,
            None => tr_stmt
                .query_map(params![since], map_tr)?
                .collect::<std::result::Result<Vec<_>, _>>()?,
        };
        drop(tr_stmt);
        drop(conn);

        for (rid, enc_text, importance, created_at, ns, disputed, superseded_by) in rec_rows {
            let text = self.decrypt_text(&enc_text).unwrap_or(enc_text);
            // `DigestEntry::current_status` is documented as chain-derived:
            // reporting the lifecycle column here would label a superseded
            // record Active, contradicting the `status_transitions` of the
            // very same answer.
            let current_status = if superseded_by.is_some() {
                crate::types::RecordStatus::Superseded
            } else {
                crate::types::RecordStatus::Active
            };
            changes.new_records.push(DigestEntry {
                snippet: snip(&text, snippet_chars),
                rid,
                importance,
                created_at,
                namespace: ns,
                current_status,
                superseded_by,
                disputed,
            });
        }
        for (target, source, at) in tr_rows {
            changes.status_transitions.push(StatusTransition {
                rid: target,
                from: crate::types::RecordStatus::Active,
                to: crate::types::RecordStatus::Superseded,
                by_rid: Some(source),
                at,
            });
        }
        Ok(changes)
    }

    /// Task 40 — end-of-session auto-capture. Takes an agent-provided session
    /// summary and drafts candidate memories from it: atomized into facts
    /// (the same segmenter as the mega-blob split), stored as low-importance
    /// PROVISIONAL semantic memories (`metadata.provisional = true`,
    /// `source = "session_auto_capture"`) for cheap later review / the sleep
    /// cycle to consolidate. Returns the new rids.
    ///
    /// This moves the structuring work off the agent's hot path — a session
    /// that never paused to call `remember` still yields well-formed memories
    /// at the end. (The summary itself is the agent's to produce; the engine
    /// cannot observe the conversation.)
    pub fn draft_memories_from_summary(
        &self,
        summary: &str,
        namespace: &str,
        domain: &str,
    ) -> Result<Vec<String>> {
        let meta = draft_metadata();
        let mut rids = Vec::new();
        for fact in Self::draft_facts_from_summary(summary) {
            let rid = self.record_text(
                &fact,
                DRAFT_MEMORY_TYPE,
                DRAFT_IMPORTANCE,
                0.0,
                DRAFT_HALF_LIFE,
                &meta,
                namespace,
                DRAFT_CERTAINTY,
                domain,
                DRAFT_SOURCE,
                None,
            )?;
            rids.push(rid);
        }
        Ok(rids)
    }

    /// [`draft_memories_from_summary`] with each fact embedded by `embed`
    /// instead of the engine's own embedder: for an embedder the engine
    /// cannot hold (the Python binding's caller-attached one). Each fact
    /// goes through the engine's `record_text` route with `embed` in place
    /// of the runtime embedder, so a fact longer than the known window gets
    /// its chunk vectors (embedded by `embed`) as it is written, and a
    /// truncated one is counted, exactly as on the engine path. The engine
    /// stamps no identity for these vectors.
    ///
    /// The route is the sync-only one: during a re-embed cutover it refuses
    /// (`ConsolidationDeferredDuringReembed`) rather than queue a write that
    /// the engine would later re-encode with an embedder that is not
    /// `embed`.
    ///
    /// [`draft_memories_from_summary`]: Self::draft_memories_from_summary
    pub fn draft_memories_from_summary_embedded_by<F>(
        &self,
        summary: &str,
        namespace: &str,
        domain: &str,
        embed: F,
    ) -> Result<Vec<String>>
    where
        F: Fn(&str) -> Result<Vec<f32>> + Sync,
    {
        let meta = draft_metadata();
        let mut rids = Vec::new();
        for fact in Self::draft_facts_from_summary(summary) {
            rids.push(self.record_text_embedded_by_sync_only(
                &fact,
                DRAFT_MEMORY_TYPE,
                DRAFT_IMPORTANCE,
                0.0,
                DRAFT_HALF_LIFE,
                &meta,
                namespace,
                DRAFT_CERTAINTY,
                domain,
                DRAFT_SOURCE,
                None,
                None,
                None,
                None,
                crate::payload_digest::PayloadVariant::RecordText,
                &embed,
            )?);
        }
        Ok(rids)
    }

    /// The candidate facts [`draft_memories_from_summary`] records, one
    /// thought each, in summary order.
    ///
    /// [`draft_memories_from_summary`]: Self::draft_memories_from_summary
    pub fn draft_facts_from_summary(summary: &str) -> Vec<String> {
        // Smaller target than the mega-blob split — auto-capture wants
        // granular candidate facts (one thought each) for review.
        super::split::segment_into_atomic_facts(summary, 120, 60)
    }

    /// Record facts from [`draft_facts_from_summary`] with vectors the
    /// caller embedded, with the same fields [`draft_memories_from_summary`]
    /// writes (type, importance, half-life, certainty, source and
    /// provisional metadata). For an embedder the engine cannot reach: the
    /// Python binding's caller-attached one. Returns the new rids in order.
    ///
    /// One difference: a fact longer than the embedder's known window gets
    /// no chunk vectors here, because the engine cannot embed windows with
    /// an embedder it cannot reach, and no write path takes caller-made
    /// chunk vectors yet (as with `record()` and a caller vector, #274).
    /// The engine path chunks such a fact as it writes it. A drafted fact
    /// runs long in two ways: the splitter never cuts a sentence, so one
    /// sentence past the 120-character target stays whole, and past 60
    /// facts it merges the overflow into the 60th.
    /// `rechunk_long_records_with` backfills the chunks afterwards.
    ///
    /// [`draft_facts_from_summary`]: Self::draft_facts_from_summary
    /// [`draft_memories_from_summary`]: Self::draft_memories_from_summary
    pub fn record_drafted_facts(
        &self,
        drafts: &[(String, Vec<f32>)],
        namespace: &str,
        domain: &str,
    ) -> Result<Vec<String>> {
        let meta = draft_metadata();
        let mut rids = Vec::with_capacity(drafts.len());
        for (fact, embedding) in drafts {
            // The engine path counts a fact its embedder truncated (in
            // record_text); a caller-made vector goes through record(),
            // which cannot know, so count it here against the known window.
            self.note_possible_truncation(fact.len());
            let rid = self.record(
                fact,
                DRAFT_MEMORY_TYPE,
                DRAFT_IMPORTANCE,
                0.0,
                DRAFT_HALF_LIFE,
                &meta,
                embedding,
                namespace,
                DRAFT_CERTAINTY,
                domain,
                DRAFT_SOURCE,
                None,
            )?;
            rids.push(rid);
        }
        Ok(rids)
    }
}

// What a drafted session memory is: one definition for both write paths.
const DRAFT_MEMORY_TYPE: &str = "semantic";
const DRAFT_IMPORTANCE: f64 = 0.5;
const DRAFT_HALF_LIFE: f64 = 604_800.0;
const DRAFT_CERTAINTY: f64 = 0.7;
const DRAFT_SOURCE: &str = "session_auto_capture";

fn draft_metadata() -> serde_json::Value {
    serde_json::json!({
        "provisional": true,
        "kind": "session_auto_capture",
    })
}
