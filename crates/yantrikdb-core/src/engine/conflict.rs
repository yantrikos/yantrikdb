use rusqlite::{params, OptionalExtension};

use crate::error::{Result, YantrikDbError};
use crate::types::*;

use super::{now, YantrikDB};

/// Outcome of a [`YantrikDB::auto_resolve_conflicts`] burn-down pass (task 26).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ConflictBurndownReport {
    pub dry_run: bool,
    /// Open conflicts at the start of the pass.
    pub open_before: usize,
    /// Conflicts auto-resolved (newer value superseded).
    pub auto_resolved: usize,
    /// Conflicts deliberately left open for an operator (ambiguous or
    /// high-stakes).
    pub routed_to_operator: usize,
    /// Sample of auto-resolved conflict ids.
    pub sample_resolved: Vec<String>,
    /// Per-conflict errors; the sweep continues past them.
    pub errors: Vec<String>,
}

/// The member evidence ladder, as SQL over an existing `substitution_members`
/// row. Higher wins. THE single definition of "may this write beat what's
/// stored?" for SQL callers — mirrors [`YantrikDB::member_source_rank`], and
/// `member_source_rank_agrees_with_sql` pins the two together.
///
/// This exists as one shared constant because the alternative already failed:
/// #83 gave `add_member_to_category` a rank guard, and Strategy 1 — which
/// UPDATEs members directly, bypassing that helper — kept its own unguarded
/// policy and went on rewriting `source='seed'` rows to `'user_confirmed'`.
/// That silently made seed members deletable by `reset_category_to_seed` (which
/// deletes `source != 'seed'`) and made untouched seed categories look
/// user-expanded to the gossip trigger. One policy, one place, or the sites
/// drift apart again (sol #83 r3).
pub(crate) const MEMBER_SOURCE_RANK_SQL: &str = "CASE substitution_members.source \
     WHEN 'seed' THEN 3 \
     WHEN 'user_confirmed' THEN 2 \
     WHEN 'llm_suggested' THEN 1 \
     ELSE 2 END";

/// Common English stopwords that should never be added to substitution categories.
const RECLASSIFY_STOPWORDS: &[&str] = &[
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "shall",
    "can",
    "must",
    "need",
    "i",
    "me",
    "my",
    "we",
    "our",
    "you",
    "your",
    "he",
    "she",
    "it",
    "they",
    "them",
    "their",
    "his",
    "her",
    "its",
    "this",
    "that",
    "these",
    "those",
    "who",
    "what",
    "which",
    "where",
    "when",
    "how",
    "why",
    "and",
    "or",
    "but",
    "if",
    "then",
    "else",
    "so",
    "yet",
    "nor",
    "not",
    "no",
    "yes",
    "all",
    "any",
    "some",
    "every",
    "each",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "up",
    "about",
    "into",
    "over",
    "after",
    "before",
    "between",
    "under",
    "again",
    "further",
    "more",
    "most",
    "other",
    "such",
    "than",
    "too",
    "very",
    "just",
    "also",
    "now",
    "here",
    "there",
    "out",
    "only",
    "own",
    "same",
    "both",
    "few",
    "many",
    "much",
    "well",
    "back",
    "even",
    "still",
    "way",
    "new",
    "old",
    "one",
    "two",
    "first",
    "last",
    "long",
    "great",
    "little",
    "right",
    "big",
    "high",
    "low",
    "small",
    "large",
    "next",
    "early",
    "late",
    "use",
    "uses",
    "used",
    "using",
    "like",
    "make",
    "made",
    "get",
    "got",
    "take",
    "took",
    "come",
    "came",
    "go",
    "went",
    "see",
    "saw",
    "know",
    "knew",
    "think",
    "thought",
    "want",
    "give",
    "gave",
    "tell",
    "told",
    "work",
    "works",
    "call",
    "try",
    "ask",
    "put",
    "keep",
    "let",
    "begin",
    "seem",
    "help",
    "show",
    "hear",
    "play",
    "run",
    "move",
    "live",
    "believe",
    "bring",
    "happen",
    "write",
    "provide",
    "sit",
    "stand",
    "lose",
    "pay",
    "meet",
    "include",
    "continue",
    "set",
    "learn",
    "change",
    "lead",
    "understand",
    "watch",
    "follow",
    "stop",
    "create",
    "speak",
    "read",
    "add",
    "spend",
    "grow",
    "open",
    "walk",
    "win",
    "offer",
    "remember",
    "love",
    "consider",
    "appear",
    "buy",
    "wait",
    "serve",
    "die",
    "send",
    "expect",
    "build",
    "stay",
    "fall",
    "cut",
    "reach",
    "remain",
    "suggest",
    "raise",
    "pass",
    "sell",
    "require",
    "report",
    "decide",
    "pull",
    "develop",
    "always",
    "never",
    "sometimes",
    "often",
    "usually",
    "really",
    "actually",
    "probably",
    "already",
    "quite",
    "rather",
    "pretty",
    "solves",
    "solved",
    "solving",
    "started",
    "starting",
    "finished",
    "finishing",
    "before",
    "after",
    "during",
    "while",
    "until",
    "since",
];

impl YantrikDB {
    // ── Relation registry ──

    /// The relation registry the conflict detectors read (a snapshot).
    pub fn relation_registry(&self) -> std::sync::Arc<crate::relation_registry::RelationRegistry> {
        self.relation_registry.read().clone()
    }

    /// Merge a relation registry document (JSON text) over the current one.
    /// A later definition of the same relation or category replaces the
    /// earlier one. See [`crate::relation_registry`] for the format.
    pub fn load_relation_registry_json(&self, json: &str) -> Result<()> {
        let doc = crate::relation_registry::RelationRegistry::parse(json)?;
        let mut guard = self.relation_registry.write();
        let mut next = (**guard).clone();
        next.merge(doc);
        *guard = std::sync::Arc::new(next);
        Ok(())
    }

    /// Merge a relation registry file (JSON) over the current one.
    pub fn load_relation_registry(&self, path: &str) -> Result<()> {
        let json = std::fs::read_to_string(path).map_err(|e| {
            YantrikDbError::InvalidInput(format!("cannot read relation registry {path}: {e}"))
        })?;
        self.load_relation_registry_json(&json)
    }

    /// Drop every plugged registry and return to the built-in default.
    pub fn reset_relation_registry(&self) {
        *self.relation_registry.write() = crate::relation_registry::builtin_registry();
    }

    // ── Conflict resolution API (V2) ──

    /// Get all conflicts, optionally filtered.
    ///
    /// `namespace` filter requires joining with the memories table — we keep
    /// a conflict if EITHER memory_a OR memory_b is in the requested namespace.
    /// This is what callers want when investigating a scoped scenario (e.g. a
    /// single multi-witness case) without polluting results from other tenants.
    pub fn get_conflicts(
        &self,
        status: Option<&str>,
        conflict_type: Option<&str>,
        entity: Option<&str>,
        priority: Option<&str>,
        namespace: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Conflict>> {
        let mut sql = String::from("SELECT c.* FROM conflicts c WHERE 1=1");
        let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        let mut idx = 1;

        if let Some(s) = status {
            sql.push_str(&format!(" AND c.status = ?{idx}"));
            param_values.push(Box::new(s.to_string()));
            idx += 1;
        }
        if let Some(ct) = conflict_type {
            sql.push_str(&format!(" AND c.conflict_type = ?{idx}"));
            param_values.push(Box::new(ct.to_string()));
            idx += 1;
        }
        if let Some(e) = entity {
            sql.push_str(&format!(" AND c.entity = ?{idx}"));
            param_values.push(Box::new(e.to_string()));
            idx += 1;
        }
        if let Some(p) = priority {
            sql.push_str(&format!(" AND c.priority = ?{idx}"));
            param_values.push(Box::new(p.to_string()));
            idx += 1;
        }
        if let Some(ns) = namespace {
            sql.push_str(&format!(
                " AND EXISTS (SELECT 1 FROM memories m \
                 WHERE (m.rid = c.memory_a OR m.rid = c.memory_b) AND m.namespace = ?{idx})"
            ));
            param_values.push(Box::new(ns.to_string()));
            let _ = idx;
        }

        sql.push_str(
            " ORDER BY
            CASE priority
                WHEN 'critical' THEN 0
                WHEN 'high' THEN 1
                WHEN 'medium' THEN 2
                WHEN 'low' THEN 3
            END,
            detected_at DESC",
        );
        sql.push_str(&format!(" LIMIT {limit}"));

        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            param_values.iter().map(|p| p.as_ref()).collect();

        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let conflicts = stmt
            .query_map(params_ref.as_slice(), |row| {
                Ok(Conflict {
                    conflict_id: row.get("conflict_id")?,
                    conflict_type: row.get("conflict_type")?,
                    priority: row.get("priority")?,
                    status: row.get("status")?,
                    memory_a: row.get("memory_a")?,
                    memory_b: row.get("memory_b")?,
                    entity: row.get("entity")?,
                    rel_type: row.get("rel_type")?,
                    detected_at: row.get("detected_at")?,
                    detected_by: row.get("detected_by")?,
                    detection_reason: row.get("detection_reason")?,
                    resolved_at: row.get("resolved_at")?,
                    resolved_by: row.get("resolved_by")?,
                    strategy: row.get("strategy")?,
                    winner_rid: row.get("winner_rid")?,
                    resolution_note: row.get("resolution_note")?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(conflicts)
    }

    /// Get a single conflict by ID.
    pub fn get_conflict(&self, conflict_id: &str) -> Result<Option<Conflict>> {
        let conn = self.conn();
        let result = conn.query_row(
            "SELECT * FROM conflicts WHERE conflict_id = ?1",
            params![conflict_id],
            |row| {
                Ok(Conflict {
                    conflict_id: row.get("conflict_id")?,
                    conflict_type: row.get("conflict_type")?,
                    priority: row.get("priority")?,
                    status: row.get("status")?,
                    memory_a: row.get("memory_a")?,
                    memory_b: row.get("memory_b")?,
                    entity: row.get("entity")?,
                    rel_type: row.get("rel_type")?,
                    detected_at: row.get("detected_at")?,
                    detected_by: row.get("detected_by")?,
                    detection_reason: row.get("detection_reason")?,
                    resolved_at: row.get("resolved_at")?,
                    resolved_by: row.get("resolved_by")?,
                    strategy: row.get("strategy")?,
                    winner_rid: row.get("winner_rid")?,
                    resolution_note: row.get("resolution_note")?,
                })
            },
        );

        match result {
            Ok(c) => Ok(Some(c)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Task 25 — annotate recall hits that participate in an unresolved
    /// conflict so staleness is visible at the moment of use rather than
    /// sitting in a queue nobody reads. Pushes a note onto each affected
    /// hit's `why_retrieved`. Batched against the indexed `(memory_a,
    /// memory_b, status)` columns; capped per hit to avoid spam.
    pub(crate) fn stamp_open_conflicts(&self, results: &mut [RecallResult]) -> Result<()> {
        if results.is_empty() {
            return Ok(());
        }
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT conflict_type, priority, memory_a, memory_b FROM conflicts \
             WHERE status = 'open' AND (memory_a = ?1 OR memory_b = ?1) \
             ORDER BY CASE priority \
                 WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END \
             LIMIT 3",
        )?;
        for r in results.iter_mut() {
            let rows = stmt
                .query_map(params![r.rid], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            for (ctype, priority, memory_a, memory_b) in rows {
                let other = if memory_a == r.rid {
                    memory_b
                } else {
                    memory_a
                };
                // v0.10 Item 1: typed disputed flag (many-to-many; the prose
                // stamp below is retained for one release).
                if !r.disputed_with.contains(&other) {
                    r.disputed_with.push(other.clone());
                }
                r.why_retrieved.push(format!(
                    "⚠ unresolved {priority} conflict ({ctype}) with {other} — verify before relying"
                ));
            }
        }

        // #110 — a caller-asserted contradiction is a `record_links` row, not a
        // ledger entry. The `conflicts` table is written only by the detection
        // paths, so a record linked with `link_type = 'contradicts'` never
        // surfaced as disputed, however faithfully the caller recorded it.
        //
        // Read once over the result rids (the table is indexed on both
        // endpoints) instead of a second lookup per hit. The counterpart is
        // emitted from the link row whether or not that record was returned:
        // after a consolidation it usually is not, and restricting the stamp to
        // pairs where both sides are hits would reproduce the same silence in a
        // new shape.
        let rids: Vec<&str> = results.iter().map(|r| r.rid.as_str()).collect();
        let mut linked: std::collections::HashMap<String, Vec<(String, String)>> =
            std::collections::HashMap::new();
        for chunk in rids.chunks(400) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            // The namespace of both endpoints comes from `memories`: a
            // `contradicts` link is not namespace-gated at write time (only
            // `supersedes` is), and recall is namespace-scoped. Stamping a rid
            // from another namespace would be a small cross-namespace
            // disclosure — the same thing `drop_cross_namespace_triggers`
            // prevents on the trigger side.
            let sql = format!(
                "SELECT l.source_rid, l.target_rid, ms.namespace, mt.namespace \
                 FROM record_links l \
                 JOIN memories ms ON ms.rid = l.source_rid \
                 JOIN memories mt ON mt.rid = l.target_rid \
                 WHERE l.link_type = 'contradicts' AND l.status = 'active' \
                 AND (l.source_rid IN ({placeholders}) OR l.target_rid IN ({placeholders})) \
                 ORDER BY l.created_at, l.source_rid, l.target_rid"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(
                rusqlite::params_from_iter(chunk.iter().chain(chunk.iter()).copied()),
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                },
            )?;
            for row in rows {
                let (a, b, ns_a, ns_b) = row?;
                linked.entry(a.clone()).or_default().push((b.clone(), ns_b));
                linked.entry(b).or_default().push((a, ns_a));
            }
        }
        // Three disputes per hit, ledger first (it carries a priority), the
        // remaining slots from links. Both sources share the cap and the prose
        // notes; the field stays a bounded signal rather than a listing.
        const MAX_DISPUTES: usize = 3;
        for r in results.iter_mut() {
            let Some(others) = linked.get(&r.rid) else {
                continue;
            };
            for (other, other_ns) in others.iter() {
                if other_ns != &r.namespace {
                    continue;
                }
                if r.disputed_with.len() >= MAX_DISPUTES {
                    break;
                }
                if !r.disputed_with.contains(other) {
                    r.disputed_with.push(other.clone());
                }
                // The ledger stamp above already names this counterpart when
                // both sources know about it; keep one note per counterpart.
                if !r.why_retrieved.iter().any(|w| w.contains(other)) {
                    r.why_retrieved.push(format!(
                        "⚠ recorded contradiction with {other} — verify before relying"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Task 26 — burn down open conflicts by auto-resolving the unambiguous
    /// ones and leaving the genuinely ambiguous / high-stakes ones for an
    /// operator. Dry-run first.
    ///
    /// Auto-resolution policy (deliberately conservative): a conflict is
    /// auto-resolved only when it is low/medium priority AND of a type where
    /// "newer value supersedes" is clearly correct (temporal / preference /
    /// minor / consolidation). The newer memory (by `created_at`) wins; the
    /// older is tombstoned via [`Self::resolve_conflict`]. Identity facts and
    /// high/critical conflicts are always routed to an operator — the engine
    /// never silently picks a winner on something load-bearing.
    pub fn auto_resolve_conflicts(&self, dry_run: bool) -> Result<ConflictBurndownReport> {
        let mut report = ConflictBurndownReport {
            dry_run,
            ..Default::default()
        };
        if !dry_run {
            crate::conflict::dismiss_conflicts_across_namespaces(self)?;
        }
        let open = self.get_conflicts(Some("open"), None, None, None, None, 10_000)?;
        report.open_before = open.len();

        for c in open {
            // A real run dismissed these above, so a preview must not count them.
            if dry_run
                && crate::conflict::in_different_namespaces(&self.conn(), &c.memory_a, &c.memory_b)?
            {
                report.open_before -= 1;
                continue;
            }
            let unambiguous = matches!(c.priority.as_str(), "low" | "medium")
                && matches!(
                    c.conflict_type.as_str(),
                    "temporal" | "preference" | "minor" | "consolidation"
                );
            if !unambiguous {
                report.routed_to_operator += 1;
                continue;
            }

            // Newer fact supersedes. If either memory is missing (already
            // gone), don't guess — route to operator.
            let created_a = self.get_untracked(&c.memory_a)?.map(|m| m.created_at);
            let created_b = self.get_untracked(&c.memory_b)?.map(|m| m.created_at);
            let (strategy, winner) = match (created_a, created_b) {
                (Some(ca), Some(cb)) if ca >= cb => ("keep_a", c.memory_a.clone()),
                (Some(_), Some(_)) => ("keep_b", c.memory_b.clone()),
                _ => {
                    report.routed_to_operator += 1;
                    continue;
                }
            };

            if dry_run {
                report.auto_resolved += 1;
                if report.sample_resolved.len() < 50 {
                    report.sample_resolved.push(c.conflict_id.clone());
                }
                continue;
            }

            match self.resolve_conflict(
                &c.conflict_id,
                strategy,
                Some(&winner),
                None,
                Some("auto-resolved: newer value supersedes (task 26)"),
            ) {
                Ok(_) => {
                    report.auto_resolved += 1;
                    if report.sample_resolved.len() < 50 {
                        report.sample_resolved.push(c.conflict_id);
                    }
                }
                Err(e) => report.errors.push(format!("{}: {e}", c.conflict_id)),
            }
        }

        tracing::info!(
            target: "yantrikdb::audit::conflict",
            open_before = report.open_before,
            auto_resolved = report.auto_resolved,
            routed_to_operator = report.routed_to_operator,
            errors = report.errors.len(),
            "conflict burn-down complete",
        );

        Ok(report)
    }

    /// Best-effort provenance for a resolution.
    ///
    /// The edge is an audit trail; it must not be able to veto the decision the
    /// `conflicts` row already records. `link()` runs the supersedes gate, which
    /// legitimately refuses an edge when the target already has a selected
    /// successor, when the edge would close a chain, or when the endpoints are
    /// in different namespaces or already tombstoned, or when the chain walk hits its cap. On `main` those conflicts
    /// resolve; they must keep resolving.
    ///
    /// Only the gate's own refusals are absorbed. Anything else — a database
    /// error, a lock, a corrupt row — propagates, because swallowing that would
    /// turn a broken store into a silent "no provenance".
    fn link_provenance(&self, source: &str, target: &str, link_type: LinkType) -> Result<()> {
        match self.link(
            source,
            &RecordLink {
                target_rid: target.to_string(),
                link_type,
            },
        ) {
            Ok(_) => Ok(()),
            Err(
                e @ (YantrikDbError::SupersedeConflict { .. }
                | YantrikDbError::SupersedeCycle { .. }
                | YantrikDbError::ChainTraversalLimit { .. }
                | YantrikDbError::InvalidLinkEndpoints { .. }),
            ) => {
                tracing::warn!(
                    target: "yantrikdb::conflict",
                    source,
                    target_rid = target,
                    "provenance edge refused by the supersedes gate; the resolution stands ({e})"
                );
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// Resolve a conflict with a chosen strategy.
    ///
    /// Strategies:
    ///   - keep_a: tombstone memory_b, keep memory_a
    ///   - keep_b: tombstone memory_a, keep memory_b
    ///
    ///     When the loser is a consolidated summary, only the memories behind
    ///     it that state the losing claim go with it; the others come back to
    ///     recall. A summary made from the loser is undone in the same way.
    ///   - keep_both: mark resolved, keep both memories
    ///   - merge: create new memory (new_text required), tombstone both
    ///
    /// For structural `supersede_merge` conflicts (concurrent `supersedes`
    /// successors of one predecessor), `keep_a`, `keep_b`, `keep_both`, and
    /// `supersede_select` route through the structural resolver: neither
    /// memory is tombstoned, the chosen candidate edge becomes `selected` (with
    /// cycle checking) while other candidates stay `rejected_conflict`, and a
    /// single replayable `conflict_resolve` op is emitted.
    ///
    /// A conflict between two namespaces takes only keep_both.
    pub fn resolve_conflict(
        &self,
        conflict_id: &str,
        strategy: &str,
        winner_rid: Option<&str>,
        new_text: Option<&str>,
        resolution_note: Option<&str>,
    ) -> Result<ConflictResolutionResult> {
        let conflict = self
            .get_conflict(conflict_id)?
            .ok_or_else(|| YantrikDbError::NotFound(format!("conflict: {}", conflict_id)))?;

        if conflict.status != "open" {
            return Err(YantrikDbError::SyncError(format!(
                "conflict {} is already {}",
                conflict_id, conflict.status
            )));
        }

        // Structural supersede_merge conflicts (concurrent successors of one
        // record, surfaced by the replication fold) must NOT go through the
        // generic keep_a/keep_b/merge path that tombstones a memory. Dispatch
        // them to the dedicated structural resolver (atomically re-select one
        // candidate edge, reject the others, emit one replayable resolution op).
        if conflict.conflict_type == "supersede_merge" {
            return self.resolve_supersede_merge_conflict(
                &conflict,
                strategy,
                winner_rid,
                resolution_note,
            );
        }

        // #483: one namespace must not delete a memory of another.
        if strategy != "keep_both" {
            let conn = self.conn();
            let (a, b) = (&conflict.memory_a, &conflict.memory_b);
            if crate::conflict::in_different_namespaces(&conn, a, b)? {
                return Err(YantrikDbError::InvalidInput(format!(
                    "conflict {conflict_id} is between two namespaces, and '{strategy}' \
                     would delete a memory because of the other one; dismiss it or use \
                     keep_both"
                )));
            }
            if let Some(winner) = winner_rid {
                if crate::conflict::in_different_namespaces(&conn, winner, a)?
                    || crate::conflict::in_different_namespaces(&conn, winner, b)?
                {
                    return Err(YantrikDbError::InvalidInput(format!(
                        "winner {winner} is in another namespace than conflict {conflict_id}"
                    )));
                }
            }
        }

        let ts = now();
        let actor_id = self.actor_id.clone();
        let mut loser_tombstoned = false;
        let mut new_memory_rid = None;

        let (effective_winner, loser_rid) = match strategy {
            "keep_a" => {
                let winner = winner_rid.unwrap_or(&conflict.memory_a);
                let loser = if winner == conflict.memory_a {
                    &conflict.memory_b
                } else {
                    &conflict.memory_a
                };
                // Provenance before the tombstone. The resolution decides that
                // one record beats the other, and that decision is what
                // `record_links` exists for: `forget` marks the edge
                // broken_target_forgotten instead of deleting it, so the audit
                // trail survives while the edge leaves the active view.
                self.link_provenance(winner, loser, LinkType::Supersedes)?;
                self.forget_loser(&conflict, winner, loser)?;
                loser_tombstoned = true;
                (Some(winner.to_string()), Some(loser.to_string()))
            }
            "keep_b" => {
                let winner = winner_rid.unwrap_or(&conflict.memory_b);
                let loser = if winner == conflict.memory_b {
                    &conflict.memory_a
                } else {
                    &conflict.memory_b
                };
                // Provenance before the tombstone. The resolution decides that
                // one record beats the other, and that decision is what
                // `record_links` exists for: `forget` marks the edge
                // broken_target_forgotten instead of deleting it, so the audit
                // trail survives while the edge leaves the active view.
                self.link_provenance(winner, loser, LinkType::Supersedes)?;
                self.forget_loser(&conflict, winner, loser)?;
                loser_tombstoned = true;
                (Some(winner.to_string()), Some(loser.to_string()))
            }
            "keep_both" => (None, None),
            "merge" => {
                let text = new_text.ok_or_else(|| {
                    YantrikDbError::SyncError("merge strategy requires new_text".to_string())
                })?;
                let mem_a = self.get_untracked(&conflict.memory_a)?;
                let mem_b = self.get_untracked(&conflict.memory_b)?;
                let imp_a = mem_a.as_ref().map(|m| m.importance).unwrap_or(0.5);
                let imp_b = mem_b.as_ref().map(|m| m.importance).unwrap_or(0.5);
                let merged_importance = imp_a.max(imp_b);

                let zero_emb = vec![0.0f32; self.embedding_dim];
                let meta = serde_json::json!({
                    "merged_from": [conflict.memory_a, conflict.memory_b],
                    "conflict_id": conflict_id,
                });
                let merge_ns = mem_a
                    .as_ref()
                    .map(|m| m.namespace.as_str())
                    .unwrap_or("default");
                // A merge must create the record ONCE. The record and the two
                // tombstones are separate commits and the `conflicts` row is
                // written last, so an interrupted merge leaves the conflict open
                // and the next run would write a second record; two writers
                // entering together pass the "already resolved" guard and do the
                // same. Both are measured. A lookup before `record()` does not
                // close the second case (check-then-act); the store's idempotency
                // claim does, because it is committed WITH the record and
                // ON CONFLICT DO NOTHING keys it on the conflict id.
                let merge_key = format!("merge:{conflict_id}");
                let write = self.record_with_idempotency(
                    text,
                    "semantic",
                    merged_importance,
                    0.0,
                    604800.0,
                    &meta,
                    &zero_emb,
                    merge_ns,
                    0.8,
                    "general",
                    "user",
                    None,
                    Some(&merge_key),
                    None,
                );
                // The key is the conflict id, so a conflict on it means exactly
                // one thing: this merge's record already exists. A resume whose
                // payload differs — the merged importance is max(imp_a, imp_b),
                // and importance recalibration moves sources in between — must
                // continue with the record that is there. Refusing here would
                // leave the conflict open and unresolvable for good, because
                // every later attempt computes the same new digest.
                let rid = match write {
                    Ok(rid) => rid,
                    Err(YantrikDbError::IdempotencyConflict { existing_rid, .. })
                        if !existing_rid.is_empty() =>
                    {
                        existing_rid
                    }
                    Err(e) => return Err(e),
                };
                new_memory_rid = Some(rid.clone());

                // A merge builds a NEW record and tombstones both sources.
                // `metadata.merged_from` is a blob nobody joins on; these two
                // edges are the path back. `DerivedFrom`, not `Supersedes`: the
                // merged record is built from both sources and claims no
                // "newer is better" over them.
                for source in [&conflict.memory_a, &conflict.memory_b] {
                    self.link_provenance(&rid, source, LinkType::DerivedFrom)?;
                }

                // Settled, not asked to be forgotten: the text stays (#467).
                self.forget_keep_text(&conflict.memory_a, None)?;
                self.forget_keep_text(&conflict.memory_b, None)?;
                loser_tombstoned = true;

                (Some(rid), None)
            }
            _ => {
                return Err(YantrikDbError::SyncError(format!(
                    "unknown resolution strategy: {}",
                    strategy
                )));
            }
        };

        // Update the conflict record
        self.conn().execute(
            "UPDATE conflicts SET
             status = 'resolved',
             resolved_at = ?1,
             resolved_by = ?2,
             strategy = ?3,
             winner_rid = ?4,
             resolution_note = ?5
             WHERE conflict_id = ?6",
            params![
                ts,
                actor_id,
                strategy,
                effective_winner,
                resolution_note,
                conflict_id
            ],
        )?;

        // Log to oplog for replication
        self.log_op(
            "conflict_resolve",
            Some(conflict_id),
            &serde_json::json!({
                "conflict_id": conflict_id,
                "strategy": strategy,
                "winner_rid": effective_winner,
                "loser_rid": loser_rid,
                "new_text": new_text,
                "resolution_note": resolution_note,
                "resolved_at": ts,
                "resolved_by": actor_id,
            }),
            None,
        )?;

        Ok(ConflictResolutionResult {
            conflict_id: conflict_id.to_string(),
            strategy: strategy.to_string(),
            winner_rid: effective_winner,
            loser_tombstoned,
            new_memory_rid,
        })
    }

    /// Resolve a structural `supersede_merge` conflict by selecting which
    /// concurrent successor keeps the active `selected` `supersedes` edge to
    /// the shared predecessor.
    ///
    /// Neither candidate memory is tombstoned: both remain active, the chosen
    /// candidate's edge becomes `selected`, the other candidate edge(s) remain
    /// durably retained as `rejected_conflict`, and one replayable
    /// `conflict_resolve` op is emitted.
    pub fn resolve_supersede_merge(
        &self,
        conflict_id: &str,
        winner_rid: &str,
        resolution_note: Option<&str>,
    ) -> Result<ConflictResolutionResult> {
        let conflict = self
            .get_conflict(conflict_id)?
            .ok_or_else(|| YantrikDbError::NotFound(format!("conflict: {}", conflict_id)))?;

        if conflict.conflict_type != "supersede_merge" {
            return Err(YantrikDbError::InvalidInput(format!(
                "conflict {conflict_id} has type '{}', expected 'supersede_merge'",
                conflict.conflict_type
            )));
        }

        let strategy = if winner_rid == conflict.memory_a {
            "keep_a"
        } else if winner_rid == conflict.memory_b {
            "keep_b"
        } else {
            "supersede_select"
        };

        self.resolve_conflict(
            conflict_id,
            strategy,
            Some(winner_rid),
            None,
            resolution_note,
        )
    }

    fn resolve_supersede_merge_conflict(
        &self,
        conflict: &Conflict,
        strategy: &str,
        winner_rid: Option<&str>,
        resolution_note: Option<&str>,
    ) -> Result<ConflictResolutionResult> {
        let conflict_id = &conflict.conflict_id;

        let predecessor_from_reason: Option<String> =
            serde_json::from_str::<serde_json::Value>(&conflict.detection_reason)
                .ok()
                .and_then(|v| {
                    v.get("predecessor")
                        .and_then(|p| p.as_str())
                        .map(str::to_string)
                });

        let chosen_winner: Option<String> = match strategy {
            "keep_a" => Some(winner_rid.unwrap_or(&conflict.memory_a).to_string()),
            "keep_b" => Some(winner_rid.unwrap_or(&conflict.memory_b).to_string()),
            "supersede_select" => {
                let w = winner_rid.ok_or_else(|| {
                    YantrikDbError::InvalidInput(format!(
                        "conflict {conflict_id}: strategy 'supersede_select' requires winner_rid"
                    ))
                })?;
                Some(w.to_string())
            }
            "keep_both" => None,
            "merge" => {
                return Err(YantrikDbError::InvalidInput(format!(
                    "conflict {conflict_id} is structural (supersede_merge: concurrent \
                     successors of one record) and cannot use 'merge'; use 'keep_a', \
                     'keep_b', 'keep_both', or 'supersede_select'"
                )));
            }
            _ => {
                return Err(YantrikDbError::InvalidInput(format!(
                    "unknown resolution strategy for supersede_merge conflict {conflict_id}: {strategy}"
                )));
            }
        };

        let ts = now();
        let actor_id = self.actor_id.clone();
        let applied_generation: i64 = self.search_state.load().generation as i64;

        let conn = self.conn();
        let predecessor_rid = match predecessor_from_reason {
            Some(p) => p,
            None => conn
                .query_row(
                    "SELECT a.target_rid \
                     FROM record_links a \
                     JOIN record_links b ON a.target_rid = b.target_rid \
                     WHERE a.source_rid = ?1 AND b.source_rid = ?2 \
                       AND a.link_type = 'supersedes' AND b.link_type = 'supersedes' \
                       AND a.status = 'active' AND b.status = 'active' \
                     LIMIT 1",
                    params![conflict.memory_a, conflict.memory_b],
                    |r| r.get::<_, String>(0),
                )
                .map_err(|_| {
                    YantrikDbError::InvalidInput(format!(
                        "conflict {conflict_id} is missing predecessor metadata and active candidate edges"
                    ))
                })?,
        };

        if let Some(ref w) = chosen_winner {
            let mut allowed_sources = vec![conflict.memory_a.clone(), conflict.memory_b.clone()];
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&conflict.detection_reason) {
                if let Some(edges) = val.get("edges").and_then(|e| e.as_array()) {
                    for eid in edges.iter().filter_map(|e| e.as_str()) {
                        if let Some(src) = conn
                            .query_row(
                                "SELECT source_rid FROM record_links WHERE link_id = ?1",
                                params![eid],
                                |r| r.get::<_, String>(0),
                            )
                            .optional()?
                        {
                            if !allowed_sources.contains(&src) {
                                allowed_sources.push(src);
                            }
                        }
                    }
                }
            }
            if !allowed_sources.iter().any(|s| s == w) {
                return Err(YantrikDbError::InvalidInput(format!(
                    "winner {w} is not a candidate successor in supersede_merge conflict {conflict_id}"
                )));
            }
        }

        let sp = crate::engine::savepoint::SavepointGuard::new(&conn, "resolve_supersede_merge")?;

        if let Some(ref w) = chosen_winner {
            Self::select_supersedes_candidate(&conn, &predecessor_rid, w)?;
        } else {
            let has_selected: bool = conn.query_row(
                "SELECT EXISTS( \
                     SELECT 1 FROM record_links \
                     WHERE target_rid = ?1 AND link_type = 'supersedes' \
                       AND status = 'active' AND selection_state = 'selected' \
                 )",
                params![predecessor_rid],
                |r| r.get(0),
            )?;
            if !has_selected {
                Self::refold_supersedes_target(&conn, &predecessor_rid)?;
            }
        }

        let updated = conn.execute(
            "UPDATE conflicts SET \
             status = 'resolved', \
             resolved_at = ?1, \
             resolved_by = ?2, \
             strategy = ?3, \
             winner_rid = ?4, \
             resolution_note = ?5 \
             WHERE conflict_id = ?6 AND status = 'open'",
            params![
                ts,
                actor_id,
                strategy,
                chosen_winner,
                resolution_note,
                conflict_id,
            ],
        )?;
        if updated == 0 {
            return Err(YantrikDbError::SyncError(format!(
                "conflict {conflict_id} is no longer open"
            )));
        }

        self.log_op_in_tx(
            &conn,
            "conflict_resolve",
            Some(conflict_id),
            &serde_json::json!({
                "conflict_id": conflict_id,
                "conflict_type": "supersede_merge",
                "predecessor_rid": predecessor_rid,
                "strategy": strategy,
                "winner_rid": chosen_winner,
                "loser_rid": serde_json::Value::Null,
                "new_text": serde_json::Value::Null,
                "resolution_note": resolution_note,
                "resolved_at": ts,
                "resolved_by": actor_id,
            }),
            None,
            None,
            applied_generation,
            None,
        )?;

        sp.release()?;

        Ok(ConflictResolutionResult {
            conflict_id: conflict_id.clone(),
            strategy: strategy.to_string(),
            winner_rid: chosen_winner,
            loser_tombstoned: false,
            new_memory_rid: None,
        })
    }

    // ── Substitution category APIs (V14) ──

    /// Reclassify a conflict and learn from the diff tokens.
    ///
    /// When a user says "this redundancy is actually a conflict," this method:
    /// 1. Extracts differing tokens between the two memories
    /// 2. Learns them into substitution categories (creates/extends categories)
    /// 3. Updates the conflict type and priority
    pub fn reclassify_conflict(
        &self,
        conflict_id: &str,
        new_type: &str,
    ) -> Result<ReclassifyResult> {
        let conflict = self
            .get_conflict(conflict_id)?
            .ok_or_else(|| YantrikDbError::NotFound(format!("conflict: {}", conflict_id)))?;

        if conflict.conflict_type == "supersede_merge" {
            return Err(YantrikDbError::InvalidInput(format!(
                "conflict {conflict_id} is structural (supersede_merge) and cannot be reclassified"
            )));
        }

        let old_type = conflict.conflict_type.clone();

        // Get memory texts
        let mem_a = self.get_untracked(&conflict.memory_a)?;
        let mem_b = self.get_untracked(&conflict.memory_b)?;
        let text_a = mem_a.map(|m| m.text).unwrap_or_default();
        let text_b = mem_b.map(|m| m.text).unwrap_or_default();

        // Decrypt if needed
        let text_a = self.decrypt_text(&text_a).unwrap_or(text_a);
        let text_b = self.decrypt_text(&text_b).unwrap_or(text_b);

        // Extract differing tokens (symmetric difference)
        let words_a: std::collections::HashSet<String> = text_a
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();
        let words_b: std::collections::HashSet<String> = text_b
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();

        let diff_a: Vec<String> = words_a.difference(&words_b).cloned().collect();
        let diff_b: Vec<String> = words_b.difference(&words_a).cloned().collect();

        let ts = now();
        let hlc_ts = self.tick_hlc();
        let hlc_bytes = hlc_ts.to_bytes().to_vec();
        let actor = self.actor_id.clone();
        let mut learned_members = Vec::new();
        let mut category_created = None;

        // Pre-classify: find which diff tokens already belong to categories
        let cats_a: Vec<(String, Option<(String, String)>)> = diff_a
            .iter()
            .map(|t| (t.clone(), self.find_member_category(t)))
            .collect();
        let cats_b: Vec<(String, Option<(String, String)>)> = diff_b
            .iter()
            .map(|t| (t.clone(), self.find_member_category(t)))
            .collect();

        // Separate known-category tokens from unknown tokens
        let known_a: Vec<(&str, &str, &str)> = cats_a
            .iter()
            .filter_map(|(t, c)| {
                c.as_ref()
                    .map(|(id, name)| (t.as_str(), id.as_str(), name.as_str()))
            })
            .collect();
        let known_b: Vec<(&str, &str, &str)> = cats_b
            .iter()
            .filter_map(|(t, c)| {
                c.as_ref()
                    .map(|(id, name)| (t.as_str(), id.as_str(), name.as_str()))
            })
            .collect();

        // Track which tokens have been processed to avoid double-adding
        let mut processed: std::collections::HashSet<String> = std::collections::HashSet::new();

        // Strategy 1: Both sides have known category members → reinforce or cross-learn
        for &(token_a, cat_id_a, cat_name_a) in &known_a {
            for &(token_b, cat_id_b, _cat_name_b) in &known_b {
                if cat_id_a == cat_id_b {
                    // Same category — reinforce confidence.
                    //
                    // `source` only moves UP the ladder (sol #83 r3). This UPDATE
                    // bypasses add_member_to_category, so it must apply the SAME
                    // policy rather than its own: it used to rewrite `source` to
                    // 'user_confirmed' unconditionally, which quietly rebranded
                    // SEED members as runtime ones. reset_category_to_seed deletes
                    // `source != 'seed'`, so a reclassify of two seeded tokens
                    // (e.g. postgresql/mysql, both seeded into "databases") made
                    // them deletable by a later reset; the gossip trigger, which
                    // keys on `source != 'seed'`, also then read an untouched seed
                    // category as user-expanded.
                    //
                    // Confidence reinforcement is not provenance and applies to
                    // every row: the user did confirm these two substitute.
                    let rank_user_confirmed = Self::member_source_rank("user_confirmed");
                    self.conn().execute(
                        &format!(
                            "UPDATE substitution_members SET \
                               confidence = 1.0, \
                               source = CASE WHEN ?1 > {MEMBER_SOURCE_RANK_SQL} \
                                             THEN 'user_confirmed' ELSE source END, \
                               updated_at = ?2 \
                             WHERE category_id = ?3 \
                               AND (token_normalized = ?4 OR token_normalized = ?5)"
                        ),
                        params![rank_user_confirmed, ts, cat_id_a, token_a, token_b],
                    )?;
                    if processed.insert(token_a.to_string()) {
                        learned_members.push(LearnedMember {
                            token: token_a.to_string(),
                            category_name: cat_name_a.to_string(),
                            is_new: false,
                        });
                    }
                    if processed.insert(token_b.to_string()) {
                        learned_members.push(LearnedMember {
                            token: token_b.to_string(),
                            category_name: cat_name_a.to_string(),
                            is_new: false,
                        });
                    }
                }
                // Different categories: don't auto-merge
            }
        }

        // Strategy 2: One side has a known member, other side doesn't
        // Only add the BEST matching unknown token per category (not all unknowns)
        // Filter out stopwords and very short tokens
        let is_meaningful =
            |t: &str| -> bool { t.len() >= 3 && !RECLASSIFY_STOPWORDS.contains(&t) };

        // known_a tokens → find best unknown match in diff_b
        for &(token_a, cat_id_a, cat_name_a) in &known_a {
            if processed.contains(token_a) {
                continue;
            }
            let unknown_b: Vec<&str> = diff_b
                .iter()
                .map(|s| s.as_str())
                .filter(|t| {
                    is_meaningful(t)
                        && !processed.contains(*t)
                        && self.find_member_category(t).is_none()
                })
                .collect();
            // Only learn if there's exactly one meaningful unknown — ambiguity = skip
            if unknown_b.len() == 1 {
                let token_b = unknown_b[0];
                // is_new is what add_member_to_category REPORTS, not what this
                // branch hopes: the member may already exist (then it is promoted,
                // not created). Hardcoding `true` published a fiction to the oplog
                // and to the Python caller (sol #83 r2).
                let added = self.add_member_to_category(
                    cat_id_a,
                    token_b,
                    token_b,
                    1.0,
                    "user_confirmed",
                    ts,
                    &hlc_bytes,
                    &actor,
                )?;
                processed.insert(token_b.to_string());
                learned_members.push(LearnedMember {
                    token: token_b.to_string(),
                    category_name: cat_name_a.to_string(),
                    is_new: added,
                });
            }
        }

        // known_b tokens → find best unknown match in diff_a
        for &(token_b, cat_id_b, cat_name_b) in &known_b {
            if processed.contains(token_b) {
                continue;
            }
            let unknown_a: Vec<&str> = diff_a
                .iter()
                .map(|s| s.as_str())
                .filter(|t| {
                    is_meaningful(t)
                        && !processed.contains(*t)
                        && self.find_member_category(t).is_none()
                })
                .collect();
            if unknown_a.len() == 1 {
                let token_a = unknown_a[0];
                // Report what add_member_to_category actually did — see the twin
                // site above.
                let added = self.add_member_to_category(
                    cat_id_b,
                    token_a,
                    token_a,
                    1.0,
                    "user_confirmed",
                    ts,
                    &hlc_bytes,
                    &actor,
                )?;
                processed.insert(token_a.to_string());
                learned_members.push(LearnedMember {
                    token: token_a.to_string(),
                    category_name: cat_name_b.to_string(),
                    is_new: added,
                });
            }
        }

        // Strategy 3: Neither side known — only create provisional category
        // for recurring meaningful-token pairs (requires 2+ prior occurrences)
        if known_a.is_empty() && known_b.is_empty() {
            let meaningful_a: Vec<&str> = diff_a
                .iter()
                .map(|s| s.as_str())
                .filter(|t| is_meaningful(t))
                .collect();
            let meaningful_b: Vec<&str> = diff_b
                .iter()
                .map(|s| s.as_str())
                .filter(|t| is_meaningful(t))
                .collect();

            if meaningful_a.len() == 1 && meaningful_b.len() == 1 {
                let ta = meaningful_a[0];
                let tb = meaningful_b[0];
                let recurrence = self.count_reclassify_pair_occurrences(ta, tb);
                if recurrence >= 1 {
                    let prov_name = format!("learned_{}_{}", ta, tb);
                    // `learned_{a}_{b}` can already exist while NEITHER token is
                    // a known member: find_member_category (which fed known_a /
                    // known_b above) matches only `m.status = 'active'`, so a
                    // category ingested via learn_category_members with
                    // source="llm_suggested" — whose members are 'pending' — is
                    // invisible here and lands us in this branch on a name that
                    // is already taken.
                    let (cat_id, created) = self.ensure_substitution_category(
                        &prov_name,
                        "provisional",
                        ts,
                        &hlc_bytes,
                        &actor,
                    )?;
                    let ta_added = self.add_member_to_category(
                        &cat_id,
                        ta,
                        ta,
                        1.0,
                        "user_confirmed",
                        ts,
                        &hlc_bytes,
                        &actor,
                    )?;
                    let tb_added = self.add_member_to_category(
                        &cat_id,
                        tb,
                        tb,
                        1.0,
                        "user_confirmed",
                        ts,
                        &hlc_bytes,
                        &actor,
                    )?;
                    // Report what actually happened, not what this branch
                    // intended: on a pre-existing name we created no category,
                    // and add_member_to_category returns whether the member was
                    // really added (its UNIQUE(category_id, token_normalized)
                    // ignore is a legitimate semantic no-op). Hardcoding
                    // `Some(name)` / `is_new: true` published that fiction to the
                    // oplog and to the Python caller.
                    if created {
                        category_created = Some(prov_name.clone());
                    }
                    learned_members.push(LearnedMember {
                        token: ta.to_string(),
                        category_name: prov_name.clone(),
                        is_new: ta_added,
                    });
                    learned_members.push(LearnedMember {
                        token: tb.to_string(),
                        category_name: prov_name,
                        is_new: tb_added,
                    });
                }
            }
        }

        // Update conflict type and priority
        let new_conflict_type = ConflictType::from_str(new_type);
        let new_priority = new_conflict_type.default_priority();
        self.conn().execute(
            "UPDATE conflicts SET conflict_type = ?1, priority = ?2 WHERE conflict_id = ?3",
            params![new_type, new_priority, conflict_id],
        )?;

        // Log to oplog
        self.log_op(
            "conflict_reclassify",
            Some(conflict_id),
            &serde_json::json!({
                "conflict_id": conflict_id,
                "old_type": old_type,
                "new_type": new_type,
                "diff_a": diff_a,
                "diff_b": diff_b,
                "learned_members": learned_members.iter().map(|m| {
                    serde_json::json!({"token": m.token, "category": m.category_name, "is_new": m.is_new})
                }).collect::<Vec<_>>(),
                "category_created": category_created,
            }),
            None,
        )?;

        Ok(ReclassifyResult {
            conflict_id: conflict_id.to_string(),
            old_type,
            new_type: new_type.to_string(),
            learned_members,
            category_created,
        })
    }

    /// List all substitution categories with member counts, each with the
    /// mode the conflict scan actually applies (`effective_mode`) and where it
    /// comes from (`mode_source`). `conflict_mode` stays the stored column.
    pub fn substitution_categories(&self) -> Result<Vec<SubstitutionCategory>> {
        let registry = self.relation_registry();
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT c.id, c.name, c.conflict_mode, c.status,
                    (SELECT COUNT(*) FROM substitution_members m
                     WHERE m.category_id = c.id AND m.status = 'active') as member_count
             FROM substitution_categories c
             ORDER BY c.name",
        )?;

        let cats = stmt
            .query_map([], |row| {
                let name: String = row.get(1)?;
                let conflict_mode: String = row.get(2)?;
                let (mode, source) = crate::relation_registry::effective_category_mode(
                    &registry,
                    &name,
                    &conflict_mode,
                );
                Ok(SubstitutionCategory {
                    id: row.get(0)?,
                    name,
                    conflict_mode,
                    status: row.get(3)?,
                    member_count: row.get(4)?,
                    effective_mode: mode.as_str().to_string(),
                    mode_source: source.as_str().to_string(),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(cats)
    }

    /// List members of a specific substitution category.
    pub fn substitution_members(&self, category_name: &str) -> Result<Vec<SubstitutionMember>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT m.id, c.name, m.token_normalized, m.token_display,
                    m.confidence, m.source, m.status
             FROM substitution_members m
             JOIN substitution_categories c ON c.id = m.category_id
             WHERE c.name = ?1
             ORDER BY m.confidence DESC, m.token_normalized",
        )?;

        let members = stmt
            .query_map(params![category_name], |row| {
                Ok(SubstitutionMember {
                    id: row.get(0)?,
                    category_name: row.get(1)?,
                    token_normalized: row.get(2)?,
                    token_display: row.get(3)?,
                    confidence: row.get(4)?,
                    source: row.get(5)?,
                    status: row.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(members)
    }

    /// Ingest new members into a category (from LLM gossip or manual input).
    ///
    /// Creates the category if it doesn't exist. Returns number of new members added.
    pub fn learn_category_members(
        &self,
        category_name: &str,
        members: &[(String, f64)],
        source: &str,
    ) -> Result<usize> {
        let ts = now();
        let hlc_ts = self.tick_hlc();
        let hlc_bytes = hlc_ts.to_bytes().to_vec();
        let actor = self.actor_id.clone();

        // Find or create category. This site was already correct in shape — it
        // re-read by name instead of trusting a fresh id — but SELECT-then-INSERT
        // is a TOCTOU: two concurrent ingests both see "absent" and one takes a
        // UNIQUE(name) violation. The shared helper closes that by letting the
        // INSERT arbitrate and reading back the winner.
        let (cat_id, created) =
            self.ensure_substitution_category(category_name, "active", ts, &hlc_bytes, &actor)?;
        if created {
            self.log_op(
                "category_create",
                None,
                &serde_json::json!({
                    "category_id": cat_id,
                    "name": category_name,
                    "source": source,
                }),
                None,
            )?;
        }

        // (No local `status` here: add_member_to_category derives it from
        // `source` itself. A dead duplicate of that policy sat here for
        // releases — the kind of thing someone eventually "fixes" by wiring it
        // up and forking the rule. sol #83 r3.)
        let mut added = 0;

        for (token, confidence) in members {
            let normalized = token.to_lowercase();
            let display = token.clone();
            let was_added = self.add_member_to_category(
                &cat_id,
                &normalized,
                &display,
                *confidence,
                source,
                ts,
                &hlc_bytes,
                &actor,
            )?;
            if was_added {
                added += 1;
            }
        }

        // Log to oplog
        self.log_op(
            "member_add",
            None,
            &serde_json::json!({
                "category_id": cat_id,
                "category_name": category_name,
                "source": source,
                "members_added": added,
                "total_submitted": members.len(),
            }),
            None,
        )?;

        Ok(added)
    }

    /// Reset a substitution category to its seed state by removing all non-seed members.
    /// Returns the number of members removed.
    pub fn reset_category_to_seed(&self, category_name: &str) -> Result<usize> {
        let conn = self.conn();
        let cat_id: String = conn
            .query_row(
                "SELECT id FROM substitution_categories WHERE name = ?1",
                params![category_name],
                |row| row.get(0),
            )
            .map_err(|_| YantrikDbError::NotFound(format!("category: {}", category_name)))?;

        let removed = conn.execute(
            "DELETE FROM substitution_members
             WHERE category_id = ?1 AND source != 'seed'",
            params![cat_id],
        )?;
        drop(conn);

        self.log_op(
            "category_reset",
            None,
            &serde_json::json!({
                "category_id": cat_id,
                "category_name": category_name,
                "members_removed": removed,
            }),
            None,
        )?;

        Ok(removed)
    }

    // ── Internal helpers for substitution categories ──

    fn find_member_category(&self, token: &str) -> Option<(String, String)> {
        self.conn()
            .query_row(
                "SELECT c.id, c.name FROM substitution_members m
             JOIN substitution_categories c ON c.id = m.category_id
             WHERE m.token_normalized = ?1 AND m.status = 'active'
             LIMIT 1",
                params![token],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )
            .ok()
    }

    /// Find-or-create a substitution category by its UNIQUE `name`. Returns the
    /// id the table actually holds, and whether THIS call created it.
    ///
    /// **Why the id must be re-read, never assumed (sol #83 finding 2).**
    /// `substitution_categories.name` is UNIQUE while `id` is a freshly-minted
    /// surrogate. A fresh-id + `INSERT OR IGNORE` therefore skips the row on a
    /// name collision and leaves the fresh id naming NOTHING — and every caller
    /// here goes on to attach members with it, hitting the
    /// `substitution_members.category_id` REFERENCES FK (enforced:
    /// `PRAGMA foreign_keys=ON`). The surviving row's id is the only usable one,
    /// so the winner is re-read rather than presumed to be ours.
    ///
    /// **Why `ON CONFLICT DO NOTHING` + re-read and not `SELECT`-then-`INSERT`.**
    /// The latter is a TOCTOU: two callers both read "absent", both insert, and
    /// one takes a UNIQUE violation. Letting the INSERT arbitrate and then
    /// reading whoever won serializes against a concurrent creator — the
    /// `graph_ops::ensure_proposition` shape, whose rationale (recover the
    /// winner from the conflict rather than assume it) applies here for the same
    /// reason: the name, not the id, is the real key.
    ///
    /// **One guard across both statements** (sol #83 r2): `conn()` is public, so
    /// re-acquiring between the INSERT and the read-back would let a raw caller
    /// delete the row in between (→ spurious `NoRows`) or delete-and-recreate it
    /// (→ `inserted > 0` true while the id we return belongs to someone else's
    /// row). Holding the lock across the pair makes "who won" a question with one
    /// answer. Callers must therefore NOT hold the conn lock when calling this.
    fn ensure_substitution_category(
        &self,
        name: &str,
        status: &str,
        ts: f64,
        hlc_bytes: &[u8],
        actor: &str,
    ) -> Result<(String, bool)> {
        let fresh_id = crate::id::new_id();
        let conn = self.conn();
        let inserted = conn.execute(
            "INSERT INTO substitution_categories
             (id, name, conflict_mode, status, created_at, updated_at, hlc, origin_actor)
             VALUES (?1, ?2, 'exclusive', ?3, ?4, ?4, ?5, ?6)
             ON CONFLICT(name) DO NOTHING",
            params![fresh_id, name, status, ts, hlc_bytes, actor],
        )?;
        // The INSERT may have been a no-op — re-read to get whichever id won,
        // ours or an existing/racing creator's. NEVER assume fresh_id landed.
        let id: String = conn.query_row(
            "SELECT id FROM substitution_categories WHERE name = ?1",
            params![name],
            |row| row.get(0),
        )?;
        Ok((id, inserted > 0))
    }

    /// Evidence strength of a member `source`. Higher wins.
    ///
    /// `llm_suggested` is the only source that lands a member as `'pending'`
    /// (i.e. invisible to `find_member_category`, which reads `'active'` only),
    /// so it is the weakest. `seed` is ships-with-the-schema ground truth and is
    /// never overwritten by a runtime observation.
    ///
    /// Must agree with [`MEMBER_SOURCE_RANK_SQL`] — pinned by
    /// `member_source_rank_agrees_with_sql`.
    pub(crate) fn member_source_rank(source: &str) -> u8 {
        match source {
            "seed" => 3,
            "user_confirmed" => 2,
            "llm_suggested" => 1,
            _ => 2, // unknown runtime sources are treated as confirmed-strength
        }
    }

    /// Add a member to a category, PROMOTING an existing row when the incoming
    /// evidence is stronger. Returns whether a NEW member row was created (so
    /// callers can report `is_new` honestly).
    ///
    /// **Why this is not a plain `OR IGNORE` no-op (sol #83 r2).** The ignore
    /// fires on `UNIQUE(category_id, token_normalized)`, and I originally argued
    /// that made it a legitimate semantic no-op. It doesn't: skipping is only
    /// harmless if the surviving row is EQUIVALENT to what we'd have written.
    /// A member already present as `llm_suggested`/`'pending'` is *not*
    /// equivalent to the `user_confirmed`/`'active'` row a reclassify wants — so
    /// the ignore silently threw the user's confirmation away and left the pair
    /// `'pending'`, which `find_member_category` cannot see. The substitution was
    /// never learned and nothing reported a failure.
    ///
    /// **Promote, never demote.** `DO UPDATE ... WHERE` fires only when the
    /// incoming source outranks the stored one, so a later `llm_suggested` gossip
    /// cannot knock a `user_confirmed` member back to `'pending'` (the same data
    /// loss in the other direction), and `seed` rows are immovable.
    fn add_member_to_category(
        &self,
        cat_id: &str,
        normalized: &str,
        display: &str,
        confidence: f64,
        source: &str,
        ts: f64,
        hlc_bytes: &[u8],
        actor: &str,
    ) -> Result<bool> {
        let member_id = crate::id::new_id();
        let status = if source == "llm_suggested" {
            "pending"
        } else {
            "active"
        };
        let rank = Self::member_source_rank(source);
        let conn = self.conn();
        let rows = conn.execute(
            &format!(
                "INSERT INTO substitution_members
                 (id, category_id, token_normalized, token_display, confidence,
                  source, status, context_hint, created_at, updated_at, hlc, origin_actor)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL, ?8, ?8, ?9, ?10)
                 ON CONFLICT(category_id, token_normalized) DO UPDATE SET
                   token_display = excluded.token_display,
                   confidence    = excluded.confidence,
                   source        = excluded.source,
                   status        = excluded.status,
                   updated_at    = excluded.updated_at,
                   hlc           = excluded.hlc,
                   origin_actor  = excluded.origin_actor
                 WHERE ?11 > {MEMBER_SOURCE_RANK_SQL}"
            ),
            params![
                member_id, cat_id, normalized, display, confidence, source, status, ts, hlc_bytes,
                actor, rank
            ],
        )?;
        // `rows` counts the UPDATE too, so it cannot distinguish "created" from
        // "promoted". Callers report is_new, so ask the row itself: our freshly
        // minted id is present only if THIS call inserted.
        if rows == 0 {
            return Ok(false);
        }
        let created: bool = conn
            .query_row(
                "SELECT id = ?1 FROM substitution_members \
                 WHERE category_id = ?2 AND token_normalized = ?3",
                params![member_id, cat_id, normalized],
                |r| r.get(0),
            )
            .unwrap_or(false);
        Ok(created)
    }

    fn count_reclassify_pair_occurrences(&self, token_a: &str, token_b: &str) -> usize {
        // Count how many times this pair appeared in conflict_reclassify oplog events
        let count: i64 = self
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM oplog
             WHERE op_type = 'conflict_reclassify'
               AND (json_extract(payload, '$.diff_a') LIKE ?1
                    OR json_extract(payload, '$.diff_b') LIKE ?1)
               AND (json_extract(payload, '$.diff_a') LIKE ?2
                    OR json_extract(payload, '$.diff_b') LIKE ?2)",
                params![format!("%{}%", token_a), format!("%{}%", token_b),],
                |row| row.get(0),
            )
            .unwrap_or(0);
        count as usize
    }

    /// Dismiss a conflict (mark as not-a-conflict).
    pub fn dismiss_conflict(&self, conflict_id: &str, note: Option<&str>) -> Result<()> {
        let ts = now();
        let actor_id = self.actor_id.clone();

        let changed = self.conn().execute(
            "UPDATE conflicts SET
             status = 'dismissed',
             resolved_at = ?1,
             resolved_by = ?2,
             strategy = 'keep_both',
             resolution_note = ?3
             WHERE conflict_id = ?4 AND status = 'open'",
            params![ts, actor_id, note, conflict_id],
        )?;
        // Not open any more (two scans at once, a second call): nothing to tell
        // the peers.
        if changed == 0 {
            return Ok(());
        }

        self.log_op(
            "conflict_resolve",
            Some(conflict_id),
            &serde_json::json!({
                "conflict_id": conflict_id,
                "strategy": "keep_both",
                "resolution_note": note,
                "resolved_at": ts,
                "resolved_by": actor_id,
                "dismissed": true,
            }),
            None,
        )?;

        Ok(())
    }
}
