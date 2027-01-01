//! #88 — read-only derived-support traversal.
//!
//! `derived_support(rid)` reports, for a memory rid used as support, each
//! derived object that rests on it: `(class, derived_id, support_total,
//! support_surviving)`. It is strictly read-only — no status transition, no
//! delete cascade, no min_support policy. A surviving support is a memory row
//! that still exists and is not tombstoned (`active` or `consolidated`);
//! missing/mounted-pack targets count as lost.
//!
//! Rows dropped (maintainer decisions D5/D6, 2026-12-15): a derived object
//! that is itself tombstoned; an invalidated or `superseded` synthesis; and a
//! consolidation summary that also has `synthesis_dependencies` rows — it is
//! reported once, as `synthesis` only (D5). Claims closed by `correct()` are
//! kept (D6): the claim row still records support history. `forget()` removes
//! a memory's claims completely (#467), so they disappear from the result and
//! never show as `0` surviving; `forget_keep_text()` keeps the claim rows, so
//! a kept-text forget reports them with `support_surviving = 0`. Patterns have
//! no dead state — the engine writes only `active` or `stale`, and `stale` is
//! age-only — so a pattern is reported regardless of status.
//!
//! `derived_support` reads the host store only: pack-internal links are not
//! traversed, and a host link whose target is a pack rid counts as lost
//! support (the memory row is not in this store).
//!
//! Covered classes: `consolidation` (`consolidation_members`), `claim`
//! (`claims.source_memory_rid`), `pattern` (bounded `pattern_evidence` sample,
//! <= 64), `synthesis` (direct sources + flattened leaves),
//! `derived_link` (`record_links` `derived_from`; derived = source_rid,
//! support = target_rid).
//!
//! Not covered here: the move DAG, `rules.source_evidence_rids`,
//! `claims.source_lineage` (#323) and triggers. The `claims(source_memory_rid)`
//! index is a separate schema-bump PR.

use rusqlite::params;

use crate::engine::YantrikDB;
use crate::error::Result;

/// Derived object class in the read-only traversal.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DerivedSupportClass {
    Consolidation,
    Claim,
    Pattern,
    Synthesis,
    DerivedLink,
}

impl DerivedSupportClass {
    /// Stable string form (also used for the Python row dicts).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Consolidation => "consolidation",
            Self::Claim => "claim",
            Self::Pattern => "pattern",
            Self::Synthesis => "synthesis",
            Self::DerivedLink => "derived_link",
        }
    }
}

/// One row of the read-only derived-support traversal.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DerivedSupportRow {
    /// Derived class (`consolidation`, `claim`, `pattern`, `synthesis`,
    /// `derived_link`).
    pub class: DerivedSupportClass,
    /// The derived object's id (summary rid / claim id / pattern id /
    /// synthesis rid / derived record rid for `derived_link`).
    pub derived_id: String,
    /// Support entries recorded for this derived object. For patterns this is
    /// the bounded evidence sample (<= 64); for synthesis it counts direct
    /// sources and flattened leaves.
    pub support_total: i64,
    /// Support entries whose source memory still exists and is not tombstoned.
    pub support_surviving: i64,
}

impl YantrikDB {
    /// Read-only traversal from a support memory rid to what derives from it.
    ///
    /// Claims closed by `correct()` stay listed (D6 — the claim row records
    /// support history). `forget()` erases a memory's claims (#467), so they
    /// vanish from the report instead of showing as `0` surviving;
    /// `forget_keep_text()` keeps them and reports `support_surviving = 0`.
    pub fn derived_support(&self, rid: &str) -> Result<Vec<DerivedSupportRow>> {
        let conn = self.read_conn();
        let mut rows: Vec<DerivedSupportRow> = Vec::new();

        // Consolidation summaries (consolidation_members). Includes the case
        // where a member was forgotten while its summary stays active.
        {
            let mut stmt = conn.prepare_cached(
                "SELECT cm.consolidation_rid, COUNT(*) AS total,
                        SUM(CASE WHEN m.rid IS NOT NULL
                                  AND COALESCE(m.consolidation_status, '') != 'tombstoned'
                                 THEN 1 ELSE 0 END) AS surviving
                 FROM consolidation_members cm
                 JOIN memories d ON d.rid = cm.consolidation_rid
                 LEFT JOIN memories m ON m.rid = cm.source_rid
                 WHERE cm.consolidation_rid IN (
                     SELECT consolidation_rid FROM consolidation_members
                     WHERE source_rid = ?1
                 )
                   AND COALESCE(d.consolidation_status, '') != 'tombstoned'
                   AND COALESCE(d.synthesis_state, '') NOT IN ('invalidated', 'superseded')
                   AND NOT EXISTS (
                       SELECT 1 FROM synthesis_dependencies sd
                       WHERE sd.synthesis_rid = cm.consolidation_rid
                   )
                 GROUP BY cm.consolidation_rid",
            )?;
            let mapped = stmt.query_map(params![rid], |r| {
                Ok(DerivedSupportRow {
                    class: DerivedSupportClass::Consolidation,
                    derived_id: r.get(0)?,
                    support_total: r.get(1)?,
                    support_surviving: r.get(2)?,
                })
            })?;
            for row in mapped {
                rows.push(row?);
            }
        }

        // Claims grounded in this memory (source_memory_rid; source_lineage
        // stays #323 and is deliberately not parsed here). Tombstoned claims
        // are dropped.
        {
            let mut stmt = conn.prepare_cached(
                "SELECT c.claim_id,
                        1,
                        CASE WHEN m.rid IS NOT NULL
                                  AND COALESCE(m.consolidation_status, '') != 'tombstoned'
                             THEN 1 ELSE 0 END
                 FROM claims c
                 LEFT JOIN memories m ON m.rid = c.source_memory_rid
                 WHERE c.source_memory_rid = ?1
                   AND COALESCE(c.tombstoned, 0) = 0",
            )?;
            let mapped = stmt.query_map(params![rid], |r| {
                Ok(DerivedSupportRow {
                    class: DerivedSupportClass::Claim,
                    derived_id: r.get(0)?,
                    support_total: r.get(1)?,
                    support_surviving: r.get(2)?,
                })
            })?;
            for row in mapped {
                rows.push(row?);
            }
        }

        // Patterns whose pattern_evidence includes this rid.
        {
            let mut stmt = conn.prepare_cached(
                "SELECT pe.pattern_id, COUNT(*) AS total,
                        SUM(CASE WHEN m.rid IS NOT NULL
                                  AND COALESCE(m.consolidation_status, '') != 'tombstoned'
                                 THEN 1 ELSE 0 END) AS surviving
                 FROM pattern_evidence pe
                 JOIN patterns p ON p.pattern_id = pe.pattern_id
                 LEFT JOIN memories m ON m.rid = pe.rid
                 WHERE pe.pattern_id IN (
                     SELECT pattern_id FROM pattern_evidence WHERE rid = ?1
                 )
                 GROUP BY pe.pattern_id",
            )?;
            let mapped = stmt.query_map(params![rid], |r| {
                Ok(DerivedSupportRow {
                    class: DerivedSupportClass::Pattern,
                    derived_id: r.get(0)?,
                    support_total: r.get(1)?,
                    support_surviving: r.get(2)?,
                })
            })?;
            for row in mapped {
                rows.push(row?);
            }
        }

        // Synthesis objects whose synthesis_dependencies include this rid.
        // The namespace predicate lets SQLite use idx_synthesis_dependencies_source
        // (namespace, source_rid, synthesis_rid).
        {
            let mut stmt = conn.prepare_cached(
                "SELECT sd.synthesis_rid, COUNT(*) AS total,
                        SUM(CASE WHEN m.rid IS NOT NULL
                                  AND COALESCE(m.consolidation_status, '') != 'tombstoned'
                                 THEN 1 ELSE 0 END) AS surviving
                 FROM synthesis_dependencies sd
                 JOIN memories d ON d.rid = sd.synthesis_rid
                 LEFT JOIN memories m ON m.rid = sd.source_rid
                 WHERE sd.synthesis_rid IN (
                     SELECT synthesis_rid FROM synthesis_dependencies
                     WHERE namespace = (SELECT namespace FROM memories WHERE rid = ?1)
                       AND source_rid = ?1
                 )
                   AND COALESCE(d.consolidation_status, '') != 'tombstoned'
                   AND COALESCE(d.synthesis_state, '') NOT IN ('invalidated', 'superseded')
                 GROUP BY sd.synthesis_rid",
            )?;
            let mapped = stmt.query_map(params![rid], |r| {
                Ok(DerivedSupportRow {
                    class: DerivedSupportClass::Synthesis,
                    derived_id: r.get(0)?,
                    support_total: r.get(1)?,
                    support_surviving: r.get(2)?,
                })
            })?;
            for row in mapped {
                rows.push(row?);
            }
        }

        // Explicit derived_from record links. On this engine a derived record
        // is `source_rid` and its support is `target_rid` (see
        // `link_provenance(&derived, &support, DerivedFrom)`).
        {
            let mut stmt = conn.prepare_cached(
                "SELECT rl.source_rid, COUNT(*) AS total,
                        SUM(CASE WHEN m.rid IS NOT NULL
                                  AND COALESCE(m.consolidation_status, '') != 'tombstoned'
                                 THEN 1 ELSE 0 END) AS surviving
                 FROM record_links rl
                 JOIN memories d ON d.rid = rl.source_rid
                 LEFT JOIN memories m ON m.rid = rl.target_rid
                 WHERE rl.link_type = 'derived_from'
                   AND rl.source_rid IN (
                       SELECT source_rid FROM record_links
                       WHERE target_rid = ?1 AND link_type = 'derived_from'
                   )
                   AND COALESCE(d.consolidation_status, '') != 'tombstoned'
                   AND COALESCE(d.synthesis_state, '') NOT IN ('invalidated', 'superseded')
                 GROUP BY rl.source_rid",
            )?;
            let mapped = stmt.query_map(params![rid], |r| {
                Ok(DerivedSupportRow {
                    class: DerivedSupportClass::DerivedLink,
                    derived_id: r.get(0)?,
                    support_total: r.get(1)?,
                    support_surviving: r.get(2)?,
                })
            })?;
            for row in mapped {
                rows.push(row?);
            }
        }

        rows.sort_by(|a, b| {
            a.class
                .cmp(&b.class)
                .then_with(|| a.derived_id.cmp(&b.derived_id))
        });
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::YantrikDB;
    use rusqlite::params;

    fn db() -> YantrikDB {
        YantrikDB::new(":memory:", 8).unwrap()
    }

    fn record(db: &YantrikDB, text: &str) -> String {
        db.record(
            text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec![0.1f32; 8],
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap()
    }

    #[test]
    fn forgotten_member_inside_active_summary_is_reported() {
        let db = db();
        let src_a = record(&db, "Source alpha fact.");
        let src_b = record(&db, "Source beta fact.");
        let out = crate::consolidate::consolidate_cluster(
            &db,
            &[src_a.clone(), src_b.clone()],
            "Summary of alpha and beta.",
            Some(&vec![0.2f32; 8]),
        )
        .unwrap();
        assert!(!out.is_null());
        let summary: String = db
            .conn()
            .query_row(
                "SELECT consolidated_into FROM memories WHERE rid = ?1",
                params![src_a],
                |r| r.get(0),
            )
            .unwrap();
        let status: String = db
            .conn()
            .query_row(
                "SELECT consolidation_status FROM memories WHERE rid = ?1",
                params![summary],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(status, "active", "summary must stay active");

        // A member whose memory row is missing entirely (mounted-pack target,
        // or a deleted row) counts as lost, not as surviving (review on #438:
        // the `m.rid IS NOT NULL` half of the CASE had no test).
        db.conn()
            .execute(
                "INSERT INTO consolidation_members (consolidation_rid, source_rid, hlc, actor_id) \
                 VALUES (?1, 'missing-member-rid', X'00', 'test')",
                params![summary],
            )
            .unwrap();

        // forget_keep_text() tombstones the member while the summary stays
        // active; plain forget() dissolves the summary since #467/#471, so
        // this is the real API path that leaves the state under test.
        assert!(db.forget_keep_text(&src_a, None).unwrap());
        let status_after: String = db
            .conn()
            .query_row(
                "SELECT consolidation_status FROM memories WHERE rid = ?1",
                params![summary],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            status_after, "active",
            "forget_keep_text() of a member leaves the summary active"
        );

        let oplog_before: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM oplog", [], |r| r.get(0))
            .unwrap();
        let changes_before = db.conn().total_changes();
        let rows = db.derived_support(&src_a).unwrap();
        let changes_after = db.conn().total_changes();
        let oplog_after: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM oplog", [], |r| r.get(0))
            .unwrap();
        assert_eq!(changes_before, changes_after, "traversal must not write");
        assert_eq!(oplog_before, oplog_after, "traversal must not append oplog");
        let cons: Vec<_> = rows
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Consolidation)
            .collect();
        assert_eq!(cons.len(), 1);
        assert_eq!(cons[0].derived_id, summary);
        assert_eq!(cons[0].support_total, 3, "two members plus the missing one");
        assert_eq!(
            cons[0].support_surviving, 1,
            "tombstoned and missing members must not count as surviving"
        );
        // Drop filter (D6): a tombstoned summary leaves the report.
        assert!(db.forget(&summary).unwrap());
        let after_summary_forget = db.derived_support(&src_a).unwrap();
        assert!(
            after_summary_forget.iter().all(|r| r.derived_id != summary),
            "tombstoned summary must be dropped"
        );
    }

    #[test]
    fn forget_of_a_member_dissolves_the_summary_on_current_main() {
        // #467/#471 changed forget(): an uncorrected consolidation summary
        // that repeats a forgotten member is erased with it, so the member's
        // traversal reports nothing afterwards. Pinned so a regression to
        // the old "summary stays active" behaviour is visible.
        let db = db();
        let s1 = record(&db, "Source delta fact.");
        let s2 = record(&db, "Source epsilon fact.");
        crate::consolidate::consolidate_cluster(
            &db,
            &[s1.clone(), s2.clone()],
            "Summary of delta and epsilon.",
            Some(&vec![0.2f32; 8]),
        )
        .unwrap();
        let summary: String = db
            .conn()
            .query_row(
                "SELECT consolidated_into FROM memories WHERE rid = ?1",
                params![s1],
                |r| r.get(0),
            )
            .unwrap();
        assert!(db.forget(&s1).unwrap());
        let status: String = db
            .conn()
            .query_row(
                "SELECT consolidation_status FROM memories WHERE rid = ?1",
                params![summary],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            status, "tombstoned",
            "forget() of a member dissolves the summary (#467/#471)"
        );
        let rows = db.derived_support(&s1).unwrap();
        assert!(rows.iter().all(|r| r.derived_id != summary));
    }

    #[test]
    fn unknown_rid_returns_empty() {
        let db = db();
        assert!(db.derived_support("no-such-rid").unwrap().is_empty());
    }
    #[test]
    fn derived_from_link_direction_and_survival() {
        let db = db();
        let support = record(&db, "Original support record.");
        let derived = record(&db, "Derived record from support.");
        db.link(
            &derived,
            &crate::types::RecordLink {
                target_rid: support.clone(),
                link_type: crate::types::LinkType::DerivedFrom,
            },
        )
        .unwrap();
        let rows = db.derived_support(&support).unwrap();
        let links: Vec<_> = rows
            .iter()
            .filter(|r| r.class == DerivedSupportClass::DerivedLink)
            .collect();
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].derived_id, derived);
        assert_eq!(links[0].support_total, 1);
        assert_eq!(links[0].support_surviving, 1);
        assert!(db.forget(&support).unwrap());
        let after = db.derived_support(&support).unwrap();
        let links: Vec<_> = after
            .iter()
            .filter(|r| r.class == DerivedSupportClass::DerivedLink)
            .collect();
        assert_eq!(
            links.len(),
            1,
            "traversal must still report a link to a forgotten support"
        );
        assert_eq!(links[0].support_surviving, 0);
        // Drop filter: a tombstoned derived record leaves the report.
        assert!(db.forget(&derived).unwrap());
        let gone = db.derived_support(&support).unwrap();
        assert!(
            gone.iter()
                .all(|r| r.class != DerivedSupportClass::DerivedLink),
            "tombstoned derived record must be dropped"
        );
    }
    #[test]
    fn derived_link_filters_only_derived_from_links() {
        // Review on #438: removing either `link_type = 'derived_from'` filter
        // left every test green. Both directions get their own negative case.
        let db = db();
        let support = record(&db, "Shared support record.");
        let derived = record(&db, "Derived record.");
        let other = record(&db, "Other record.");
        let intruder = record(&db, "Intruder record.");

        // The real derived link.
        db.link(
            &derived,
            &crate::types::RecordLink {
                target_rid: support.clone(),
                link_type: crate::types::LinkType::DerivedFrom,
            },
        )
        .unwrap();
        // Outer filter: the derived record also links to the support with
        // another type; it must not be counted into the support total.
        db.link(
            &derived,
            &crate::types::RecordLink {
                target_rid: support.clone(),
                link_type: crate::types::LinkType::Contradicts,
            },
        )
        .unwrap();
        // Inner filter: the intruder points at the support with a non-derived
        // link AND has a derived_from link to another record; that derived
        // link is not support for `support`.
        db.link(
            &intruder,
            &crate::types::RecordLink {
                target_rid: support.clone(),
                link_type: crate::types::LinkType::Supports,
            },
        )
        .unwrap();
        db.link(
            &intruder,
            &crate::types::RecordLink {
                target_rid: other.clone(),
                link_type: crate::types::LinkType::DerivedFrom,
            },
        )
        .unwrap();

        let rows = db.derived_support(&support).unwrap();
        let links: Vec<_> = rows
            .iter()
            .filter(|r| r.class == DerivedSupportClass::DerivedLink)
            .collect();
        assert_eq!(
            links.len(),
            1,
            "only the derived_from link of the derived record is reported: {links:?}"
        );
        assert_eq!(links[0].derived_id, derived);
        assert_eq!(
            links[0].support_total, 1,
            "links of another type must not be counted"
        );
        assert_eq!(links[0].support_surviving, 1);
    }

    #[test]
    fn claim_class_counts_surviving_support_and_drops_tombstoned_claims() {
        let db = db();
        let s1 = record(&db, "Claim support one.");
        let s2 = record(&db, "Claim support two.");
        db.conn().execute(
            "INSERT INTO claims (claim_id, src, dst, rel_type, created_at, tombstoned, source_memory_rid) \
             VALUES ('c-one', 'a1', 'b', 'rel', 1.0, 0, ?1), ('c-two', 'a2', 'b', 'rel', 1.0, 0, ?1), \
                    ('c-tomb', 'a3', 'b', 'rel', 1.0, 1, ?1), ('c-ctrl', 'c', 'd', 'rel', 1.0, 0, ?2)",
            params![s1, s2],
        ).unwrap();
        let rows = db.derived_support(&s1).unwrap();
        let claims: Vec<_> = rows
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Claim)
            .collect();
        assert_eq!(claims.len(), 2, "tombstoned claim is dropped");
        assert!(claims
            .iter()
            .all(|r| r.support_total == 1 && r.support_surviving == 1));
        // forget_keep_text() keeps the claim rows (#467 deletes them on
        // forget()), so the loss count is actually observed instead of
        // `all(..).all()` passing over an empty list (review on #438).
        assert!(db.forget_keep_text(&s1, None).unwrap());
        let rows = db.derived_support(&s1).unwrap();
        let claims: Vec<_> = rows
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Claim)
            .collect();
        assert_eq!(claims.len(), 2, "kept-text forget keeps both claim rows");
        assert!(
            claims
                .iter()
                .all(|r| r.support_total == 1 && r.support_surviving == 0),
            "a forgotten support is 1 supporting and 0 surviving: {claims:?}"
        );
        let ctrl = db.derived_support(&s2).unwrap();
        let ctrl: Vec<_> = ctrl
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Claim)
            .collect();
        assert_eq!(ctrl.len(), 1);
        assert_eq!(
            (
                ctrl[0].derived_id.as_str(),
                ctrl[0].support_total,
                ctrl[0].support_surviving
            ),
            ("c-ctrl", 1, 1),
            "untouched control stays intact"
        );
        // A plain forget() erases the memory's claims (#467): they leave the
        // result completely instead of showing as 0 surviving.
        assert!(
            !db.forget(&s1).unwrap(),
            "s1 is already tombstoned; forget() still erases its content"
        );
        let rows = db.derived_support(&s1).unwrap();
        assert!(
            rows.iter().all(|r| r.class != DerivedSupportClass::Claim),
            "forget() removes the claims; they must not appear as 0 surviving"
        );
        let left: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM claims WHERE source_memory_rid = ?1",
                params![s1],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(left, 0, "forget() erased the claim rows");
    }

    #[test]
    fn claim_closed_by_correct_is_still_listed() {
        // D6: `correct()` closes a claim's world-validity window (valid_to)
        // instead of deleting it, and the support history must stay visible.
        // The other half (a tombstoned claim is dropped) is pinned above.
        let db = db();
        let s1 = record(&db, "Alice leads the Data Platform team at Northwind.");
        db.conn()
            .execute(
                "INSERT INTO claims (claim_id, src, dst, rel_type, created_at, tombstoned, source_memory_rid) \
                 VALUES ('c-closed', 'Data Platform', 'Northwind', 'leads', 1.0, 0, ?1)",
                params![s1],
            )
            .unwrap();
        let generation = db.search_generation();
        db.correct_with_embedding(
            &s1,
            Some("Alice leads the ML Platform team at Northwind."),
            &vec![0.1f32; 8],
            generation,
            None,
            None,
            None,
            "team renamed",
        )
        .unwrap();
        let valid_to: Option<f64> = db
            .conn()
            .query_row(
                "SELECT valid_to FROM claims WHERE claim_id = 'c-closed'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            valid_to.is_some(),
            "the correction must close the claim window"
        );
        let rows = db.derived_support(&s1).unwrap();
        let claim = rows
            .iter()
            .find(|r| r.class == DerivedSupportClass::Claim && r.derived_id == "c-closed")
            .expect("a claim closed by correct() stays listed (D6)");
        assert_eq!((claim.support_total, claim.support_surviving), (1, 1));
    }

    #[test]
    fn rows_are_sorted_by_class_then_derived_id() {
        let db = db();
        let s1 = record(&db, "Sorted support record.");
        // Insertion order is deliberately the reverse of the sorted order.
        db.conn()
            .execute(
                "INSERT INTO claims (claim_id, src, dst, rel_type, created_at, tombstoned, source_memory_rid) \
                 VALUES ('claim-z', 'a', 'b', 'rel', 1.0, 0, ?1), ('claim-a', 'c', 'b', 'rel', 1.0, 0, ?1)",
                params![s1],
            )
            .unwrap();
        let derived = record(&db, "Sorted derived record.");
        db.link(
            &derived,
            &crate::types::RecordLink {
                target_rid: s1.clone(),
                link_type: crate::types::LinkType::DerivedFrom,
            },
        )
        .unwrap();
        let rows = db.derived_support(&s1).unwrap();
        let got: Vec<(DerivedSupportClass, &str)> = rows
            .iter()
            .map(|r| (r.class, r.derived_id.as_str()))
            .collect();
        assert_eq!(
            got,
            vec![
                (DerivedSupportClass::Claim, "claim-a"),
                (DerivedSupportClass::Claim, "claim-z"),
                (DerivedSupportClass::DerivedLink, derived.as_str()),
            ],
            "rows are sorted by class then derived_id"
        );
    }

    #[test]
    fn pattern_class_counts_evidence_sample_and_reports_stale_patterns_too() {
        let db = db();
        let s1 = record(&db, "Pattern support one.");
        let s2 = record(&db, "Pattern support two.");
        let s3 = record(&db, "Pattern support three.");
        let ctrl_s = record(&db, "Pattern control support.");
        // The engine writes only 'active' or 'stale' to patterns.status, and
        // 'stale' is age-only — not a dead state. Both stay reported.
        db.conn()
            .execute(
                "INSERT INTO patterns (pattern_id, pattern_type, status, confidence, description, \
             first_seen, last_confirmed, hlc, origin_actor) \
             VALUES ('p-one', 't', 'active', 0.8, 'd', 1.0, 1.0, X'00', 'test'), \
                    ('p-stale', 't', 'stale', 0.8, 'd', 1.0, 1.0, X'00', 'test'), \
                    ('p-ctrl', 't', 'active', 0.8, 'd', 1.0, 1.0, X'00', 'test')",
                [],
            )
            .unwrap();
        db.conn()
            .execute(
                "INSERT INTO pattern_evidence (pattern_id, rid) VALUES \
             ('p-one', ?1), ('p-one', ?2), ('p-one', ?3), ('p-stale', ?1), ('p-ctrl', ?4)",
                params![s1, s2, s3, ctrl_s],
            )
            .unwrap();
        let rows = db.derived_support(&s1).unwrap();
        let pats: Vec<_> = rows
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Pattern)
            .collect();
        assert_eq!(pats.len(), 2, "active and stale patterns are both reported");
        let one = pats.iter().find(|r| r.derived_id == "p-one").unwrap();
        assert_eq!((one.support_total, one.support_surviving), (3, 3));
        let stale = pats.iter().find(|r| r.derived_id == "p-stale").unwrap();
        assert_eq!((stale.support_total, stale.support_surviving), (1, 1));
        assert!(db.forget(&s1).unwrap());
        let rows = db.derived_support(&s1).unwrap();
        let one = rows.iter().find(|r| r.derived_id == "p-one").unwrap();
        assert_eq!((one.support_total, one.support_surviving), (3, 2));
        let stale = rows.iter().find(|r| r.derived_id == "p-stale").unwrap();
        assert_eq!((stale.support_total, stale.support_surviving), (1, 0));
        let ctrl = db.derived_support(&ctrl_s).unwrap();
        let ctrl: Vec<_> = ctrl
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Pattern)
            .collect();
        assert_eq!(
            (
                ctrl[0].derived_id.as_str(),
                ctrl[0].support_total,
                ctrl[0].support_surviving
            ),
            ("p-ctrl", 1, 1)
        );
    }

    #[test]
    fn synthesis_class_counts_direct_and_flattened_and_drops_invalidated_or_superseded() {
        let db = db();
        let s1 = record(&db, "Synthesis support one.");
        let s2 = record(&db, "Synthesis support two.");
        let s3 = record(&db, "Synthesis support three.");
        let syn = record(&db, "Synthesis summary memory.");
        let syn_ctrl = record(&db, "Synthesis control memory.");
        let ctrl_s = record(&db, "Synthesis control support.");
        db.conn()
            .execute(
                "INSERT INTO synthesis_dependencies \
             (synthesis_rid, source_rid, source_revision_num, namespace, is_direct) \
             VALUES (?1, ?2, 0, 'default', 1), (?1, ?3, 0, 'default', 1), \
                    (?1, ?4, 0, 'default', 0), (?5, ?6, 0, 'default', 1)",
                params![syn, s1, s2, s3, syn_ctrl, ctrl_s],
            )
            .unwrap();
        let rows = db.derived_support(&s1).unwrap();
        let syns: Vec<_> = rows
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Synthesis)
            .collect();
        assert_eq!(syns.len(), 1);
        assert_eq!(
            (
                syns[0].derived_id.as_str(),
                syns[0].support_total,
                syns[0].support_surviving
            ),
            (syn.as_str(), 3, 3)
        );
        // A support row tombstoned through the real API while the synthesis
        // stays active counts as lost (surviving, not total). forget_keep_text
        // leaves a tombstoned member behind; plain forget() would take the
        // synthesis with it (#467/#471).
        assert!(db.forget_keep_text(&s1, None).unwrap());
        let rows = db.derived_support(&s1).unwrap();
        let syns: Vec<_> = rows
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Synthesis)
            .collect();
        assert_eq!(
            syns.len(),
            1,
            "the synthesis stays listed while its support is tombstoned"
        );
        assert_eq!((syns[0].support_total, syns[0].support_surviving), (3, 2));
        // Superseded synthesis: dropped as well (D6).
        let syn_sup = record(&db, "Superseded synthesis memory.");
        db.conn()
            .execute(
                "INSERT INTO synthesis_dependencies \
             (synthesis_rid, source_rid, source_revision_num, namespace, is_direct) \
             VALUES (?1, ?2, 0, 'default', 1)",
                params![syn_sup, s2],
            )
            .unwrap();
        db.conn()
            .execute(
                "UPDATE memories SET synthesis_state = 'superseded' WHERE rid = ?1",
                params![syn_sup],
            )
            .unwrap();
        let rows = db.derived_support(&s2).unwrap();
        assert!(
            rows.iter().all(|r| r.derived_id != syn_sup),
            "superseded synthesis must be dropped"
        );
        // Invalidate the derived synthesis: its row is dropped. This arm is
        // dropped by the synthesis_state filter (review on #438).
        db.conn()
            .execute(
                "UPDATE memories SET synthesis_state = 'invalidated' WHERE rid = ?1",
                params![syn],
            )
            .unwrap();
        let rows = db.derived_support(&s2).unwrap();
        assert!(rows.iter().all(|r| r.derived_id != syn));
        // A synthesis that is tombstoned while synthesis_state is not dead is
        // dropped by the consolidation_status filter only (review on #438:
        // that filter had no test of its own).
        let syn_dead = record(&db, "Tombstoned synthesis memory.");
        db.conn()
            .execute(
                "INSERT INTO synthesis_dependencies \
             (synthesis_rid, source_rid, source_revision_num, namespace, is_direct) \
             VALUES (?1, ?2, 0, 'default', 1)",
                params![syn_dead, s2],
            )
            .unwrap();
        assert!(db.forget_keep_text(&syn_dead, None).unwrap());
        let state: Option<String> = db
            .conn()
            .query_row(
                "SELECT synthesis_state FROM memories WHERE rid = ?1",
                params![syn_dead],
                |r| r.get(0),
            )
            .unwrap();
        assert_ne!(
            state.as_deref(),
            Some("invalidated"),
            "fixture: synthesis_state must not be dead here"
        );
        let rows = db.derived_support(&s2).unwrap();
        assert!(
            rows.iter().all(|r| r.derived_id != syn_dead),
            "a tombstoned synthesis must be dropped even without a dead synthesis_state"
        );
        let ctrl = db.derived_support(&ctrl_s).unwrap();
        let ctrl: Vec<_> = ctrl
            .iter()
            .filter(|r| r.class == DerivedSupportClass::Synthesis)
            .collect();
        assert_eq!(
            (
                ctrl[0].derived_id.as_str(),
                ctrl[0].support_total,
                ctrl[0].support_surviving
            ),
            (syn_ctrl.as_str(), 1, 1)
        );
        // forget() of a source also tombstones the synthesis made from it,
        // so the report drops it.
        assert!(db.forget(&s2).unwrap());
        let rows = db.derived_support(&s2).unwrap();
        assert!(
            rows.iter()
                .all(|r| r.class != DerivedSupportClass::Synthesis),
            "a synthesis tombstoned with its source is dropped"
        );
    }

    #[test]
    fn synthesis_written_through_record_synthesis_is_reported_once_as_synthesis() {
        let db = db();
        let s1 = record(&db, "Record synthesis support one.");
        let s2 = record(&db, "Record synthesis support two.");
        let out = crate::consolidate::record_synthesis(
            &db,
            &[s1.clone(), s2.clone()],
            "A synthesis resting on the two supports.",
            Some(&vec![0.3f32; 8]),
            "topic",
            "rollup",
            &serde_json::json!({"generator": "test-v1"}),
            "synth:derived-support-once",
        )
        .unwrap();
        let syn = out["consolidated_rid"].as_str().unwrap().to_string();
        // record_synthesis writes both consolidation_members and
        // synthesis_dependencies; D5 says report it once, as synthesis only.
        let rows = db.derived_support(&s1).unwrap();
        let mine: Vec<_> = rows.iter().filter(|r| r.derived_id == syn).collect();
        assert_eq!(mine.len(), 1, "the synthesis summary must be reported once");
        assert_eq!(mine[0].class, DerivedSupportClass::Synthesis);
        assert_eq!((mine[0].support_total, mine[0].support_surviving), (2, 2));
    }
}
