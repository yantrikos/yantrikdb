//! Bidirectional sync protocol.
//!
//! Pull-based delta sync: each side asks the other for the ops that arrived
//! there since it last asked, and applies them. Idempotent — syncing twice
//! transfers 0 additional ops.

use crate::engine::YantrikDB;
use crate::error::{Result, YantrikDbError};
use crate::replication::{apply_ops, extract_ops_page, get_peer_cursor, set_peer_cursor};

/// Result of a bidirectional sync.
#[derive(Debug, Clone)]
pub struct SyncResult {
    /// Number of ops A pulled from B.
    pub a_pulled: usize,
    /// Number of ops B pulled from A.
    pub b_pulled: usize,
}

const PAGE: usize = 1_000;

/// Bidirectional sync between two YantrikDB instances.
///
/// Refuses two stores with the same actor id. Each side leaves out the ops the
/// other one made, so two copies of one file would never see each other's
/// writes, and nothing would say so.
pub fn sync_bidirectional(a: &YantrikDB, b: &YantrikDB) -> Result<SyncResult> {
    if a.actor_id() == b.actor_id() {
        return Err(YantrikDbError::SyncError(format!(
            "both stores have the actor id {}, as a copied store file does; \
             nothing was synced",
            a.actor_id()
        )));
    }
    Ok(SyncResult {
        a_pulled: pull(a, b)?,
        b_pulled: pull(b, a)?,
    })
}

/// Bring `into` everything that arrived in `from` since the last time.
fn pull(into: &YantrikDB, from: &YantrikDB) -> Result<usize> {
    let mut applied = 0;
    loop {
        let after = get_peer_cursor(&into.conn(), from.actor_id())?;
        let page = extract_ops_page(
            &from.conn(),
            from.encryption(),
            after.as_deref(),
            Some(into.actor_id()),
            PAGE,
        )?;
        applied += apply_ops(into, &page.ops)?.ops_applied;
        // After applying: if this is interrupted, the page is read again.
        if let Some((hlc, op_id)) = &page.next {
            set_peer_cursor(&into.conn(), from.actor_id(), hlc, op_id)?;
        }
        if !page.has_more {
            return Ok(applied);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_seed(seed: f32, dim: usize) -> Vec<f32> {
        let raw: Vec<f32> = (0..dim).map(|i| (seed + i as f32) * 0.1).collect();
        let norm: f32 = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        raw.iter().map(|x| x / norm).collect()
    }

    fn empty_meta() -> serde_json::Value {
        serde_json::json!({})
    }

    #[test]
    fn test_two_instances_converge() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "device-A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "device-B").unwrap();

        // A writes independently
        a.record(
            "from A - memory 1",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        a.record(
            "from A - memory 2",
            "episodic",
            0.7,
            0.1,
            604800.0,
            &empty_meta(),
            &vec_seed(2.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        a.relate("Alice", "Bob", "knows", 1.0).unwrap();

        // B writes independently
        b.record(
            "from B - memory 3",
            "semantic",
            0.6,
            0.0,
            604800.0,
            &empty_meta(),
            &vec_seed(3.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        b.relate("Charlie", "Dave", "works_with", 0.8).unwrap();

        // Sync
        let result = sync_bidirectional(&a, &b).unwrap();
        assert!(result.a_pulled > 0);
        assert!(result.b_pulled > 0);

        // Both should have the same stats (except operations count may differ
        // due to reinforce ops being local-only)
        let a_stats = a.stats(None).unwrap();
        let b_stats = b.stats(None).unwrap();
        assert_eq!(a_stats.active_memories, b_stats.active_memories);
        assert_eq!(a_stats.edges, b_stats.edges);
        assert_eq!(a_stats.entities, b_stats.entities);
    }

    #[test]
    fn test_forget_propagates() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        // A records and B gets it via sync
        let rid = a
            .record(
                "will be forgotten",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        sync_bidirectional(&a, &b).unwrap();

        // Verify B has it
        assert!(b.get(&rid).unwrap().is_some());
        assert_eq!(b.get(&rid).unwrap().unwrap().consolidation_status, "active");

        // A forgets it
        a.forget(&rid).unwrap();

        // Sync again
        sync_bidirectional(&a, &b).unwrap();

        // B should see it tombstoned
        let mem = b.get(&rid).unwrap().unwrap();
        assert_eq!(mem.consolidation_status, "tombstoned");
    }

    #[test]
    fn test_concurrent_edges_lww() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        // Both create same (src,dst,rel_type)
        a.relate("X", "Y", "linked", 0.3).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));
        b.relate("X", "Y", "linked", 0.9).unwrap();

        // Sync
        sync_bidirectional(&a, &b).unwrap();

        // Both should have weight=0.9 (B was later)
        let a_edges = a.get_edges("X").unwrap();
        let b_edges = b.get_edges("X").unwrap();
        assert_eq!(a_edges.len(), 1);
        assert_eq!(b_edges.len(), 1);
        assert_eq!(a_edges[0].weight, b_edges[0].weight);
        assert_eq!(a_edges[0].weight, 0.9);
    }

    #[test]
    fn test_sync_idempotent() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        a.record(
            "test",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();

        // First sync
        let r1 = sync_bidirectional(&a, &b).unwrap();
        assert!(r1.b_pulled > 0);

        // Second sync — should transfer 0 ops
        let r2 = sync_bidirectional(&a, &b).unwrap();
        assert_eq!(r2.a_pulled, 0);
        assert_eq!(r2.b_pulled, 0);
    }

    #[test]
    fn test_consolidation_syncs() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        // A creates memories and consolidates
        a.record(
            "mem1",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        a.record(
            "mem2",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &vec_seed(1.1, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();

        let consolidated =
            crate::consolidate::consolidate(&a, 0.0, 365.0, 2, 10000, false, false).unwrap();
        assert!(!consolidated.is_empty());

        // Sync to B
        sync_bidirectional(&a, &b).unwrap();

        // B should have consolidation_members entries
        let cm_count: i64 = b
            .conn()
            .query_row("SELECT COUNT(*) FROM consolidation_members", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert!(cm_count >= 2);

        // B should have the consolidated memory
        let b_stats = b.stats(None).unwrap();
        assert!(b_stats.active_memories >= 1); // The consolidated memory
    }

    #[test]
    fn test_independent_consolidation_preserved() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        // Create shared memories on both via sync
        let r1 = a
            .record(
                "shared1",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let r2 = a
            .record(
                "shared2",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.1, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let r3 = a
            .record(
                "shared3",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.2, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        sync_bidirectional(&a, &b).unwrap();

        // A consolidates {shared1, shared2} — manually create the consolidated
        // memory + consolidation_members + oplog entry so it replicates
        let a_consolidated = a
            .record(
                "A consolidated",
                "semantic",
                0.6,
                0.0,
                604800.0,
                &serde_json::json!({"consolidated_from": [&r1, &r2]}),
                &vec_seed(1.05, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let hlc_a = a.tick_hlc();
        let hlc_a_bytes = hlc_a.to_bytes().to_vec();
        a.conn().execute(
            "INSERT OR IGNORE INTO consolidation_members (consolidation_rid, source_rid, hlc, actor_id) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![a_consolidated, r1, hlc_a_bytes, "A"],
        ).unwrap();
        a.conn().execute(
            "INSERT OR IGNORE INTO consolidation_members (consolidation_rid, source_rid, hlc, actor_id) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![a_consolidated, r2, hlc_a_bytes, "A"],
        ).unwrap();
        // Log a consolidate op so it replicates
        a.log_op(
            "consolidate",
            Some(&a_consolidated),
            &serde_json::json!({
                "consolidated_rid": a_consolidated,
                "source_rids": [&r1, &r2],
                "text": "A consolidated",
                "importance": 0.6,
                "valence": 0.0,
                "half_life": 604800.0,
            }),
            None,
        )
        .unwrap();

        // B consolidates {shared2, shared3}
        let b_consolidated = b
            .record(
                "B consolidated",
                "semantic",
                0.6,
                0.0,
                604800.0,
                &serde_json::json!({"consolidated_from": [&r2, &r3]}),
                &vec_seed(1.15, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let hlc_b = b.tick_hlc();
        let hlc_b_bytes = hlc_b.to_bytes().to_vec();
        b.conn().execute(
            "INSERT OR IGNORE INTO consolidation_members (consolidation_rid, source_rid, hlc, actor_id) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![b_consolidated, r2, hlc_b_bytes, "B"],
        ).unwrap();
        b.conn().execute(
            "INSERT OR IGNORE INTO consolidation_members (consolidation_rid, source_rid, hlc, actor_id) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![b_consolidated, r3, hlc_b_bytes, "B"],
        ).unwrap();
        b.log_op(
            "consolidate",
            Some(&b_consolidated),
            &serde_json::json!({
                "consolidated_rid": b_consolidated,
                "source_rids": [&r2, &r3],
                "text": "B consolidated",
                "importance": 0.6,
                "valence": 0.0,
                "half_life": 604800.0,
            }),
            None,
        )
        .unwrap();

        // Sync
        sync_bidirectional(&a, &b).unwrap();

        // Both should have both consolidation records
        let a_cm: i64 = a
            .conn()
            .query_row(
                "SELECT COUNT(DISTINCT consolidation_rid) FROM consolidation_members",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let b_cm: i64 = b
            .conn()
            .query_row(
                "SELECT COUNT(DISTINCT consolidation_rid) FROM consolidation_members",
                [],
                |row| row.get(0),
            )
            .unwrap();

        // Both A and B should have at least 2 distinct consolidation records
        assert!(
            a_cm >= 2,
            "A should have both consolidation records, got {a_cm}"
        );
        assert!(
            b_cm >= 2,
            "B should have both consolidation records, got {b_cm}"
        );
    }

    #[test]
    fn test_vector_index_consistent_after_sync() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        // A records memories
        let emb1 = vec_seed(1.0, 8);
        let emb2 = vec_seed(5.0, 8);
        a.record(
            "close to query",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &emb1,
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        a.record(
            "far from query",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &emb2,
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();

        // Sync to B
        sync_bidirectional(&a, &b).unwrap();

        // A can recall (has vec_memories entries)
        let a_results = a
            .recall(
                &emb1, 2, None, None, false, false, None, false, None, None, None, None, None,
                false, None, // event_after (#149)
                None, // event_before (#149)
            )
            .unwrap();
        assert!(!a_results.is_empty());

        // B won't have vec_memories (embeddings aren't in oplog)
        // But after rebuild, it should work
        crate::replication::rebuild_vec_index(&b).unwrap();

        // Now B should be able to recall — but B doesn't have embeddings in memories
        // table either (they're not in the oplog payload). This is expected in V1:
        // both devices generate embeddings independently.
        // For this test, B's memories have no embeddings, so recall returns empty.
        // This is the correct V1 behavior — embedding sync is deferred.

        // Just verify the memory data converged
        let a_stats = a.stats(None).unwrap();
        let b_stats = b.stats(None).unwrap();
        assert_eq!(a_stats.active_memories, b_stats.active_memories);
    }

    // ── V2: Conflict integration tests ──

    #[test]
    fn test_conflict_resolution_replicates() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        let rid_a = a
            .record(
                "birthday March 5",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let rid_b = a
            .record(
                "birthday March 15",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(2.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        // Create and resolve a conflict on A
        let conflict = crate::conflict::create_conflict(
            &a,
            &crate::types::ConflictType::IdentityFact,
            &rid_a,
            &rid_b,
            Some("User"),
            Some("birthday"),
            "conflicting birthdays",
        )
        .unwrap();

        a.resolve_conflict(
            &conflict.conflict_id,
            "keep_a",
            Some(&rid_a),
            None,
            Some("Confirmed March 5"),
        )
        .unwrap();

        // Sync to B
        sync_bidirectional(&a, &b).unwrap();

        // B should have the conflict record (resolved)
        let b_conflict = b.get_conflict(&conflict.conflict_id).unwrap();
        assert!(b_conflict.is_some());
        assert_eq!(b_conflict.unwrap().status, "resolved");

        // B should have memory_b tombstoned
        let mem_b_on_b = b.get(&rid_b).unwrap().unwrap();
        assert_eq!(mem_b_on_b.consolidation_status, "tombstoned");
    }

    #[test]
    fn test_correction_replicates() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        let rid = a
            .record(
                "color is green",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        sync_bidirectional(&a, &b).unwrap();

        // Correct on A. Issue #47 (v0.7.20): correct() now mutates in
        // place, preserves rid + created_at, requires a non-empty reason.
        // v0.9.3: importance correction — text corrections are refused
        // (CorrectionRequiresReembed) until vector-coherent correct ships;
        // the replication property under test (in-place mutation crosses
        // the sync boundary) is identical.
        let result = a
            .correct(
                &rid,
                None,
                None,             // metadata_merge
                Some(0.9),        // new_importance
                None,             // new_valence
                "User said blue", // reason (required)
            )
            .unwrap();
        assert_eq!(result.corrected_rid, rid, "rid must be preserved");
        assert!(
            !result.original_tombstoned,
            "original must not be tombstoned"
        );
        sync_bidirectional(&a, &b).unwrap();

        // B should see the in-place mutation: same rid, updated importance,
        // not tombstoned.
        let on_b = b.get(&rid).unwrap().unwrap();
        assert_ne!(
            on_b.consolidation_status, "tombstoned",
            "v0.7.20 correct() does NOT tombstone the original"
        );
        assert!(
            (on_b.importance - 0.9).abs() < 1e-9,
            "B must see the updated importance"
        );
    }

    #[test]
    fn test_conflict_detect_replicates() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        let rid_a = a
            .record(
                "mem a",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let rid_b = a
            .record(
                "mem b",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(2.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        // Create conflict on A
        crate::conflict::create_conflict(
            &a,
            &crate::types::ConflictType::Preference,
            &rid_a,
            &rid_b,
            Some("User"),
            Some("prefers"),
            "conflicting preferences",
        )
        .unwrap();

        // Sync to B
        sync_bidirectional(&a, &b).unwrap();

        // B should have the open conflict
        let b_conflicts = b
            .get_conflicts(Some("open"), None, None, None, None, 50)
            .unwrap();
        assert!(!b_conflicts.is_empty());
        assert_eq!(b_conflicts[0].conflict_type, "preference");
    }

    // ── V3 sync tests ──

    #[test]
    fn test_trigger_replicates_across_devices() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        // Fire a trigger on A
        let trigger = crate::types::Trigger {
            trigger_type: "decay_review".to_string(),
            reason: "important memory decaying".to_string(),
            urgency: 0.8,
            source_rids: vec!["rid-1".to_string()],
            suggested_action: "ask_user".to_string(),
            context: std::collections::HashMap::new(),
        };
        let ts = crate::time::now_secs();
        crate::triggers::persist_trigger(&a, &trigger, ts).unwrap();

        // Sync A -> B
        sync_bidirectional(&a, &b).unwrap();

        // B should have the trigger
        let b_triggers = b.get_pending_triggers(10).unwrap();
        assert_eq!(b_triggers.len(), 1);
        assert_eq!(b_triggers[0].trigger_type, "decay_review");
    }

    #[test]
    fn test_trigger_lifecycle_replicates() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        // Fire trigger on A
        let trigger = crate::types::Trigger {
            trigger_type: "consolidation_ready".to_string(),
            reason: "test".to_string(),
            urgency: 0.6,
            source_rids: vec![],
            suggested_action: "run_consolidation".to_string(),
            context: std::collections::HashMap::new(),
        };
        let ts = crate::time::now_secs();
        let tid = crate::triggers::persist_trigger(&a, &trigger, ts)
            .unwrap()
            .unwrap();

        // Sync A -> B (trigger arrives)
        sync_bidirectional(&a, &b).unwrap();

        // Dismiss on A
        a.dismiss_trigger(&tid).unwrap();

        // Sync again
        sync_bidirectional(&a, &b).unwrap();

        // B should see it dismissed
        let b_triggers = b.get_trigger_history(None, 10).unwrap();
        assert_eq!(b_triggers.len(), 1);
        assert_eq!(b_triggers[0].status, "dismissed");
    }

    #[test]
    fn test_pattern_replicates() {
        let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();

        // Create a hub pattern on A via edges
        for i in 0..6 {
            a.relate("Alice", &format!("target_{i}"), &format!("rel_{i}"), 1.0)
                .unwrap();
        }
        let config = crate::types::PatternConfig {
            entity_hub_min_degree: 5,
            ..Default::default()
        };
        crate::patterns::mine_patterns(&a, &config).unwrap();

        // A should have a pattern
        let a_patterns = a.get_patterns(Some("entity_hub"), None, 10).unwrap();
        assert!(!a_patterns.is_empty());

        // Sync to B
        sync_bidirectional(&a, &b).unwrap();

        // B should have the pattern
        let b_patterns = b.get_patterns(Some("entity_hub"), None, 10).unwrap();
        assert!(!b_patterns.is_empty());
        assert!(b_patterns[0].description.contains("Alice"));
    }

    #[test]
    fn test_concurrent_supersedes_records_and_resolves_supersede_merge() {
        use crate::types::{LinkType, RecordLink, RecordStatus};

        let a = YantrikDB::new_with_actor(":memory:", 8, "peer-A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "peer-B").unwrap();

        // Shared predecessor created on A and replicated to B.
        let old = a
            .record(
                "deploy target is staging",
                "semantic",
                0.7,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        sync_bidirectional(&a, &b).unwrap();

        // Both peers concurrently supersede the same predecessor with different successors.
        let succ_a = a
            .record(
                "deploy target is prod-east",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(2.0, 8),
                "default",
                0.9,
                "general",
                "user",
                None,
            )
            .unwrap();
        a.link(
            &succ_a,
            &RecordLink {
                target_rid: old.clone(),
                link_type: LinkType::Supersedes,
            },
        )
        .unwrap();

        let succ_b = b
            .record(
                "deploy target is prod-west",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(3.0, 8),
                "default",
                0.9,
                "general",
                "user",
                None,
            )
            .unwrap();
        b.link(
            &succ_b,
            &RecordLink {
                target_rid: old.clone(),
                link_type: LinkType::Supersedes,
            },
        )
        .unwrap();

        // Bidirectional sync surfaces the deterministic structural conflict on both peers.
        sync_bidirectional(&a, &b).unwrap();

        let a_conflicts = a
            .get_conflicts(Some("open"), Some("supersede_merge"), None, None, None, 50)
            .unwrap();
        let b_conflicts = b
            .get_conflicts(Some("open"), Some("supersede_merge"), None, None, None, 50)
            .unwrap();
        assert_eq!(
            a_conflicts.len(),
            1,
            "peer A must record the open supersede_merge conflict"
        );
        assert_eq!(
            b_conflicts.len(),
            1,
            "peer B must record the open supersede_merge conflict"
        );
        assert_eq!(a_conflicts[0].conflict_id, b_conflicts[0].conflict_id);
        assert_eq!(a_conflicts[0].memory_a, b_conflicts[0].memory_a);
        assert_eq!(a_conflicts[0].memory_b, b_conflicts[0].memory_b);
        assert_eq!(a_conflicts[0].priority, "high");
        assert_eq!(a_conflicts[0].detected_by, "structural");

        // Verify NOT NULL replication metadata columns (hlc, origin_actor) are populated on both peers.
        for (label, peer) in [("A", &a), ("B", &b)] {
            let (hlc, origin_actor): (Vec<u8>, String) = peer
                .conn()
                .query_row(
                    "SELECT hlc, origin_actor FROM conflicts WHERE conflict_id = ?1",
                    rusqlite::params![&a_conflicts[0].conflict_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap();
            assert!(!hlc.is_empty(), "peer {label}: hlc must be populated");
            assert!(
                !origin_actor.is_empty(),
                "peer {label}: origin_actor must be populated"
            );
            assert!(
                peer.verify_chains().unwrap().is_clean(),
                "peer {label}: supersedes graph must remain clean"
            );
        }

        // Resolve on peer A by choosing the fold loser (memory_b) to verify re-selection
        // flips selection_state without tombstoning either successor memory.
        let conflict = &a_conflicts[0];
        let chosen_winner = conflict.memory_b.clone();
        let other_successor = conflict.memory_a.clone();
        let outcome = a
            .resolve_conflict(
                &conflict.conflict_id,
                "keep_b",
                None,
                None,
                Some("prefer prod-west over fold winner"),
            )
            .unwrap();
        assert_eq!(outcome.conflict_id, conflict.conflict_id);
        assert_eq!(outcome.strategy, "keep_b");
        assert_eq!(outcome.winner_rid.as_deref(), Some(chosen_winner.as_str()));
        assert!(!outcome.loser_tombstoned);
        assert!(outcome.new_memory_rid.is_none());

        // Propagate the resolution to peer B and check full convergence.
        sync_bidirectional(&a, &b).unwrap();

        let edge_state = |db: &YantrikDB, src: &str| -> String {
            db.conn()
                .query_row(
                    "SELECT selection_state FROM record_links \
                     WHERE source_rid = ?1 AND target_rid = ?2 AND link_type = 'supersedes'",
                    rusqlite::params![src, &old],
                    |r| r.get(0),
                )
                .unwrap()
        };

        for (label, peer) in [("A", &a), ("B", &b)] {
            let resolved = peer
                .get_conflict(&conflict.conflict_id)
                .unwrap()
                .expect("resolved conflict row present");
            assert_eq!(
                resolved.status, "resolved",
                "peer {label}: conflict resolved"
            );
            assert_eq!(
                resolved.winner_rid.as_deref(),
                Some(chosen_winner.as_str()),
                "peer {label}: winner_rid matches"
            );
            assert_eq!(
                peer.get(&chosen_winner)
                    .unwrap()
                    .unwrap()
                    .consolidation_status,
                "active",
                "peer {label}: chosen successor stays active"
            );
            assert_eq!(
                peer.get(&other_successor)
                    .unwrap()
                    .unwrap()
                    .consolidation_status,
                "active",
                "peer {label}: non-selected successor must NOT be tombstoned"
            );
            assert_eq!(
                edge_state(peer, &chosen_winner),
                "selected",
                "peer {label}: chosen edge is selected"
            );
            assert_eq!(
                edge_state(peer, &other_successor),
                "rejected_conflict",
                "peer {label}: other edge is rejected_conflict"
            );
            assert_eq!(
                peer.resolve_current(&old).unwrap(),
                (chosen_winner.clone(), RecordStatus::Active),
                "peer {label}: resolve_current walks to chosen winner"
            );
            assert!(
                peer.verify_chains().unwrap().is_clean(),
                "peer {label}: supersedes graph remains clean after resolution"
            );
        }
    }

    #[test]
    fn test_supersede_merge_resolve_helper_guards_and_out_of_order_convergence() {
        use crate::replication::{apply_ops, extract_ops_since};
        use crate::types::{LinkType, RecordLink, RecordStatus};

        let a = YantrikDB::new_with_actor(":memory:", 8, "peer-A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "peer-B").unwrap();

        let old = a
            .record(
                "fact v1",
                "semantic",
                0.7,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        sync_bidirectional(&a, &b).unwrap();

        let succ_a = a
            .record(
                "fact v2a",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(2.0, 8),
                "default",
                0.9,
                "general",
                "user",
                None,
            )
            .unwrap();
        a.link(
            &succ_a,
            &RecordLink {
                target_rid: old.clone(),
                link_type: LinkType::Supersedes,
            },
        )
        .unwrap();

        let succ_b = b
            .record(
                "fact v2b",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(3.0, 8),
                "default",
                0.9,
                "general",
                "user",
                None,
            )
            .unwrap();
        b.link(
            &succ_b,
            &RecordLink {
                target_rid: old.clone(),
                link_type: LinkType::Supersedes,
            },
        )
        .unwrap();

        let unrelated = a
            .record(
                "unrelated memory",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(4.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        sync_bidirectional(&a, &b).unwrap();

        let conflict = a
            .get_conflicts(Some("open"), Some("supersede_merge"), None, None, None, 50)
            .unwrap()
            .into_iter()
            .next()
            .expect("open supersede_merge conflict");

        // Unsafe / invalid strategies and non-candidate winners must be refused.
        assert!(matches!(
            a.resolve_conflict(
                &conflict.conflict_id,
                "merge",
                None,
                Some("merged text"),
                None
            ),
            Err(YantrikDbError::InvalidInput(_))
        ));
        assert!(matches!(
            a.reclassify_conflict(&conflict.conflict_id, "minor"),
            Err(YantrikDbError::InvalidInput(_))
        ));
        assert!(matches!(
            a.resolve_supersede_merge(&conflict.conflict_id, &unrelated, None),
            Err(YantrikDbError::InvalidInput(_))
        ));

        // Resolve via dedicated structural helper choosing the fold loser (memory_b).
        let chosen = conflict.memory_b.clone();
        let outcome = a
            .resolve_supersede_merge(&conflict.conflict_id, &chosen, Some("selected via helper"))
            .unwrap();
        assert_eq!(outcome.winner_rid.as_deref(), Some(chosen.as_str()));
        assert!(!outcome.loser_tombstoned);

        // Apply all ops from A onto a fresh replica C in reverse order so
        // `conflict_resolve` arrives before the `link` ops that surface the conflict.
        let mut reversed_ops = extract_ops_since(&a.conn(), None, None, None, 1000).unwrap();
        reversed_ops.reverse();
        let c = YantrikDB::new_with_actor(":memory:", 8, "peer-C").unwrap();
        apply_ops(&c, &reversed_ops).unwrap();

        let resolved = c
            .get_conflict(&conflict.conflict_id)
            .unwrap()
            .expect("conflict materialized on out-of-order replica");
        assert_eq!(resolved.status, "resolved");
        assert_eq!(resolved.winner_rid.as_deref(), Some(chosen.as_str()));
        assert_eq!(
            c.resolve_current(&old).unwrap(),
            (chosen.clone(), RecordStatus::Active)
        );
        assert!(c.verify_chains().unwrap().is_clean());
        assert_eq!(
            c.get(&succ_a).unwrap().unwrap().consolidation_status,
            "active"
        );
        assert_eq!(
            c.get(&succ_b).unwrap().unwrap().consolidation_status,
            "active"
        );
    }

    #[test]
    fn test_supersede_merge_keep_both_preserves_chain_and_memories() {
        use crate::types::{LinkType, RecordLink};

        let a = YantrikDB::new_with_actor(":memory:", 8, "peer-A").unwrap();
        let b = YantrikDB::new_with_actor(":memory:", 8, "peer-B").unwrap();

        let old = a
            .record(
                "config v1",
                "semantic",
                0.7,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        sync_bidirectional(&a, &b).unwrap();

        let succ_a = a
            .record(
                "config v2a",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(2.0, 8),
                "default",
                0.9,
                "general",
                "user",
                None,
            )
            .unwrap();
        a.link(
            &succ_a,
            &RecordLink {
                target_rid: old.clone(),
                link_type: LinkType::Supersedes,
            },
        )
        .unwrap();

        let succ_b = b
            .record(
                "config v2b",
                "semantic",
                0.8,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(3.0, 8),
                "default",
                0.9,
                "general",
                "user",
                None,
            )
            .unwrap();
        b.link(
            &succ_b,
            &RecordLink {
                target_rid: old,
                link_type: LinkType::Supersedes,
            },
        )
        .unwrap();

        sync_bidirectional(&a, &b).unwrap();

        let conflict = a
            .get_conflicts(Some("open"), Some("supersede_merge"), None, None, None, 50)
            .unwrap()
            .into_iter()
            .next()
            .expect("open supersede_merge conflict");

        let outcome = a
            .resolve_conflict(
                &conflict.conflict_id,
                "keep_both",
                None,
                None,
                Some("keep both successors active"),
            )
            .unwrap();
        assert_eq!(outcome.strategy, "keep_both");
        assert!(outcome.winner_rid.is_none());
        assert!(!outcome.loser_tombstoned);

        sync_bidirectional(&a, &b).unwrap();

        for peer in [&a, &b] {
            let resolved = peer.get_conflict(&conflict.conflict_id).unwrap().unwrap();
            assert_eq!(resolved.status, "resolved");
            assert_eq!(
                peer.get(&succ_a).unwrap().unwrap().consolidation_status,
                "active"
            );
            assert_eq!(
                peer.get(&succ_b).unwrap().unwrap().consolidation_status,
                "active"
            );
            assert!(peer.verify_chains().unwrap().is_clean());
        }
    }
}
