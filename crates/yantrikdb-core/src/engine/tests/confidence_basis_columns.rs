use super::*;

// ── Issue #319: the v37 `confidence_basis` column, populated at last ──
//
// The column mirrors the record's DECLARED `confidence_basis` (metadata
// JSON), stamped by every metadata-persisting writer from the ONE parse
// site — `crate::provenance::confidence_basis_column_value`, the write
// gate's own parse — so the column holds exactly the validated declared
// basis in canonical form, or NULL when the record declares none (NULL =
// unspecified). Before this change NO production insert bound the
// column, so every row carried NULL no matter what it declared.
//
// The read-back tests below drive each production write path and assert
// the column at SQL. (Three of the nine insert sites named on the issue
// — audit.rs's two and stats.rs's stub — are test-only raw inserts on
// current main, simulating rows that bypass the engine; there is no
// production path there to stamp, and their metadata declares no basis.)
// =====================================================================

fn column_basis(db: &YantrikDB, rid: &str) -> Option<String> {
    db.conn()
        .query_row(
            "SELECT confidence_basis FROM memories WHERE rid = ?1",
            params![rid],
            |r| r.get(0),
        )
        .unwrap()
}

fn drain(db: &YantrikDB) {
    for _ in 0..50 {
        if db.apply_pending_ops_once(500).unwrap() == 0 {
            return;
        }
    }
    panic!("pending ops did not drain");
}

/// Census approximation: rows whose metadata visibly declares a basis
/// from the simple (non-`learned(...)`) vocabulary while the column is
/// NULL. Zero is the invariant. The exact-value read-backs are the real
/// pins; this catches a writer added later that forgets the stamp.
fn census_violations(conn: &rusqlite::Connection) -> i64 {
    conn.query_row(
        "SELECT COUNT(*) FROM memories \
         WHERE confidence_basis IS NULL \
           AND json_valid(metadata) \
           AND lower(trim(json_extract(metadata, '$.confidence_basis'))) IN \
               ('observation', 'asserted', 'confirmation', 'verification', \
                'inference', 'assumption')",
        [],
        |r| r.get(0),
    )
    .unwrap()
}

#[test]
fn record_path_stamps_the_validated_basis() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rec = |text: &str, meta: serde_json::Value, source: &str| -> String {
        db.record(
            text,
            "episodic",
            0.5,
            0.0,
            604800.0,
            &meta,
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            source,
            None,
        )
        .unwrap()
    };

    // Canonicalization: the validated value is stored in canonical form
    // (whitespace/case rescue), exactly as the gate parses it.
    let rid = rec(
        "observed",
        serde_json::json!({"confidence_basis": " Observation "}),
        "user",
    );
    assert_eq!(column_basis(&db, &rid).as_deref(), Some("observation"));

    // `learned(<model>)` carries its model id through canonicalization.
    let rid = rec(
        "learned",
        serde_json::json!({"confidence_basis": "Learned(bge-base-en-v1.5)"}),
        "user",
    );
    assert_eq!(
        column_basis(&db, &rid).as_deref(),
        Some("learned(bge-base-en-v1.5)")
    );

    // No declared basis: NULL (unspecified), never invented.
    let rid = rec("plain", serde_json::json!({}), "user");
    assert_eq!(column_basis(&db, &rid), None);

    // A basis outside the closed vocabulary is never stored: on a
    // free-form source the gate does not bind (documented gate scope),
    // the write lands, and the column stays NULL rather than holding an
    // unvalidated string.
    let rid = rec(
        "unvalidated",
        serde_json::json!({"confidence_basis": "nonsense"}),
        "manager",
    );
    assert_eq!(column_basis(&db, &rid), None);

    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn record_batch_stamps_each_items_basis() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let mk = |text: &str, meta: serde_json::Value| RecordInput {
        created_at: None,
        idempotency_key: None,
        text: text.into(),
        memory_type: "episodic".into(),
        importance: 0.5,
        valence: 0.0,
        half_life: 604800.0,
        metadata: meta,
        embedding: vec_seed(1.0, 8),
        namespace: "default".into(),
        certainty: 0.8,
        domain: "general".into(),
        source: "user".into(),
        emotional_state: None,
    };
    let rids = db
        .record_batch(&[
            mk(
                "with basis",
                serde_json::json!({"confidence_basis": "asserted"}),
            ),
            mk("without basis", serde_json::json!({})),
        ])
        .unwrap();
    assert_eq!(rids.len(), 2);
    assert_eq!(column_basis(&db, &rids[0]).as_deref(), Some("asserted"));
    assert_eq!(column_basis(&db, &rids[1]), None);
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn record_with_rid_carries_the_basis_forward() {
    // The deterministic-replay / copy primitive persists a record whose
    // metadata the caller supplies whole: the stamped basis is the source
    // record's declared basis, carried forward through the same parse.
    let db = YantrikDB::new(":memory:", 8).unwrap();
    db.record_with_rid(
        "rid-copy",
        "copied record",
        "episodic",
        0.5,
        0.0,
        604800.0,
        &serde_json::json!({"confidence_basis": "confirmation"}),
        &vec_seed(1.0, 8),
        "default",
        0.8,
        "general",
        "user",
        None,
        1_700_000_000_000_000,
        &[],
        "test-model.v1",
        None,
        crate::provenance::WriteAdmission::Admitted,
    )
    .unwrap();
    drain(&db);
    assert_eq!(
        column_basis(&db, "rid-copy").as_deref(),
        Some("confirmation")
    );
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn replication_round_trip_preserves_the_basis() {
    use crate::replication::{apply_ops, extract_ops_since};

    let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
    let rid = a
        .record(
            "verified fact",
            "semantic",
            0.7,
            0.1,
            1000.0,
            &serde_json::json!({"confidence_basis": "verification"}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    assert_eq!(column_basis(&a, &rid).as_deref(), Some("verification"));

    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let record_op = ops.iter().find(|o| o.op_type == "record").unwrap();

    let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();
    apply_ops(&b, std::slice::from_ref(record_op)).unwrap();
    assert_eq!(
        column_basis(&b, &rid).as_deref(),
        Some("verification"),
        "the follower's column must equal the origin's validated basis"
    );
    assert_eq!(census_violations(&b.conn()), 0);
}

#[test]
fn replication_replay_fills_null_but_never_overwrites() {
    use crate::replication::{apply_ops, extract_ops_since};

    let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
    let rid = a
        .record(
            "replay me",
            "semantic",
            0.7,
            0.1,
            1000.0,
            &serde_json::json!({"confidence_basis": "verification"}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let record_op = ops.iter().find(|o| o.op_type == "record").unwrap();

    // A pre-#319 follower row (same rid, column NULL) gains its basis
    // from a re-delivery of the op. Re-delivery is modeled exactly as
    // the source_turn replay-repair test models it: the same op under a
    // fresh op id (apply_ops dedupes on op id, so a byte-identical
    // re-send is skipped before it can reach the materializer).
    let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();
    apply_ops(&b, std::slice::from_ref(record_op)).unwrap();
    b.conn()
        .execute(
            "UPDATE memories SET confidence_basis = NULL WHERE rid = ?1",
            params![rid],
        )
        .unwrap();
    let mut replay = record_op.clone();
    replay.op_id = crate::id::new_id();
    apply_ops(&b, &[replay]).unwrap();
    assert_eq!(
        column_basis(&b, &rid).as_deref(),
        Some("verification"),
        "replay must fill a NULL basis from the payload"
    );

    // A stamped row is never rewritten by a replay: the existing value
    // came from a write at least as new as this op.
    b.conn()
        .execute(
            "UPDATE memories SET confidence_basis = 'asserted' WHERE rid = ?1",
            params![rid],
        )
        .unwrap();
    let mut replay = record_op.clone();
    replay.op_id = crate::id::new_id();
    apply_ops(&b, &[replay]).unwrap();
    assert_eq!(
        column_basis(&b, &rid).as_deref(),
        Some("asserted"),
        "replay must never overwrite a stamped basis"
    );
}

/// The Layer-5 queued-record drain (stats.rs `apply_queued_reembed_record`)
/// re-encodes a record queued during a reembed cutover and inserts its
/// row: the basis declared in the queued payload's metadata is stamped.
#[test]
fn queued_reembed_drain_stamps_the_basis() {
    use crate::types::Embedder;

    #[derive(Debug)]
    struct FakeEmbedder {
        dim: usize,
    }

    impl Embedder for FakeEmbedder {
        fn embed(
            &self,
            _text: &str,
        ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(vec![0.5; self.dim])
        }
        fn dim(&self) -> usize {
            self.dim
        }
        fn fingerprint(&self) -> Option<String> {
            Some("sha256:initial".to_string())
        }
        fn name(&self) -> Option<String> {
            Some("initial".to_string())
        }
    }

    let mut db = YantrikDB::new(":memory:", 64).unwrap();
    db.set_embedder(Box::new(FakeEmbedder { dim: 64 })).unwrap();

    // Simulate the reembed cutover preamble: writes route to the queue.
    db.write_router.switch_to_queueing();
    let rid = db
        .record_text(
            "queued during cutover",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"confidence_basis": "observation"}),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();

    // Post-swap, the materializer drains the queued op into memories.
    drain(&db);
    assert_eq!(
        column_basis(&db, &rid).as_deref(),
        Some("observation"),
        "the drained row must carry the queued record's declared basis"
    );
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn backfill_stamps_legacy_rows_from_metadata_idempotently() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    // Legacy rows in the pre-#319 shape: metadata declares the basis,
    // the column is NULL because no writer ever bound it.
    let seed = |rid: &str, meta: &str| {
        db.conn()
            .execute(
                "INSERT INTO memories \
                 (rid, type, text, embedding, created_at, updated_at, importance, \
                  half_life, last_access, valence, metadata, namespace, certainty, \
                  domain, source) \
                 VALUES (?1, 'semantic', 'x', NULL, 1.0, 1.0, 0.5, 604800.0, \
                         1.0, 0.0, ?2, 'default', 0.8, 'general', 'user')",
                params![rid, meta],
            )
            .unwrap();
    };
    seed("legacy-asserted", "{\"confidence_basis\":\"Asserted\"}");
    seed("legacy-learned", "{\"confidence_basis\":\"learned(m1)\"}");
    seed("legacy-none", "{}");
    seed("legacy-bad", "{\"confidence_basis\":\"nonsense\"}");
    // A row stamped by a current writer is outside the NULL guard and
    // must never be rewritten by the backfill.
    seed("already-stamped", "{\"confidence_basis\":\"asserted\"}");
    db.conn()
        .execute(
            "UPDATE memories SET confidence_basis = 'verification' \
             WHERE rid = 'already-stamped'",
            [],
        )
        .unwrap();

    // Batch of 2 forces the resumable cursor through several calls.
    let mut progress = db.maintain_confidence_basis_backfill(2).unwrap();
    let mut calls = 1;
    while !progress.complete {
        progress = db.maintain_confidence_basis_backfill(2).unwrap();
        calls += 1;
        assert!(calls <= 10, "backfill must terminate");
    }
    assert!(calls > 1, "batch=2 over 4 candidates must take >1 call");

    assert_eq!(
        column_basis(&db, "legacy-asserted").as_deref(),
        Some("asserted"),
        "canonicalized from the metadata's declared value"
    );
    assert_eq!(
        column_basis(&db, "legacy-learned").as_deref(),
        Some("learned(m1)")
    );
    assert_eq!(
        column_basis(&db, "legacy-none"),
        None,
        "no declared basis: stays NULL, never invented"
    );
    assert_eq!(
        column_basis(&db, "legacy-bad"),
        None,
        "unparseable declared basis: stays NULL, never laundered"
    );
    assert_eq!(
        column_basis(&db, "already-stamped").as_deref(),
        Some("verification"),
        "the NULL guard protects stamped rows"
    );

    // Idempotent: a fresh pass completes and changes nothing.
    let again = db.maintain_confidence_basis_backfill(100).unwrap();
    assert!(again.complete);
    assert_eq!(
        column_basis(&db, "legacy-asserted").as_deref(),
        Some("asserted")
    );
    assert_eq!(
        column_basis(&db, "already-stamped").as_deref(),
        Some("verification")
    );

    // A zero batch can never make progress and is refused.
    assert!(db.maintain_confidence_basis_backfill(0).is_err());
}

// ── The in-place UPDATE paths: correct() ─────────────────────────────
//
// An insert-time stamp is not enough: `correct()` rewrites a record's
// metadata in place through `metadata_merge`, so a correction that
// changes the declared basis must move the column with it (the gap
// Pranab named on #319 — the four lifecycle.rs UPDATE sites). Each test
// below drives one UPDATE site and reads the column back at SQL.

#[test]
fn correct_stamps_the_merged_basis() {
    // The scalar/metadata-only correction path (correct_impl).
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = db
        .record(
            "claim",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"confidence_basis": "observation"}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    assert_eq!(column_basis(&db, &rid).as_deref(), Some("observation"));

    // A metadata_merge that changes the basis: the column follows the
    // merged metadata, canonicalized by the same parse as the inserts.
    db.correct(
        &rid,
        None,
        Some(&serde_json::json!({"confidence_basis": " Verification "})),
        None,
        None,
        "basis upgraded on review",
    )
    .unwrap();
    assert_eq!(
        column_basis(&db, &rid).as_deref(),
        Some("verification"),
        "the column must hold the merged metadata's declared basis"
    );
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn correct_clearing_the_basis_nulls_the_column() {
    // A merge that withdraws the declaration (null = declares none)
    // clears the column: NULL is unspecified, never the stale old value.
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = db
        .record(
            "claim",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"confidence_basis": "asserted"}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    assert_eq!(column_basis(&db, &rid).as_deref(), Some("asserted"));

    db.correct(
        &rid,
        None,
        Some(&serde_json::json!({"confidence_basis": null})),
        None,
        None,
        "basis withdrawn",
    )
    .unwrap();
    assert_eq!(
        column_basis(&db, &rid),
        None,
        "a correction that removes the basis must clear the column"
    );
    assert_eq!(census_violations(&db.conn()), 0);
}

#[cfg(feature = "bundled-embedder")]
#[test]
fn correct_with_reembed_stamps_the_merged_basis() {
    // The text-changing correction path (correct_with_reembed): text and
    // metadata change together, and the column follows the metadata.
    let db = YantrikDB::with_default(":memory:").unwrap();
    let rid = db
        .record_text(
            "the original claim about the quarterly report",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"confidence_basis": "asserted"}),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    assert_eq!(column_basis(&db, &rid).as_deref(), Some("asserted"));

    db.correct(
        &rid,
        Some("the corrected claim about the quarterly report"),
        Some(&serde_json::json!({"confidence_basis": "confirmation"})),
        None,
        None,
        "text and basis corrected",
    )
    .unwrap();
    assert_eq!(
        column_basis(&db, &rid).as_deref(),
        Some("confirmation"),
        "the re-embedding correction must stamp the merged basis"
    );
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn replicated_correct_stamps_the_merged_basis() {
    // apply_replicated_correct, scalar branch (no vector rides the op):
    // the follower merges the op's metadata_merge onto its own row, and
    // its column must follow its merged metadata just as the leader's did.
    use crate::replication::{apply_ops, extract_ops_since};

    let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
    let rid = a
        .record(
            "replicated claim",
            "semantic",
            0.7,
            0.1,
            1000.0,
            &serde_json::json!({"confidence_basis": "observation"}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let record_op = ops.iter().find(|o| o.op_type == "record").unwrap();

    let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();
    apply_ops(&b, std::slice::from_ref(record_op)).unwrap();
    assert_eq!(column_basis(&b, &rid).as_deref(), Some("observation"));

    a.correct(
        &rid,
        None,
        Some(&serde_json::json!({"confidence_basis": "verification"})),
        None,
        None,
        "basis upgraded on review",
    )
    .unwrap();
    assert_eq!(column_basis(&a, &rid).as_deref(), Some("verification"));

    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let correct_op = ops.iter().find(|o| o.op_type == "correct").unwrap();
    apply_ops(&b, std::slice::from_ref(correct_op)).unwrap();
    assert_eq!(
        column_basis(&b, &rid).as_deref(),
        Some("verification"),
        "the follower's scalar correct branch must stamp the merged basis"
    );
    assert_eq!(census_violations(&b.conn()), 0);
}

#[cfg(feature = "bundled-embedder")]
#[test]
fn replicated_reembed_correct_stamps_the_merged_basis() {
    // apply_replicated_correct, with-vector branch: a re-embedding
    // correction op lands the new text, the new vector, AND the merged
    // metadata's basis on the follower.
    use crate::replication::{apply_ops, extract_ops_since};

    let a = YantrikDB::with_default(":memory:").unwrap();
    let rid = a
        .record_text(
            "the original replicated claim about revenue",
            "semantic",
            0.7,
            0.1,
            1000.0,
            &serde_json::json!({"confidence_basis": "asserted"}),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let record_op = ops.iter().find(|o| o.op_type == "record").unwrap();

    let b = YantrikDB::with_default(":memory:").unwrap();
    apply_ops(&b, std::slice::from_ref(record_op)).unwrap();
    assert_eq!(column_basis(&b, &rid).as_deref(), Some("asserted"));

    a.correct(
        &rid,
        Some("the corrected replicated claim about revenue"),
        Some(&serde_json::json!({"confidence_basis": "confirmation"})),
        None,
        None,
        "text and basis corrected",
    )
    .unwrap();
    assert_eq!(column_basis(&a, &rid).as_deref(), Some("confirmation"));

    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let correct_op = ops.iter().find(|o| o.op_type == "correct").unwrap();
    apply_ops(&b, std::slice::from_ref(correct_op)).unwrap();
    assert_eq!(
        column_basis(&b, &rid).as_deref(),
        Some("confirmation"),
        "the follower's with-vector correct branch must stamp the merged basis"
    );
    assert_eq!(census_violations(&b.conn()), 0);
}
