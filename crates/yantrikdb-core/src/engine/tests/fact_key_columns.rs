use super::*;

// ── v56 named facts: the `memories.fact_key` column and its lookup ──
//
// A writer names the fact a record is a version of in metadata JSON
// (`fact_key`). Every metadata-persisting writer mirrors it into the
// plaintext column through ONE parse site (`crate::fact_key`), and
// `fact_key_heads` finds the current version(s) by an indexed lookup. The
// read-back tests drive each production write path and assert the column
// at SQL, as the #319 confidence_basis tests do.
// =====================================================================

fn column_key(db: &YantrikDB, rid: &str) -> Option<String> {
    db.conn()
        .query_row(
            "SELECT fact_key FROM memories WHERE rid = ?1",
            params![rid],
            |r| r.get(0),
        )
        .unwrap()
}

fn row_count(db: &YantrikDB) -> i64 {
    db.conn()
        .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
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

fn rec(db: &YantrikDB, text: &str, meta: serde_json::Value, ns: &str) -> String {
    db.record(
        text,
        "semantic",
        0.5,
        0.0,
        604800.0,
        &meta,
        &vec_seed(1.0, 8),
        ns,
        0.8,
        "general",
        "user",
        None,
    )
    .unwrap()
}

fn supersede(db: &YantrikDB, newer: &str, older: &str) {
    db.link(
        newer,
        &crate::types::RecordLink {
            target_rid: older.to_string(),
            link_type: crate::types::LinkType::Supersedes,
        },
    )
    .unwrap();
}

/// Census: rows whose plaintext metadata names a valid key while the
/// column is NULL. Zero is the invariant; it catches a writer added later
/// that forgets the stamp.
fn census_violations(conn: &rusqlite::Connection) -> i64 {
    conn.query_row(
        "SELECT COUNT(*) FROM memories \
         WHERE fact_key IS NULL AND json_valid(metadata) \
           AND json_type(metadata, '$.fact_key') = 'text'",
        [],
        |r| r.get(0),
    )
    .unwrap()
}

#[test]
fn record_path_stamps_the_canonical_key_and_rewrites_the_json() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = rec(
        &db,
        "CT128 runs engine 0.27.0",
        serde_json::json!({"fact_key": " CT128/Engine-Version "}),
        "default",
    );
    assert_eq!(
        column_key(&db, &rid).as_deref(),
        Some("ct128/engine-version")
    );
    let meta: String = db
        .conn()
        .query_row(
            "SELECT metadata FROM memories WHERE rid = ?1",
            params![rid],
            |r| r.get(0),
        )
        .unwrap();
    let meta: serde_json::Value = serde_json::from_str(&meta).unwrap();
    assert_eq!(
        meta["fact_key"], "ct128/engine-version",
        "the stored JSON must hold the same canonical key as the column"
    );

    let plain = rec(&db, "no key here", serde_json::json!({}), "default");
    assert_eq!(column_key(&db, &plain), None);
    let null_key = rec(
        &db,
        "null key",
        serde_json::json!({"fact_key": null}),
        "default",
    );
    assert_eq!(column_key(&db, &null_key), None);
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn record_path_refuses_an_invalid_key_before_any_write() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let before = row_count(&db);
    for bad in [
        serde_json::json!({"fact_key": "x"}),
        serde_json::json!({"fact_key": "has space"}),
        serde_json::json!({"fact_key": "-leading"}),
        serde_json::json!({"fact_key": 42}),
    ] {
        let err = db
            .record(
                "refused",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &bad,
                &vec_seed(1.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap_err();
        assert!(
            matches!(err, crate::error::YantrikDbError::InvalidInput(_)),
            "{bad}: expected InvalidInput, got {err:?}"
        );
    }
    assert_eq!(row_count(&db), before, "a refused key must write nothing");
}

#[test]
fn record_batch_stamps_each_item_and_refuses_the_batch_on_a_bad_key() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let mk = |text: &str, meta: serde_json::Value| crate::types::RecordInput {
        created_at: None,
        idempotency_key: None,
        text: text.into(),
        memory_type: "semantic".into(),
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
            mk("keyed", serde_json::json!({"fact_key": "Host/IP"})),
            mk("unkeyed", serde_json::json!({})),
        ])
        .unwrap();
    assert_eq!(column_key(&db, &rids[0]).as_deref(), Some("host/ip"));
    assert_eq!(column_key(&db, &rids[1]), None);

    let before = row_count(&db);
    let err = db
        .record_batch(&[
            mk("fine", serde_json::json!({"fact_key": "host/ip"})),
            mk("bad", serde_json::json!({"fact_key": "!!"})),
        ])
        .unwrap_err();
    assert!(matches!(err, crate::error::YantrikDbError::InvalidInput(_)));
    assert_eq!(
        row_count(&db),
        before,
        "one bad key refuses the whole batch"
    );
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn record_with_rid_carries_the_key_forward() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    db.record_with_rid(
        "rid-copy",
        "copied record",
        "semantic",
        0.5,
        0.0,
        604800.0,
        &serde_json::json!({"fact_key": "host/ip"}),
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
    assert_eq!(column_key(&db, "rid-copy").as_deref(), Some("host/ip"));
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn replication_round_trip_and_replay_repair() {
    use crate::replication::{apply_ops, extract_ops_since};

    let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
    let rid = rec(
        &a,
        "keyed fact",
        serde_json::json!({"fact_key": "host/ip"}),
        "default",
    );
    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let record_op = ops.iter().find(|o| o.op_type == "record").unwrap();

    let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();
    apply_ops(&b, std::slice::from_ref(record_op)).unwrap();
    assert_eq!(column_key(&b, &rid).as_deref(), Some("host/ip"));
    assert_eq!(
        b.fact_key_heads("host/ip", "default").unwrap(),
        vec![rid.clone()]
    );

    // A pre-v56 follower row (column NULL) is filled by a re-delivery...
    b.conn()
        .execute(
            "UPDATE memories SET fact_key = NULL WHERE rid = ?1",
            params![rid],
        )
        .unwrap();
    let mut replay = record_op.clone();
    replay.op_id = crate::id::new_id();
    apply_ops(&b, &[replay]).unwrap();
    assert_eq!(column_key(&b, &rid).as_deref(), Some("host/ip"));

    // ...and a stamped row is never overwritten by one.
    b.conn()
        .execute(
            "UPDATE memories SET fact_key = 'other/key' WHERE rid = ?1",
            params![rid],
        )
        .unwrap();
    let mut replay = record_op.clone();
    replay.op_id = crate::id::new_id();
    apply_ops(&b, &[replay]).unwrap();
    assert_eq!(column_key(&b, &rid).as_deref(), Some("other/key"));
}

#[test]
fn replicated_supersedes_moves_the_follower_head() {
    use crate::replication::{apply_ops, extract_ops_since};

    let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
    let v1 = rec(
        &a,
        "engine 0.26.0",
        serde_json::json!({"fact_key": "ct128/engine"}),
        "default",
    );
    let v2 = rec(
        &a,
        "engine 0.27.0",
        serde_json::json!({"fact_key": "ct128/engine"}),
        "default",
    );
    supersede(&a, &v2, &v1);
    assert_eq!(
        a.fact_key_heads("ct128/engine", "default").unwrap(),
        vec![v2.clone()]
    );

    let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();
    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    apply_ops(&b, &ops).unwrap();
    assert_eq!(
        b.fact_key_heads("ct128/engine", "default").unwrap(),
        vec![v2],
        "the follower must agree on the head once the link replicates"
    );
}

#[test]
fn queued_reembed_drain_stamps_the_key() {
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
    db.write_router.switch_to_queueing();
    let rid = db
        .record_text(
            "queued during cutover",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"fact_key": "Queued/Fact"}),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    drain(&db);
    assert_eq!(column_key(&db, &rid).as_deref(), Some("queued/fact"));
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn correct_can_name_a_fact_and_refuses_an_invalid_key() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = rec(&db, "unnamed at first", serde_json::json!({}), "default");
    db.correct(
        &rid,
        None,
        Some(&serde_json::json!({"fact_key": "Late/Name"})),
        None,
        None,
        "named the fact",
    )
    .unwrap();
    assert_eq!(column_key(&db, &rid).as_deref(), Some("late/name"));

    let err = db
        .correct(
            &rid,
            None,
            Some(&serde_json::json!({"fact_key": "no"})),
            None,
            None,
            "bad rename",
        )
        .unwrap_err();
    assert!(matches!(err, crate::error::YantrikDbError::InvalidInput(_)));
    assert_eq!(
        column_key(&db, &rid).as_deref(),
        Some("late/name"),
        "a refused correction leaves the key as it was"
    );

    // Clearing the key with JSON null clears the column.
    db.correct(
        &rid,
        None,
        Some(&serde_json::json!({"fact_key": null})),
        None,
        None,
        "unnamed again",
    )
    .unwrap();
    assert_eq!(column_key(&db, &rid), None);
    assert_eq!(census_violations(&db.conn()), 0);
}

#[cfg(feature = "bundled-embedder")]
#[test]
fn correct_with_reembed_stamps_the_key() {
    let db = YantrikDB::with_default(":memory:").unwrap();
    let rid = db
        .record_text(
            "the deploy host is node four",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    db.correct(
        &rid,
        Some("the deploy host is node five"),
        Some(&serde_json::json!({"fact_key": "deploy/host"})),
        None,
        None,
        "text and key corrected",
    )
    .unwrap();
    assert_eq!(column_key(&db, &rid).as_deref(), Some("deploy/host"));
    assert_eq!(census_violations(&db.conn()), 0);
}

#[test]
fn replicated_correct_stamps_the_key() {
    use crate::replication::{apply_ops, extract_ops_since};

    let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
    let rid = rec(&a, "unnamed", serde_json::json!({}), "default");
    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();
    apply_ops(&b, &ops).unwrap();
    assert_eq!(column_key(&b, &rid), None);

    a.correct(
        &rid,
        None,
        Some(&serde_json::json!({"fact_key": "named/later"})),
        None,
        None,
        "named",
    )
    .unwrap();
    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let correct_op = ops.iter().find(|o| o.op_type == "correct").unwrap();
    apply_ops(&b, std::slice::from_ref(correct_op)).unwrap();
    assert_eq!(column_key(&b, &rid).as_deref(), Some("named/later"));
}

#[cfg(feature = "bundled-embedder")]
#[test]
fn replicated_reembed_correct_stamps_the_key() {
    use crate::replication::{apply_ops, extract_ops_since};

    let a = YantrikDB::with_default(":memory:").unwrap();
    let rid = a
        .record_text(
            "the deploy host is node four",
            "semantic",
            0.7,
            0.1,
            1000.0,
            &serde_json::json!({}),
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

    a.correct(
        &rid,
        Some("the deploy host is node five"),
        Some(&serde_json::json!({"fact_key": "deploy/host"})),
        None,
        None,
        "text and key corrected",
    )
    .unwrap();
    let ops = extract_ops_since(&a.conn(), None, None, None, 100).unwrap();
    let correct_op = ops.iter().find(|o| o.op_type == "correct").unwrap();
    apply_ops(&b, std::slice::from_ref(correct_op)).unwrap();
    assert_eq!(column_key(&b, &rid).as_deref(), Some("deploy/host"));
}

// ── fact_key_heads ──

#[test]
fn heads_follow_the_chain_and_stay_in_their_namespace() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    assert!(db
        .fact_key_heads("ct128/engine", "default")
        .unwrap()
        .is_empty());

    let v1 = rec(
        &db,
        "engine 0.26.0",
        serde_json::json!({"fact_key": "ct128/engine"}),
        "default",
    );
    assert_eq!(
        db.fact_key_heads("ct128/engine", "default").unwrap(),
        vec![v1.clone()]
    );

    let v2 = rec(
        &db,
        "engine 0.27.0",
        serde_json::json!({"fact_key": "ct128/engine"}),
        "default",
    );
    supersede(&db, &v2, &v1);
    assert_eq!(
        db.fact_key_heads("ct128/engine", "default").unwrap(),
        vec![v2.clone()]
    );
    // The query key is normalized exactly as the write key was.
    assert_eq!(
        db.fact_key_heads(" CT128/Engine ", "default").unwrap(),
        vec![v2.clone()]
    );
    // A blank namespace is the default namespace, as on write.
    assert_eq!(
        db.fact_key_heads("ct128/engine", "").unwrap(),
        vec![v2.clone()]
    );

    // The same key in another namespace is a different fact.
    let other = rec(
        &db,
        "engine 0.20.0",
        serde_json::json!({"fact_key": "ct128/engine"}),
        "lab",
    );
    assert_eq!(
        db.fact_key_heads("ct128/engine", "lab").unwrap(),
        vec![other]
    );
    assert_eq!(
        db.fact_key_heads("ct128/engine", "default").unwrap(),
        vec![v2]
    );

    assert!(matches!(
        db.fact_key_heads("x", "default").unwrap_err(),
        crate::error::YantrikDbError::InvalidInput(_)
    ));
}

#[test]
fn heads_report_every_unsuperseded_version_newest_first() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rec_at = |text: &str, ts: f64| -> String {
        db.record_with_idempotency(
            text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"fact_key": "race/fact"}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
            None,
            Some(ts),
        )
        .unwrap()
    };
    let v1 = rec_at("first version", 1_000.0);
    let a = rec_at("writer A's version", 2_000.0);
    let b = rec_at("writer B's version", 3_000.0);
    supersede(&db, &a, &v1);
    // B lost the race: v1 already has a successor, so B never linked.
    assert_eq!(
        db.fact_key_heads("race/fact", "default").unwrap(),
        vec![b.clone(), a.clone()],
        "two writers that raced leave two heads, newest first"
    );

    // The next keyed write supersedes both (a multi-predecessor merge).
    let c = rec_at("merged version", 4_000.0);
    supersede(&db, &c, &b);
    supersede(&db, &c, &a);
    assert_eq!(db.fact_key_heads("race/fact", "default").unwrap(), vec![c]);
}

#[test]
fn a_forgotten_head_is_not_a_head() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let v1 = rec(
        &db,
        "v1",
        serde_json::json!({"fact_key": "gone/fact"}),
        "default",
    );
    let v2 = rec(
        &db,
        "v2",
        serde_json::json!({"fact_key": "gone/fact"}),
        "default",
    );
    supersede(&db, &v2, &v1);
    assert!(db.forget(&v2).unwrap());
    let heads = db.fact_key_heads("gone/fact", "default").unwrap();
    assert!(
        !heads.contains(&v2),
        "a tombstoned record must never be reported as the current version: {heads:?}"
    );
}

#[test]
fn encrypted_store_keeps_the_key_plaintext_and_the_metadata_sealed() {
    let mut key = [0u8; 32];
    for (i, b) in key.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(7).wrapping_add(42);
    }
    let db = YantrikDB::new_encrypted(":memory:", 8, &key).unwrap();
    let v1 = rec(
        &db,
        "secret v1",
        serde_json::json!({"fact_key": "vault/host"}),
        "default",
    );
    let v2 = rec(
        &db,
        "secret v2",
        serde_json::json!({"fact_key": "vault/host"}),
        "default",
    );
    supersede(&db, &v2, &v1);
    assert_eq!(column_key(&db, &v2).as_deref(), Some("vault/host"));
    assert_eq!(
        db.fact_key_heads("vault/host", "default").unwrap(),
        vec![v2.clone()]
    );
    let stored_meta: String = db
        .conn()
        .query_row(
            "SELECT metadata FROM memories WHERE rid = ?1",
            params![v2],
            |r| r.get(0),
        )
        .unwrap();
    assert!(
        !stored_meta.contains("vault/host"),
        "the metadata column must stay sealed; only the key column is plaintext"
    );
}

#[test]
fn a_v55_store_gains_the_column_and_index_on_open() {
    use tempfile::NamedTempFile;
    let tmp = NamedTempFile::new().unwrap();
    let path = tmp.path().to_str().unwrap();
    {
        let _db = YantrikDB::new(path, 8).unwrap();
    }
    // Rewind to the v55 shape: no column, no index, meta at 55.
    {
        let conn = rusqlite::Connection::open(path).unwrap();
        conn.execute_batch(
            "DROP INDEX IF EXISTS idx_memories_fact_key;
             ALTER TABLE memories DROP COLUMN fact_key;
             INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', '55');",
        )
        .unwrap();
        assert!(!table_columns(&conn, "memories").contains(&"fact_key".to_string()));
    }
    let db = YantrikDB::new(path, 8).unwrap();
    let conn = db.conn();
    assert!(table_columns(&conn, "memories").contains(&"fact_key".to_string()));
    assert!(index_exists(&conn, "idx_memories_fact_key"));
    drop(conn);
    let rid = rec(
        &db,
        "after upgrade",
        serde_json::json!({"fact_key": "up/graded"}),
        "default",
    );
    assert_eq!(
        db.fact_key_heads("up/graded", "default").unwrap(),
        vec![rid]
    );
}

fn head_lookup_plan(db: &YantrikDB) -> Vec<String> {
    let conn = db.conn();
    let mut stmt = conn
        .prepare(&format!(
            "EXPLAIN QUERY PLAN {}",
            crate::engine::links::FACT_KEY_HEADS_SQL
        ))
        .unwrap();
    stmt.query_map(rusqlite::params!["default", "a/b"], |r| {
        r.get::<_, String>(3)
    })
    .unwrap()
    .map(|r| r.unwrap())
    .collect()
}

/// Plans the exact statement `fact_key_heads` runs. The earlier version of
/// this test planned a shorter query without the `ORDER BY`, so it could
/// not see SQLite satisfy the sort with `idx_memories_source_turn` and walk
/// the whole namespace.
#[test]
fn the_head_lookup_uses_the_partial_index() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let mut keyed = Vec::new();
    for i in 0..200 {
        let key = if i % 50 == 0 { "a/b" } else { "c/d" };
        let rid = rec(
            &db,
            &format!("version {i}"),
            serde_json::json!({"fact_key": key}),
            "default",
        );
        if key == "a/b" {
            keyed.push(rid);
        }
    }
    let plan = head_lookup_plan(&db);
    let memories_step: Vec<&String> = plan
        .iter()
        .filter(|p| p.contains(" m ") || p.ends_with(" m"))
        .collect();
    assert!(
        memories_step
            .iter()
            .any(|p| p.contains("idx_memories_fact_key")),
        "keyed lookups must use the fact_key index: {plan:?}"
    );
    assert!(
        !plan.iter().any(|p| p.contains("idx_memories_source_turn")),
        "keyed lookups must not walk the namespace by created_at: {plan:?}"
    );
    // The pinned statement still answers the same: four unlinked writes of
    // one key are four heads, newest first.
    keyed.reverse();
    assert_eq!(db.fact_key_heads("a/b", "default").unwrap(), keyed);
}
