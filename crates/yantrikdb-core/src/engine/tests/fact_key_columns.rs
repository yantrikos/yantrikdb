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

// ── fact_keys: enumerate current heads by prefix ──

fn rec_at(db: &YantrikDB, text: &str, key: &str, ns: &str, ts: f64) -> String {
    db.record_with_idempotency(
        text,
        "semantic",
        0.5,
        0.0,
        604800.0,
        &serde_json::json!({"fact_key": key, "value": text}),
        &vec_seed(1.0, 8),
        ns,
        0.8,
        "general",
        "user",
        None,
        None,
        Some(ts),
    )
    .unwrap()
}

fn listed(listing: &crate::FactKeyListing) -> Vec<(String, Vec<String>)> {
    listing
        .keys
        .iter()
        .map(|k| {
            (
                k.key.clone(),
                k.heads.iter().map(|h| h.rid.clone()).collect(),
            )
        })
        .collect()
}

#[test]
fn fact_keys_groups_current_heads_by_key_in_key_order() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    assert_eq!(
        db.fact_keys("default", "work/", 100).unwrap(),
        crate::FactKeyListing::default()
    );

    let s1 = rec_at(&db, "status one", "work/engine/status", "default", 1_000.0);
    let s2 = rec_at(&db, "status two", "work/engine/status", "default", 2_000.0);
    supersede(&db, &s2, &s1);
    let next = rec_at(&db, "next step", "work/engine/next", "default", 1_500.0);
    // Two writers raced on the plugin's blocker: both are current.
    let b1 = rec_at(&db, "blocker a", "work/plugin/blocker", "default", 3_000.0);
    let b2 = rec_at(&db, "blocker b", "work/plugin/blocker", "default", 4_000.0);
    // Outside the prefix, and the same key in another namespace.
    let host = rec_at(&db, "host ip", "ct128/ip", "default", 1_000.0);
    let lab = rec_at(&db, "lab status", "work/engine/status", "lab", 5_000.0);
    // Unkeyed records never appear.
    rec(&db, "an unnamed note", serde_json::json!({}), "default");

    let work = db.fact_keys("default", "work/", 100).unwrap();
    assert!(!work.truncated);
    assert_eq!(
        listed(&work),
        vec![
            ("work/engine/next".to_string(), vec![next.clone()]),
            ("work/engine/status".to_string(), vec![s2.clone()]),
            (
                "work/plugin/blocker".to_string(),
                vec![b2.clone(), b1.clone()]
            ),
        ],
        "keys ascend; a superseded version is not a head; raced heads are newest first"
    );
    let status = &work.keys[1].heads[0];
    assert_eq!(status.text, "status two");
    assert_eq!(status.created_at, 2_000.0);
    assert_eq!(status.metadata["value"], "status two");
    assert_eq!(status.metadata["fact_key"], "work/engine/status");

    // The prefix is normalised like a key, and need not end at a '/'.
    let engine = db.fact_keys("", " WORK/Engine/ ", 100).unwrap();
    assert_eq!(engine.keys.len(), 2);
    assert_eq!(
        listed(&db.fact_keys("default", "work/engine/status", 100).unwrap()),
        vec![("work/engine/status".to_string(), vec![s2.clone()])],
        "a key equal to the prefix is included"
    );
    assert_eq!(
        listed(&db.fact_keys("default", "work/eng", 100).unwrap()).len(),
        2
    );
    assert!(db
        .fact_keys("default", "work/engine/statuses", 100)
        .unwrap()
        .keys
        .is_empty());

    // The empty prefix is every key in the namespace.
    let all = db.fact_keys("default", "", 100).unwrap();
    assert_eq!(all.keys[0].key, "ct128/ip");
    assert_eq!(all.keys[0].heads[0].rid, host);
    assert_eq!(all.keys.len(), 4);

    // Another namespace is another set of facts.
    assert_eq!(
        listed(&db.fact_keys("lab", "work/", 100).unwrap()),
        vec![("work/engine/status".to_string(), vec![lab])]
    );

    // The enumerator agrees with the per-key lookup on every key.
    for entry in &all.keys {
        let heads: Vec<String> = entry.heads.iter().map(|h| h.rid.clone()).collect();
        assert_eq!(db.fact_key_heads(&entry.key, "default").unwrap(), heads);
    }
}

#[test]
fn fact_keys_stops_at_the_limit_and_says_so() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for (i, line) in ["a", "b", "c", "d", "e"].iter().enumerate() {
        // Two versions per key, so a page boundary falls between rows of
        // one key only if grouping is wrong.
        let k = format!("work/{line}/status");
        rec_at(&db, &format!("{line} old"), &k, "default", i as f64);
        rec_at(&db, &format!("{line} new"), &k, "default", 100.0 + i as f64);
    }
    let two = db.fact_keys("default", "work/", 2).unwrap();
    assert!(two.truncated);
    assert_eq!(
        two.keys.iter().map(|k| k.key.as_str()).collect::<Vec<_>>(),
        vec!["work/a/status", "work/b/status"]
    );
    assert!(
        two.keys.iter().all(|k| k.heads.len() == 2),
        "a key is never split across the limit"
    );
    let five = db.fact_keys("default", "work/", 5).unwrap();
    assert!(!five.truncated, "exactly `limit` keys is not truncated");
    assert_eq!(five.keys.len(), 5);
    assert!(db.fact_keys("default", "work/", 6).unwrap().keys.len() == 5);

    for bad_limit in [0, crate::FACT_KEYS_MAX_LIMIT + 1] {
        assert!(matches!(
            db.fact_keys("default", "work/", bad_limit).unwrap_err(),
            crate::error::YantrikDbError::InvalidInput(_)
        ));
    }
    assert!(db
        .fact_keys("default", "work/", crate::FACT_KEYS_MAX_LIMIT)
        .is_ok());
    for bad_prefix in ["-work", "work/%", "work/ engine", "/"] {
        assert!(
            matches!(
                db.fact_keys("default", bad_prefix, 10).unwrap_err(),
                crate::error::YantrikDbError::InvalidInput(_)
            ),
            "{bad_prefix:?} should be refused"
        );
    }
}

#[test]
fn fact_keys_omits_forgotten_heads_and_fully_forgotten_keys() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let v1 = rec_at(&db, "v1", "work/x/status", "default", 1.0);
    let v2 = rec_at(&db, "v2", "work/x/status", "default", 2.0);
    supersede(&db, &v2, &v1);
    let gone = rec_at(&db, "only version", "work/y/status", "default", 3.0);
    assert!(db.forget(&v2).unwrap());
    assert!(db.forget(&gone).unwrap());
    let listing = db.fact_keys("default", "work/", 10).unwrap();
    for entry in &listing.keys {
        assert!(
            entry.heads.iter().all(|h| h.rid != v2 && h.rid != gone),
            "a tombstoned record is never a head: {listing:?}"
        );
    }
    assert!(
        listing.keys.iter().all(|k| k.key != "work/y/status"),
        "a key whose only version was forgotten is absent: {listing:?}"
    );
    // Same answer as the per-key lookup.
    let x: Vec<String> = listing
        .keys
        .iter()
        .filter(|k| k.key == "work/x/status")
        .flat_map(|k| k.heads.iter().map(|h| h.rid.clone()))
        .collect();
    assert_eq!(x, db.fact_key_heads("work/x/status", "default").unwrap());
}

#[test]
fn fact_keys_decrypts_text_and_metadata_on_an_encrypted_store() {
    let mut key = [0u8; 32];
    for (i, b) in key.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(11).wrapping_add(3);
    }
    let db = YantrikDB::new_encrypted(":memory:", 8, &key).unwrap();
    let rid = rec_at(&db, "sealed status", "work/vault/status", "default", 10.0);
    let listing = db.fact_keys("default", "work/", 10).unwrap();
    assert_eq!(listing.keys.len(), 1);
    let head = &listing.keys[0].heads[0];
    assert_eq!(head.rid, rid);
    assert_eq!(head.text, "sealed status");
    assert_eq!(head.metadata["value"], "sealed status");
}

fn fact_keys_plan(db: &YantrikDB) -> Vec<String> {
    let conn = db.conn();
    let mut stmt = conn
        .prepare(&format!(
            "EXPLAIN QUERY PLAN {}",
            crate::engine::links::FACT_KEYS_SQL
        ))
        .unwrap();
    stmt.query_map(rusqlite::params!["default", "work/", "work/~"], |r| {
        r.get::<_, String>(3)
    })
    .unwrap()
    .map(|r| r.unwrap())
    .collect()
}

/// Plans the exact statement `fact_keys` runs, on a namespace where most
/// rows are unkeyed or keyed outside the prefix. The scan must be a range
/// over the partial index in key order: no walk of the namespace by
/// `created_at`, and no sort step that would read every match before
/// returning the first.
#[test]
fn the_prefix_scan_is_a_range_over_the_partial_index() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    // 240 rows: under the vector delta's 256-write admission cap.
    for i in 0..240 {
        let meta = match i % 3 {
            0 => serde_json::json!({}),
            1 => serde_json::json!({"fact_key": format!("host/h{i}")}),
            _ => serde_json::json!({"fact_key": format!("work/l{i}/status")}),
        };
        rec(&db, &format!("row {i}"), meta, "default");
    }
    {
        let conn = db.conn();
        conn.execute_batch("ANALYZE").unwrap();
    }
    let plan = fact_keys_plan(&db);
    let memories_step: Vec<&String> = plan
        .iter()
        .filter(|p| p.contains(" m ") || p.ends_with(" m"))
        .collect();
    assert!(
        memories_step
            .iter()
            .any(|p| p.contains("idx_memories_fact_key")
                && p.contains("fact_key>?")
                && p.contains("fact_key<?")),
        "the prefix scan must be a range over the fact_key index: {plan:?}"
    );
    assert!(
        !plan.iter().any(|p| p.contains("TEMP B-TREE")),
        "the scan must come out in key order without a sort: {plan:?}"
    );
    assert!(
        !plan.iter().any(|p| p.contains("idx_memories_source_turn")),
        "the prefix scan must not walk the namespace by created_at: {plan:?}"
    );
    let listing = db.fact_keys("default", "work/", 1000).unwrap();
    assert_eq!(listing.keys.len(), 80);
    assert!(listing.keys.iter().all(|k| k.key.starts_with("work/")));
    assert!(listing.keys.windows(2).all(|w| w[0].key < w[1].key));
}
