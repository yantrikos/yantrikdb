use super::*;
use rusqlite::OptionalExtension;

// ── #398: apply paths seal text and metadata on an encrypted store ──
//
// The queued-during-reembed drain and the replicated record apply used to
// insert the payload's text and metadata as received. Payloads are
// plaintext, so on an encrypted store those rows sat on disk in plaintext
// and `get` could not decrypt them. Each test below drives one path on an
// encrypted store and checks both halves: nothing readable at rest, and
// the engine reads the record back. (The replicated consolidation has its
// own test in distributed/replication.rs, next to its private function.)
// =====================================================================

const CANARY: &str = "QUOKKA-LANTERN-5519";

fn key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(7).wrapping_add(42);
    }
    k
}

fn at_rest(db: &YantrikDB, rid: &str) -> (String, String) {
    db.conn()
        .query_row(
            "SELECT text, metadata FROM memories WHERE rid = ?1",
            params![rid],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
}

fn assert_sealed_and_readable(db: &YantrikDB, rid: &str, text: &str) {
    let (stored_text, stored_meta) = at_rest(db, rid);
    assert!(
        !stored_text.contains(CANARY) && !stored_meta.contains(CANARY),
        "text and metadata must be ciphertext at rest"
    );
    let mem = db
        .get(rid)
        .expect("the engine must decrypt its own row")
        .unwrap();
    assert_eq!(mem.text, text);
    assert_eq!(mem.metadata["note"], CANARY);
    assert_eq!(db.memory_plaintext_rows().unwrap(), 0);
}

#[derive(Debug)]
struct FakeEmbedder {
    dim: usize,
}

impl crate::types::Embedder for FakeEmbedder {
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

fn drain(db: &YantrikDB) {
    for _ in 0..50 {
        if db.apply_pending_ops_once(500).unwrap() == 0 {
            return;
        }
    }
    panic!("pending ops did not drain");
}

#[test]
fn queued_reembed_drain_seals_the_row_on_an_encrypted_store() {
    let mut db = YantrikDB::new_encrypted(":memory:", 64, &key()).unwrap();
    db.set_embedder(Box::new(FakeEmbedder { dim: 64 })).unwrap();
    db.write_router.switch_to_queueing();
    let text = format!("{CANARY} queued during cutover");
    let rid = db
        .record_text(
            &text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"note": CANARY, "fact_key": "queued/sealed"}),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    drain(&db);
    assert_sealed_and_readable(&db, &rid, &text);
    // The drain stamps the v56 column from the plaintext it seals.
    assert_eq!(
        db.fact_key_heads("queued/sealed", "default").unwrap(),
        vec![rid]
    );
}

#[test]
fn queued_reembed_drain_on_a_plaintext_store_is_unchanged() {
    // Control: encrypt_text is the identity without a key, so the fix
    // must leave a plaintext store's drained row exactly as before.
    let mut db = YantrikDB::new(":memory:", 64).unwrap();
    db.set_embedder(Box::new(FakeEmbedder { dim: 64 })).unwrap();
    db.write_router.switch_to_queueing();
    let rid = db
        .record_text(
            "plain queued text",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"note": "plain"}),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    drain(&db);
    let (stored_text, stored_meta) = at_rest(&db, &rid);
    assert_eq!(stored_text, "plain queued text");
    assert!(stored_meta.contains("\"note\":\"plain\""));
}

#[test]
fn encrypted_follower_seals_a_replicated_record() {
    use crate::replication::{apply_ops, extract_ops_since_enc};

    let leader = YantrikDB::new_encrypted(":memory:", 8, &key()).unwrap();
    let text = format!("{CANARY} replicated");
    let rid = leader
        .record(
            &text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({"note": CANARY}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    let ops =
        extract_ops_since_enc(&leader.conn(), leader.encryption(), None, None, None, 100).unwrap();
    let follower = YantrikDB::new_encrypted(":memory:", 8, &key()).unwrap();
    apply_ops(&follower, &ops).unwrap();
    assert_sealed_and_readable(&follower, &rid, &text);
}

#[test]
fn the_open_time_repair_seals_rows_written_before_the_fix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("repair.db");
    let path = path.to_str().unwrap();
    let text = format!("{CANARY} written in plaintext by a pre-#398 apply");
    let (rid, damaged_rid) = {
        let db = YantrikDB::new_encrypted(path, 8, &key()).unwrap();
        let rid = db
            .record(
                "placeholder",
                "semantic",
                0.5,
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
        let damaged_rid = db
            .record(
                "will be damaged",
                "semantic",
                0.5,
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
        // The pre-fix shape: plaintext text and metadata on an encrypted
        // store. And one damaged-ciphertext row (valid base64, wrong
        // bytes), which the repair must leave alone: it is not plaintext.
        let conn = db.conn();
        conn.execute(
            "UPDATE memories SET text = ?1, metadata = ?2 WHERE rid = ?3",
            params![text, format!("{{\"note\":\"{CANARY}\"}}"), rid],
        )
        .unwrap();
        conn.execute(
            "UPDATE memories SET text = 'QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=' WHERE rid = ?1",
            params![damaged_rid],
        )
        .unwrap();
        conn.execute("DELETE FROM meta WHERE key = 'memory_seal_repair_398'", [])
            .unwrap();
        drop(conn);
        assert_eq!(
            db.memory_plaintext_rows().unwrap(),
            1,
            "the check must see the plaintext row, and only that one"
        );
        assert!(db.get(&rid).is_err(), "pre-repair: the row cannot be read");
        (rid, damaged_rid)
    };

    let db = YantrikDB::new_encrypted(path, 8, &key()).unwrap();
    assert_sealed_and_readable(&db, &rid, &text);
    assert!(
        db.get(&damaged_rid).is_err(),
        "damaged ciphertext is not plaintext: the repair must not touch it"
    );
    // The FTS index follows the sealed text (the update trigger), so no
    // plaintext token survives there either; and VACUUM erased the pages.
    drop(db);
    let mut blob = Vec::new();
    for entry in std::fs::read_dir(dir.path()).unwrap().flatten() {
        if let Ok(b) = std::fs::read(entry.path()) {
            blob.extend_from_slice(&b);
        }
    }
    assert!(
        !blob.windows(CANARY.len()).any(|w| w == CANARY.as_bytes()),
        "no copy of the plaintext may remain anywhere in the database files"
    );
}

#[test]
fn the_repair_runs_once_and_the_check_still_sees_later_damage() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("once.db");
    let path = path.to_str().unwrap();
    let rid = {
        let db = YantrikDB::new_encrypted(path, 8, &key()).unwrap();
        let marker: Option<String> = db
            .conn()
            .query_row(
                "SELECT value FROM meta WHERE key = 'memory_seal_repair_398'",
                [],
                |r| r.get(0),
            )
            .optional()
            .unwrap();
        assert_eq!(marker.as_deref(), Some("1"), "a clean scan sets the marker");
        let rid = db
            .record(
                "x",
                "semantic",
                0.5,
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
        db.conn()
            .execute(
                "UPDATE memories SET text = 'raw plaintext written by SQL' WHERE rid = ?1",
                params![rid],
            )
            .unwrap();
        rid
    };
    let db = YantrikDB::new_encrypted(path, 8, &key()).unwrap();
    assert_eq!(
        db.memory_plaintext_rows().unwrap(),
        1,
        "the marker stops the open-time scan, not the operator's check"
    );
    assert!(db.get(&rid).is_err());
}

#[test]
fn a_plaintext_store_reports_no_plaintext_rows() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    db.record(
        "plain text with spaces",
        "semantic",
        0.5,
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
    assert_eq!(db.memory_plaintext_rows().unwrap(), 0);
}
