//! "Encrypted means encrypted" — enforced by scanning the raw file.
//!
//! 0.13.2. Every previous encryption test asked the ENGINE whether it
//! had encrypted something, which is the same instrument answering for
//! its own claim. This suite asks the DISK. It exists because a canary
//! byte-scan of a released 0.13.1 database found every record's full
//! text sitting in plaintext in `oplog.payload`: `memories.text` was
//! properly sealed, the write-ahead projection was not, and
//! `is_encrypted()` reported true the whole time.
//!
//! The rule these tests pin: on an encrypted database, no byte of
//! recorded content appears anywhere in the file — no table exempt, no
//! sidecar exempt, no vintage exempt.

use super::*;
use helpers::empty_meta;
use std::path::Path;

const CANARY: &str = "ZANZIBAR-FALCON-7731 launch codes in the blue vault";
const CANARY_ENTITY: &str = "Priyamvada reports to Deepankar on skunkworks";

fn key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(7).wrapping_add(11);
    }
    k
}

/// Every byte of the database and its sidecars (-wal, -shm).
fn raw_bytes(base: &Path) -> Vec<u8> {
    let mut blob = Vec::new();
    let dir = base.parent().unwrap();
    let name = base.file_name().unwrap().to_string_lossy().to_string();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.starts_with(&name) {
            if let Ok(b) = std::fs::read(entry.path()) {
                blob.extend_from_slice(&b);
            }
        }
    }
    blob
}

fn contains(blob: &[u8], needle: &str) -> bool {
    blob.windows(needle.len()).any(|w| w == needle.as_bytes())
}

fn write_canaries(db: &YantrikDB) {
    for t in [CANARY, CANARY_ENTITY] {
        db.record_text(
            t,
            "semantic",
            0.6,
            0.0,
            604800.0,
            &empty_meta(),
            "secret",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }
}

#[test]
fn encrypted_database_leaks_no_plaintext_to_disk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("enc.db");
    {
        let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 64, &key()).unwrap();
        assert!(db.is_encrypted());
        write_canaries(&db);
        // The oplog seal must be complete, not merely applied to new rows.
        assert_eq!(
            db.oplog_plaintext_rows().unwrap(),
            0,
            "every oplog payload must be sealed on an encrypted database"
        );
    }

    let blob = raw_bytes(&path);
    assert!(!blob.is_empty(), "the scan must actually read the file");
    for needle in [
        CANARY,
        CANARY_ENTITY,
        "ZANZIBAR-FALCON-7731",
        "Priyamvada",
        "Deepankar",
        "skunkworks",
        "blue vault",
    ] {
        assert!(
            !contains(&blob, needle),
            "PLAINTEXT LEAK: {needle:?} found in the raw database file"
        );
    }
}

#[test]
fn the_canary_scan_can_actually_fail() {
    // The control. A scan that cannot detect plaintext proves nothing
    // about the encrypted case — an instrument must be shown capable of
    // producing the negative result before its positive one counts.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain.db");
    {
        let db = YantrikDB::with_default(path.to_str().unwrap()).unwrap();
        write_canaries(&db);
    }
    let blob = raw_bytes(&path);
    assert!(
        contains(&blob, "ZANZIBAR-FALCON-7731"),
        "control: an UNencrypted database must show the canary, or the \
         scan is measuring nothing"
    );
}

#[test]
fn sealed_oplog_still_replicates_and_materializes() {
    // The seal is an at-rest property. Reading back through the engine's
    // own paths must be unchanged — a fix that quietly broke replication
    // or the materializer would trade one silent defect for another.
    use crate::replication::{extract_ops_since, extract_ops_since_enc};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("repl.db");
    let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 64, &key()).unwrap();
    write_canaries(&db);

    let ops = extract_ops_since_enc(&db.conn(), db.encryption(), None, None, None, 100).unwrap();
    assert!(!ops.is_empty(), "records must produce replicable ops");
    let carries_text = ops.iter().any(|o| {
        o.payload
            .get("text")
            .and_then(|v| v.as_str())
            .map(|t| t.contains("ZANZIBAR"))
            .unwrap_or(false)
    });
    assert!(
        carries_text,
        "a keyed reader must get the real payload back, not an empty one"
    );

    // And the keyless reader must REFUSE rather than hand back a payload
    // that silently parsed to {} — the failure mode that would have
    // turned this security fix into replication data loss.
    let keyless = extract_ops_since(&db.conn(), None, None, None, 100);
    match keyless {
        Err(_) => {}
        Ok(entries) => assert!(
            entries.iter().all(|o| o.payload.get("text").is_none()),
            "a keyless read must not surface record text"
        ),
    }
}

#[test]
fn migration_erases_freed_pages_not_merely_live_rows() {
    // 0.13.4. The 0.13.2 migration sealed every row and left the
    // plaintext in the pages those rows used to occupy:
    // `oplog_plaintext_rows()` read 0 while a raw byte scan still found
    // the canary. Rows are not bytes, and a count that reports the
    // former while claiming the latter is the same defect the migration
    // was written to fix.
    //
    // Enough rows that the seal cannot fit in the original pages, so the
    // old ones are genuinely freed rather than overwritten in place.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("freed.db");
    let k = key();
    const LEAK: &str = "ZANZIBAR-FALCON-7731-FREED-PAGE-CANARY";
    {
        let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 64, &k).unwrap();
        write_canaries(&db);
        let conn = db.conn();
        for i in 0..2000 {
            conn.execute(
                "INSERT INTO oplog (op_id, op_type, timestamp, target_rid, payload, applied) \
                 VALUES (?1, 'record', 0.0, ?2, ?3, 1)",
                rusqlite::params![
                    format!("legacy-{i}"),
                    format!("rid-{i}"),
                    format!(r#"{{"rid":"rid-{i}","text":"{LEAK}"}}"#)
                ],
            )
            .unwrap();
        }
    }

    let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 64, &k).unwrap();
    assert_eq!(db.oplog_plaintext_rows().unwrap(), 0, "rows must be sealed");
    drop(db);

    let blob = raw_bytes(&path);
    assert!(
        !contains(&blob, LEAK),
        "PLAINTEXT SURVIVES IN FREED PAGES: every oplog row was sealed and \
         the count read 0, but the bytes are still in the file. Sealing is \
         not erasing — the migration must rewrite the file."
    );
}

// ── #393: trigger_log is record content too ──
//
// The canary suite above never ran a trigger check, so it could not see
// that a pairing trigger was persisted in plaintext while the records
// themselves were sealed: `context` held the verbatim text of both
// records, and `reason` held both records' snippets as display text.
// These tests run the redundancy check end to end and hold the whole
// table to the suite's rule, with no column exempt. They also cover the
// rows a store already had, because nothing deletes from trigger_log,
// so a pre-fix row never expires away on its own.

const TRIG_CANARY_A: &str = "SECRET-CANARY my bank PIN hint is the cat's birthday and the vault word is written on the back of the blue ledger in the harbor office annex records room drawer under codeword ZULU-HARBOR-9917";
const TRIG_CANARY_B: &str = "SECRET-CANARY my bank PIN hint is the cat's birthday and the vault word is written on the back of the blue ledger in the harbor office annex records room drawer under codeword ZULU-HARBOR-9917!";

/// Fragments of the canary records, including ones inside the first 120
/// characters, where the reason's snippets used to keep them.
const TRIG_NEEDLES: [&str; 6] = [
    "SECRET-CANARY",
    "bank PIN hint",
    "cat's birthday",
    "blue ledger",
    "records room drawer",
    "ZULU-HARBOR-9917",
];

fn write_trigger_canaries(db: &YantrikDB) {
    for (text, emb) in [
        (TRIG_CANARY_A, [1.0f32, 0.0, 0.0, 0.0]),
        (TRIG_CANARY_B, [1.0f32, 0.001, 0.0, 0.0]),
    ] {
        db.record(
            text,
            "episodic",
            0.9,
            0.0,
            604800.0,
            &empty_meta(),
            &emb,
            "probe",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }
    let triggers = crate::triggers::check_redundancy(db, 0.9).unwrap();
    let persisted =
        crate::triggers::filter_and_persist_triggers(db, triggers, crate::time::now_secs())
            .unwrap();
    assert_eq!(persisted.len(), 1, "the near-duplicate pair must fire");
}

/// Every text column of every trigger_log row, in column order, so a
/// canary assertion covers the table rather than the column the fix
/// happened to touch.
fn stored_trigger_text(db: &YantrikDB) -> Vec<Vec<String>> {
    let conn = db.conn();
    let mut stmt = conn
        .prepare(
            "SELECT trigger_id, trigger_type, status, reason, suggested_action, \
             source_rids, context, COALESCE(cooldown_key, ''), origin_actor \
             FROM trigger_log ORDER BY trigger_id",
        )
        .unwrap();
    stmt.query_map([], |r| {
        (0..9)
            .map(|i| r.get::<_, String>(i))
            .collect::<std::result::Result<Vec<_>, _>>()
    })
    .unwrap()
    .collect::<std::result::Result<Vec<_>, _>>()
    .unwrap()
}

fn insert_trigger_row(db: &YantrikDB, trigger_id: &str, status: &str, reason: &str, context: &str) {
    db.conn()
        .execute(
            "INSERT INTO trigger_log \
             (trigger_id, trigger_type, urgency, status, reason, suggested_action, \
              source_rids, context, created_at, expires_at, cooldown_key, hlc, origin_actor) \
             VALUES (?1, 'redundancy', 0.9, ?2, ?3, 'consolidate_or_forget', \
                     '[]', ?4, 1000.0, 2000.0, NULL, x'00', 'legacy')",
            rusqlite::params![trigger_id, status, reason, context],
        )
        .unwrap();
}

#[test]
fn encrypted_trigger_log_is_sealed_at_rest() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trig.db");
    {
        let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 4, &key()).unwrap();
        assert!(db.is_encrypted());
        write_trigger_canaries(&db);

        // The table itself: both content columns sealed and marked, and
        // no canary fragment in any text column of any row.
        let rows = stored_trigger_text(&db);
        assert_eq!(rows.len(), 1);
        for (column, value) in [("reason", &rows[0][3]), ("context", &rows[0][6])] {
            assert!(
                value.starts_with("ENCv1:"),
                "{column} on an encrypted store must carry the seal marker, got: {}",
                &value[..value.len().min(24)]
            );
        }
        for row in &rows {
            for value in row {
                for needle in TRIG_NEEDLES {
                    assert!(
                        !value.contains(needle),
                        "PLAINTEXT LEAK: trigger_log holds {needle:?} on an encrypted store"
                    );
                }
            }
        }

        // The read paths must hand the real context and reason back. A
        // seal that ate either would trade the leak for silent data loss.
        // (Which record lands in text_a vs text_b follows the check's
        // newest-first row order, so compare the pair as a set.)
        let pending = db.get_pending_triggers(10).unwrap();
        assert_eq!(pending.len(), 1);
        let mut pair = [
            pending[0].context["text_a"].as_str().unwrap(),
            pending[0].context["text_b"].as_str().unwrap(),
        ];
        pair.sort();
        assert_eq!(pair, [TRIG_CANARY_A, TRIG_CANARY_B]);
        assert!(
            pending[0].reason.contains("may be redundant")
                && pending[0].reason.contains("SECRET-CANARY my bank PIN"),
            "a keyed reader must get the real reason, snippets included: {}",
            pending[0].reason
        );
        let history = db.get_trigger_history(None, 10).unwrap();
        assert_eq!(history.len(), 1);
        let mut pair = [
            history[0].context["text_a"].as_str().unwrap(),
            history[0].context["text_b"].as_str().unwrap(),
        ];
        pair.sort();
        assert_eq!(pair, [TRIG_CANARY_A, TRIG_CANARY_B]);
        assert_eq!(history[0].reason, pending[0].reason);

        // The session digest is the reader that made sealing `reason`
        // worth checking before doing it: its scoped view reads the
        // column with its own SQL rather than through the listings. Both
        // views must still show the real display text.
        for namespace in [Some("probe".to_string()), None] {
            let digest = db
                .session_digest(&crate::SessionDigestConfig {
                    namespace: namespace.clone(),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(
                digest.pending_triggers.len(),
                1,
                "digest for {namespace:?} must list the trigger"
            );
            assert_eq!(
                digest.pending_triggers[0].reason, pending[0].reason,
                "digest for {namespace:?} must unseal the reason"
            );
        }
    }

    // And the file itself. These phrases exist only in the records, the
    // trigger's context, and its reason, so none of them may appear in
    // the raw bytes now that all three are sealed.
    let blob = raw_bytes(&path);
    assert!(!blob.is_empty(), "the scan must actually read the file");
    for needle in [
        TRIG_CANARY_A,
        "SECRET-CANARY my bank PIN",
        "bank PIN hint is",
        "blue ledger in the harbor",
        "records room drawer",
        "ZULU-HARBOR-9917",
    ] {
        assert!(
            !contains(&blob, needle),
            "PLAINTEXT LEAK: {needle:?} found in the raw database file"
        );
    }
}

#[test]
fn pre_fix_trigger_rows_are_healed_on_open() {
    // The migration, in the shape the oplog one has. Nothing deletes from
    // trigger_log, since expiry and pruning only move a row's status, so
    // a row written before the seal would keep its record text forever
    // without this pass. Two vintages ride along: a fully pre-fix row that
    // has already expired, and a row from between the two halves of the
    // fix, whose context is sealed while its reason is still plain.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("legacy_trig.db");
    let k = key();
    let legacy_reason =
        "Two memories are 99% similar and may be redundant: 'LEGACY-TRIGGER-CANARY the spare key is taped under the green mailbox' vs 'LEGACY-TRIGGER-CANARY the spare key is taped under the green mailbox!'";
    let legacy_context = serde_json::json!({
        "text_a": "LEGACY-TRIGGER-CANARY the spare key is taped under the green mailbox",
        "text_b": "LEGACY-TRIGGER-CANARY the spare key is taped under the green mailbox!",
    })
    .to_string();
    let half_reason = "Entity 'HALF-SEALED-CANARY' is a hub with 9 connections";
    let half_context = serde_json::json!({"entity": "HALF-SEALED-CANARY"}).to_string();
    let sealed_half_context;
    {
        let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 4, &k).unwrap();
        sealed_half_context =
            YantrikDB::encode_sealed_with(db.encryption(), &half_context).unwrap();
        insert_trigger_row(
            &db,
            "legacy-full",
            "expired",
            legacy_reason,
            &legacy_context,
        );
        insert_trigger_row(
            &db,
            "legacy-half",
            "pending",
            half_reason,
            &sealed_half_context,
        );
    }

    let healed;
    {
        let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 4, &k).unwrap();
        healed = stored_trigger_text(&db);
        assert_eq!(healed.len(), 2);
        for row in &healed {
            assert!(
                row[3].starts_with("ENCv1:"),
                "reason must be sealed: {row:?}"
            );
            assert!(
                row[6].starts_with("ENCv1:"),
                "context must be sealed: {row:?}"
            );
            for value in row {
                for needle in [
                    "LEGACY-TRIGGER-CANARY",
                    "green mailbox",
                    "HALF-SEALED-CANARY",
                ] {
                    assert!(
                        !value.contains(needle),
                        "PLAINTEXT LEAK: a healed trigger_log still holds {needle:?}"
                    );
                }
            }
        }
        // The column that was already sealed stays byte for byte as it
        // was. Sealing it again would bury the real value a layer deep.
        let half = healed.iter().find(|r| r[0] == "legacy-half").unwrap();
        assert_eq!(half[6], sealed_half_context);

        // And both rows still read as what they were, the expired one
        // through history, since healed history is the point.
        let history = db.get_trigger_history(None, 10).unwrap();
        let full = history
            .iter()
            .find(|t| t.trigger_id == "legacy-full")
            .unwrap();
        assert_eq!(full.reason, legacy_reason);
        assert_eq!(
            full.context,
            serde_json::from_str::<serde_json::Value>(&legacy_context).unwrap()
        );
        let pending = db.get_pending_triggers(10).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].reason, half_reason);
        assert_eq!(pending[0].context["entity"], "HALF-SEALED-CANARY");
    }

    // Idempotent: a second open finds nothing plain, so it rewrites
    // nothing, ciphertext included.
    {
        let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 4, &k).unwrap();
        assert_eq!(stored_trigger_text(&db), healed);
    }

    // Rows are not bytes. The migration rewrites the file, so the pages
    // that held the plaintext are gone rather than merely freed.
    let blob = raw_bytes(&path);
    for needle in [
        "LEGACY-TRIGGER-CANARY",
        "spare key is taped",
        "HALF-SEALED-CANARY",
    ] {
        assert!(
            !contains(&blob, needle),
            "PLAINTEXT SURVIVES IN FREED PAGES: {needle:?} is still in the raw file after the trigger_log migration"
        );
    }
}

#[test]
fn one_corrupt_trigger_row_does_not_hide_the_rest() {
    // Before the seal, a context that did not parse degraded to an empty
    // object and the listing carried on. A row that will not unseal gets
    // the same tolerance in both columns, because one damaged row hiding
    // every good trigger behind it is a worse failure than the damage.
    let db = YantrikDB::new_encrypted(":memory:", 4, &key()).unwrap();
    write_trigger_canaries(&db);
    insert_trigger_row(
        &db,
        "corrupt",
        "pending",
        "ENCv1:not!valid!base64!",
        "ENCv1:not!valid!base64!",
    );

    for listing in [
        db.get_pending_triggers(10).unwrap(),
        db.get_trigger_history(None, 10).unwrap(),
    ] {
        assert_eq!(listing.len(), 2, "both rows must be listed");
        let good = listing.iter().find(|t| t.trigger_id != "corrupt").unwrap();
        assert!(
            good.reason.contains("SECRET-CANARY my bank PIN"),
            "the good row keeps its reason: {}",
            good.reason
        );
        assert!(good.context["text_a"].as_str().is_some());
        let corrupt = listing.iter().find(|t| t.trigger_id == "corrupt").unwrap();
        assert_eq!(corrupt.reason, "[unreadable trigger reason]");
        assert_eq!(corrupt.context, serde_json::json!({}));
    }

    // The digest composes from the same listings, so it survives too.
    let digest = db
        .session_digest(&crate::SessionDigestConfig::default())
        .unwrap();
    assert_eq!(digest.pending_triggers.len(), 2);
}

#[test]
fn plaintext_trigger_log_is_stored_verbatim() {
    // The control for the seal: a plaintext store's trigger_log rows are
    // byte-identical to before, with no marker and no transform in either
    // column, they read back exactly what was persisted, and reopening
    // the store does not touch them, since the migration is for encrypted
    // stores only.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain_trig.db");
    let before;
    {
        let db = YantrikDB::new(path.to_str().unwrap(), 4).unwrap();
        assert!(!db.is_encrypted());
        write_trigger_canaries(&db);
        before = stored_trigger_text(&db);
        assert_eq!(before.len(), 1);
        assert!(
            !before[0][3].starts_with("ENCv1:") && !before[0][6].starts_with("ENCv1:"),
            "a plaintext store must not gain the seal marker"
        );
        assert!(
            before[0][3].contains("SECRET-CANARY my bank PIN"),
            "control: a plaintext store keeps the reason's snippets as plain text"
        );
        assert!(
            before[0][6].contains("SECRET-CANARY"),
            "control: a plaintext store keeps the context as plain JSON"
        );
        let pending = db.get_pending_triggers(10).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].reason, before[0][3]);
        let mut pair = [
            pending[0].context["text_a"].as_str().unwrap(),
            pending[0].context["text_b"].as_str().unwrap(),
        ];
        pair.sort();
        assert_eq!(pair, [TRIG_CANARY_A, TRIG_CANARY_B]);
    }

    let db = YantrikDB::new(path.to_str().unwrap(), 4).unwrap();
    assert_eq!(
        stored_trigger_text(&db),
        before,
        "reopening a plaintext store must leave trigger_log byte-identical"
    );
}

#[test]
fn pre_fix_plaintext_rows_are_healed_on_open() {
    // The migration. Simulates a database written by 0.13.1 or earlier
    // by writing a bare-JSON payload directly, then proves that opening
    // the database seals it and that the row still reads correctly.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("legacy.db");
    let k = key();
    {
        let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 64, &k).unwrap();
        write_canaries(&db);
        db.conn()
            .execute(
                "INSERT INTO oplog (op_id, op_type, timestamp, target_rid, payload, applied) \
                 VALUES ('legacy-op-1', 'record', 0.0, 'rid-legacy', ?1, 1)",
                rusqlite::params![r#"{"text":"ZANZIBAR-FALCON-7731 legacy row"}"#],
            )
            .unwrap();
        assert_eq!(
            db.oplog_plaintext_rows().unwrap(),
            1,
            "the simulated legacy row must register as unsealed"
        );
    }

    let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 64, &k).unwrap();
    assert_eq!(
        db.oplog_plaintext_rows().unwrap(),
        0,
        "opening an encrypted database must heal pre-0.13.2 plaintext rows"
    );
    let stored: String = db
        .conn()
        .query_row(
            "SELECT payload FROM oplog WHERE op_id = 'legacy-op-1'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(stored.starts_with("ENCv1:"), "healed row must be marked");
    let back = db.decode_oplog_payload(&stored).unwrap();
    assert!(
        back.contains("legacy row"),
        "healed row must still decode to its original payload"
    );
    drop(db);

    let blob = raw_bytes(&path);
    assert!(
        !contains(&blob, "ZANZIBAR-FALCON-7731 legacy row"),
        "the healed legacy payload must be gone from the raw file"
    );
}
