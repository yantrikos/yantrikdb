//! Tests for `YantrikDB::forget_with_reason` — the core half of
//! yantrikdb-hermes-plugin #139: the tombstone reason must survive
//! from the caller into `memories.tombstone_reason`.

use super::*;
use crate::YantrikDbError;

fn record_one(db: &YantrikDB, text: &str) -> String {
    db.record(
        text,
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
    .unwrap()
}

fn tombstone_reason(db: &YantrikDB, rid: &str) -> Option<String> {
    let conn = db.read_conn();
    conn.query_row(
        "SELECT tombstone_reason FROM memories WHERE rid = ?1",
        rusqlite::params![rid],
        |row| row.get(0),
    )
    .unwrap()
}

#[test]
fn forget_with_reason_records_the_reason() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = record_one(&db, "delete me for a reason");
    assert!(db.forget_with_reason(&rid, Some("user_request")).unwrap());
    assert_eq!(tombstone_reason(&db, &rid).as_deref(), Some("user_request"));
    let mem = db.get(&rid).unwrap().unwrap();
    assert_eq!(mem.consolidation_status, "tombstoned");
}

#[test]
fn forget_with_reason_stores_the_reason_trimmed() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = record_one(&db, "padded reason");
    assert!(db
        .forget_with_reason(&rid, Some("  user_request  "))
        .unwrap());
    assert_eq!(tombstone_reason(&db, &rid).as_deref(), Some("user_request"));
}

#[test]
fn plain_forget_leaves_reason_null() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = record_one(&db, "delete me silently");
    assert!(db.forget(&rid).unwrap());
    assert_eq!(tombstone_reason(&db, &rid), None);
}

#[test]
fn forget_with_reason_missing_rid_is_false_not_error() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    assert!(!db
        .forget_with_reason("nonexistent", Some("user_request"))
        .unwrap());
}

#[test]
fn forget_with_reason_rejects_blank_reason() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = record_one(&db, "keep my audit trail honest");
    let err = db.forget_with_reason(&rid, Some("   ")).unwrap_err();
    assert!(matches!(err, YantrikDbError::InvalidInput(_)));
    // The rejected call must not have tombstoned the memory.
    let mem = db.get(&rid).unwrap().unwrap();
    assert_ne!(mem.consolidation_status, "tombstoned");
}

#[test]
fn second_forget_does_not_rewrite_the_first_reason() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = record_one(&db, "first reason wins");
    assert!(db.forget_with_reason(&rid, Some("consolidation")).unwrap());
    assert!(!db.forget_with_reason(&rid, Some("user_request")).unwrap());
    assert_eq!(
        tombstone_reason(&db, &rid).as_deref(),
        Some("consolidation")
    );
}
