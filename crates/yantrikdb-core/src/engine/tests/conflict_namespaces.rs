//! A conflict stays inside one namespace (#483).
//!
//! The edge scan grouped facts by subject and relation alone, so the facts of
//! two namespaces became one conflict. Settling it deleted a memory in one
//! namespace because of what the other says.
use super::*;
use crate::error::YantrikDbError;
use crate::types::ConflictType;

/// Record "Alice <relation> <object>" in `namespace`, with that as its claim.
fn fact(db: &YantrikDB, namespace: &str, relation: &str, object: &str) -> String {
    let rid = db
        .record(
            &format!("Alice {relation} {object}."),
            "episodic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec_seed(object.len() as f32, 8),
            namespace,
            0.5,
            "general",
            "user",
            None,
        )
        .unwrap();
    let claim = serde_json::json!({"src": "Alice", "rel_type": relation, "dst": object});
    let report = db
        .attach_claims(&rid, &[serde_json::from_value(claim).unwrap()])
        .unwrap();
    assert_eq!(
        report.accepted.len(),
        1,
        "precondition: the claim is stored"
    );
    rid
}

fn open(db: &YantrikDB) -> Vec<crate::types::Conflict> {
    db.get_conflicts(Some("open"), None, None, None, None, 50)
        .unwrap()
}

fn status(db: &YantrikDB, rid: &str) -> String {
    db.conn()
        .query_row(
            "SELECT consolidation_status FROM memories WHERE rid = ?1",
            [rid],
            |row| row.get(0),
        )
        .unwrap()
}

/// A row as versions before 0.15.1 recorded it, across namespaces too. The
/// maintenance cycle settles this type by itself.
fn insert_old_conflict(db: &YantrikDB, a: &str, b: &str) {
    db.conn()
        .execute(
            "INSERT INTO conflicts (conflict_id, conflict_type, priority, status, memory_a,              memory_b, detected_at, detected_by, detection_reason, hlc, origin_actor)              VALUES ('old', 'minor', 'low', 'open', ?1, ?2, 1.0, 'peer', 'x', zeroblob(16), ?3)",
            [a, b, db.actor_id()],
        )
        .unwrap();
}

fn forget_old_conflict(db: &YantrikDB) {
    db.conn()
        .execute("DELETE FROM conflicts WHERE conflict_id = 'old'", [])
        .unwrap();
}

fn pair(c: &crate::types::Conflict) -> [&str; 2] {
    let mut pair = [c.memory_a.as_str(), c.memory_b.as_str()];
    pair.sort();
    pair
}

#[test]
fn facts_of_two_namespaces_are_no_conflict() {
    for (relation, one, two) in [
        ("works_at", "Initech", "Globex"),
        ("prefers", "tea", "coffee"),
    ] {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        fact(&db, "ns-a", relation, one);
        fact(&db, "ns-b", relation, two);
        assert!(crate::scan_conflicts(&db).unwrap().is_empty(), "{relation}");

        let control = YantrikDB::new(":memory:", 8).unwrap();
        fact(&control, "ns-a", relation, one);
        fact(&control, "ns-a", relation, two);
        assert_eq!(
            crate::scan_conflicts(&control).unwrap().len(),
            1,
            "control, one namespace: {relation}"
        );
    }
}

/// Both namespaces state the same fact, and one of them contradicts it. The
/// conflict must name that namespace's own memories, not its neighbour's.
#[test]
fn a_conflict_names_the_memories_of_its_own_namespace() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let initech = fact(&db, "ns-a", "works_at", "Initech");
    let globex = fact(&db, "ns-a", "works_at", "Globex");
    fact(&db, "ns-b", "works_at", "Initech");

    let found = crate::scan_conflicts(&db).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(pair(&found[0]), [&initech, &globex]);
}

/// `relate()` has no namespace, its edges are in "default". The same fact
/// stated in ns-b must still be traced to ns-b's own memory.
#[test]
fn an_edge_of_default_does_not_stand_in_for_a_stated_fact() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    db.relate("Alice", "Initech", "works_at", 1.0).unwrap();
    let initech = fact(&db, "ns-b", "works_at", "Initech");
    let globex = fact(&db, "ns-b", "works_at", "Globex");

    let found = crate::scan_conflicts(&db).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(pair(&found[0]), [&initech, &globex]);
}

/// A `relate()` that arrives from a peer is compared with "default" only. The
/// old edge below is gone from there, and ns-b stating the same is no reason
/// to bring it back.
#[test]
fn an_arriving_edge_is_compared_with_its_own_namespace() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let old = db.relate("Alice", "Initech", "works_at", 1.0).unwrap();
    fact(&db, "ns-b", "works_at", "Initech");
    let new = db.relate("Alice", "Globex", "works_at", 1.0).unwrap();
    let detect =
        || crate::detect_edge_conflicts(&db, "Alice", "Globex", "works_at", Some(&new)).unwrap();
    db.conn()
        .execute(
            "UPDATE claims SET tombstoned = 1 WHERE claim_id = ?1",
            [&old],
        )
        .unwrap();
    assert!(detect().is_empty());

    db.conn()
        .execute(
            "UPDATE claims SET tombstoned = 0 WHERE claim_id = ?1",
            [&old],
        )
        .unwrap();
    assert_eq!(detect().len(), 1, "control: the old edge is there");
}

/// The claim scan covers the relations the edge scan does not, such as `runs`.
/// It paired the claims of one namespace and then took the memory of another.
#[test]
fn the_claim_scan_names_the_memories_of_its_own_namespace() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let initech = fact(&db, "ns-b", "runs", "Initech");
    let globex = fact(&db, "ns-b", "runs", "Globex");
    // Both neighbours sort before ns-b, so a lookup without the namespace
    // finds theirs first.
    fact(&db, "ns-a1", "runs", "Initech");
    fact(&db, "ns-a2", "runs", "Globex");
    let found = crate::scan_claim_conflicts(&db, 50).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(pair(&found[0]), [&initech, &globex]);

    // One side without a memory: the other one is still of "default".
    let db = YantrikDB::new(":memory:", 8).unwrap();
    fact(&db, "ns-a", "runs", "Globex");
    db.relate("Alice", "Initech", "runs", 1.0).unwrap();
    let own = fact(&db, "default", "runs", "Globex");
    let found = crate::scan_claim_conflicts(&db, 50).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(pair(&found[0]), [&own, "claim:Alice:runs:Initech"]);
}

#[test]
fn the_claim_scan_ends_no_fact_of_another_namespace() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let ends = |rid: &str| -> Option<f64> {
        db.conn()
            .query_row(
                "SELECT valid_to FROM claims WHERE source_memory_rid = ?1",
                [rid],
                |row| row.get(0),
            )
            .unwrap()
    };
    let window = |rid: &str, from: f64, to: Option<f64>| {
        db.conn()
            .execute(
                "UPDATE claims SET valid_from = ?2, valid_to = ?3 WHERE source_memory_rid = ?1",
                rusqlite::params![rid, from, to],
            )
            .unwrap();
    };
    window(&fact(&db, "ns-a", "runs", "Initech"), 100.0, Some(200.0));
    window(&fact(&db, "ns-a", "runs", "Globex"), 300.0, None);
    let other = fact(&db, "ns-b", "runs", "Initech");
    window(&other, 100.0, None);

    crate::scan_claim_conflicts(&db, 50).unwrap();
    assert_eq!(ends(&other), None);
}

#[test]
fn maintenance_deletes_nothing_across_namespaces() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let tea = fact(&db, "ns-a", "prefers", "tea");
    let coffee = fact(&db, "ns-b", "prefers", "coffee");
    insert_old_conflict(&db, &tea, &coffee);

    let preview = db.auto_resolve_conflicts(true).unwrap();
    assert_eq!((preview.open_before, preview.auto_resolved), (0, 0));
    assert_eq!(open(&db).len(), 1, "a dry run changes nothing");

    // On its own, without the scan that the maintenance cycle runs first.
    let report = db.auto_resolve_conflicts(false).unwrap();
    assert_eq!((report.open_before, report.auto_resolved), (0, 0));
    assert!(report.errors.is_empty());
    assert!(open(&db).is_empty(), "the old conflict is dismissed");
    assert_eq!(status(&db, &tea), "active");
    assert_eq!(status(&db, &coffee), "active");

    // Control: inside one namespace the newer memory still wins.
    let control = YantrikDB::new(":memory:", 8).unwrap();
    let older = fact(&control, "ns-a", "prefers", "tea");
    let newer = fact(&control, "ns-a", "prefers", "coffee");
    insert_old_conflict(&control, &older, &newer);
    assert_eq!(
        control.auto_resolve_conflicts(false).unwrap().auto_resolved,
        1
    );
    assert_eq!(status(&control, &older), "tombstoned");
}

#[test]
fn an_old_conflict_across_namespaces_cannot_delete_a_memory() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let tea = fact(&db, "ns-a", "prefers", "tea");
    let coffee = fact(&db, "ns-b", "prefers", "coffee");
    insert_old_conflict(&db, &tea, &coffee);

    for strategy in ["keep_a", "keep_b", "merge"] {
        let refused = db.resolve_conflict("old", strategy, None, Some("text"), None);
        assert!(
            matches!(refused, Err(YantrikDbError::InvalidInput(_))),
            "{strategy}"
        );
    }
    assert_eq!(status(&db, &tea), "active");
    assert_eq!(status(&db, &coffee), "active");
    db.resolve_conflict("old", "keep_both", None, None, None)
        .unwrap();
    assert!(open(&db).is_empty());
}

#[test]
fn a_scan_dismisses_old_conflicts_across_namespaces_only() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let tea = fact(&db, "ns-a", "prefers", "tea");
    let coffee = fact(&db, "ns-b", "prefers", "coffee");
    fact(&db, "ns-c", "prefers", "milk");
    fact(&db, "ns-c", "prefers", "water");
    insert_old_conflict(&db, &tea, &coffee);

    crate::scan_conflicts(&db).unwrap();
    assert_eq!(db.get_conflict("old").unwrap().unwrap().status, "dismissed");
    assert_eq!(open(&db).len(), 1, "ns-c keeps its own conflict");
}

#[test]
fn a_conflict_across_namespaces_cannot_be_created() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let tea = fact(&db, "ns-a", "prefers", "tea");
    let coffee = fact(&db, "ns-b", "prefers", "coffee");
    let refused = crate::create_conflict(
        &db,
        &ConflictType::Preference,
        &tea,
        &coffee,
        None,
        None,
        "x",
    );
    assert!(matches!(refused, Err(YantrikDbError::InvalidInput(_))));
    assert!(open(&db).is_empty());
}

/// One side can be a `relate()` edge (also one whose id a repeated call
/// replaced) or the text of a claim without a memory. Both are of "default".
#[test]
fn an_edge_against_a_memory_of_another_namespace_cannot_delete_it() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let replaced = db.relate("Alice", "tea", "prefers", 1.0).unwrap();
    let edge = db.relate("Alice", "tea", "prefers", 1.0).unwrap();
    // A third namespace states it too, which changes nothing for "default".
    fact(&db, "ns-a", "prefers", "tea");
    let coffee = fact(&db, "ns-b", "prefers", "coffee");
    let water = fact(&db, "default", "prefers", "water");
    for side in [replaced.as_str(), &edge, "claim:Alice:prefers:tea"] {
        for (a, b, strategy) in [(side, &*coffee, "keep_a"), (&*coffee, side, "keep_b")] {
            insert_old_conflict(&db, a, b);
            let refused = db.resolve_conflict("old", strategy, None, None, None);
            assert!(
                matches!(refused, Err(YantrikDbError::InvalidInput(_))),
                "{side} {strategy}"
            );
            crate::scan_conflicts(&db).unwrap();
            let left = db.get_conflict("old").unwrap().unwrap().status;
            assert_eq!(left, "dismissed", "{side} {strategy}");
            forget_old_conflict(&db);
        }
        // Control: against a memory of "default" it stays open.
        insert_old_conflict(&db, side, &water);
        crate::scan_conflicts(&db).unwrap();
        let left = db.get_conflict("old").unwrap().unwrap().status;
        assert_eq!(left, "open", "{side}");
        forget_old_conflict(&db);
    }
    assert_eq!(status(&db, &coffee), "active");
}

#[test]
fn a_winner_of_another_namespace_is_refused() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let foreign = fact(&db, "ns-a", "prefers", "tea");
    let milk = fact(&db, "ns-c", "prefers", "milk");
    let water = fact(&db, "ns-c", "prefers", "water");
    insert_old_conflict(&db, &milk, &water);
    let refused = db.resolve_conflict("old", "keep_a", Some(&foreign), None, None);
    assert!(matches!(refused, Err(YantrikDbError::InvalidInput(_))));
    assert_eq!(status(&db, &milk), "active");
    assert_eq!(status(&db, &water), "active");

    // ns-a states the text on one side as well, so only the other side tells.
    db.relate("Alice", "tea", "prefers", 1.0).unwrap();
    let own = fact(&db, "default", "prefers", "juice");
    let text = "claim:Alice:prefers:tea";
    for (a, b, strategy) in [(text, &*own, "keep_b"), (&*own, text, "keep_a")] {
        forget_old_conflict(&db);
        insert_old_conflict(&db, a, b);
        let refused = db.resolve_conflict("old", strategy, Some(&foreign), None, None);
        assert!(
            matches!(refused, Err(YantrikDbError::InvalidInput(_))),
            "{strategy}"
        );
    }
    assert_eq!(status(&db, &own), "active");
}

/// Subjects and objects can contain ':' like the text that joins them.
#[test]
fn a_claim_text_with_colons_is_read_correctly() {
    for (subject, object) in [
        ("ct:128", "Initech"),
        ("a:b:c", "x:y"),
        ("Ö", "http://h:1/p"),
    ] {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        db.relate(subject, object, "runs", 1.0).unwrap();
        let text = format!("claim:{subject}:runs:{object}");
        for (namespace, want) in [("default", "open"), ("ns-b", "dismissed")] {
            insert_old_conflict(&db, &text, &fact(&db, namespace, "runs", "Globex"));
            crate::scan_conflicts(&db).unwrap();
            let got = db.get_conflict("old").unwrap().unwrap().status;
            assert_eq!(got, want, "{text} {namespace}");
            forget_old_conflict(&db);
        }
    }
}

/// Claims do not sync. A peer that knows the text only from a namespace of its
/// own must not dismiss the conflict, which would also reach the other store.
#[test]
fn a_peer_does_not_judge_a_claim_it_cannot_see() {
    let a = YantrikDB::new_with_actor(":memory:", 8, "A").unwrap();
    let b = YantrikDB::new_with_actor(":memory:", 8, "B").unwrap();
    a.ingest_claim(
        "Alice", "runs", "Initech", "ns-b", 1, "asserted", None, None, "importer", None, "medium",
        None, None, None, 1.0,
    )
    .unwrap();
    fact(&a, "ns-b", "runs", "Globex");
    let found = crate::scan_claim_conflicts(&a, 50).unwrap();
    assert_eq!(found.len(), 1);
    fact(&b, "ns-c", "runs", "Initech");

    for _ in 0..2 {
        crate::distributed::sync::sync_bidirectional(&a, &b).unwrap();
        crate::scan_conflicts(&b).unwrap();
    }
    for db in [&a, &b] {
        let conflict = db.get_conflict(&found[0].conflict_id).unwrap().unwrap();
        assert_eq!(conflict.status, "open");
    }
}

/// Two peers settle down: one dismissal, one op, and nothing more after it.
#[test]
fn a_dismissal_reaches_the_peer_once() {
    let a = YantrikDB::new(":memory:", 8).unwrap();
    let b = YantrikDB::new(":memory:", 8).unwrap();
    let tea = fact(&a, "ns-a", "prefers", "tea");
    let coffee = fact(&a, "ns-b", "prefers", "coffee");
    crate::distributed::sync::sync_bidirectional(&a, &b).unwrap();
    insert_old_conflict(&a, &tea, &coffee);
    insert_old_conflict(&b, &tea, &coffee);
    let ops = |db: &YantrikDB| -> i64 {
        db.conn()
            .query_row("SELECT COUNT(*) FROM oplog", [], |row| row.get(0))
            .unwrap()
    };
    let before = ops(&a);
    crate::scan_conflicts(&a).unwrap();
    a.dismiss_conflict("old", None).unwrap();
    assert_eq!(ops(&a), before + 1, "a second dismissal writes nothing");
    let round = || {
        crate::distributed::sync::sync_bidirectional(&a, &b).unwrap();
        crate::scan_conflicts(&a).unwrap();
        crate::scan_conflicts(&b).unwrap();
        (ops(&a), ops(&b))
    };
    let settled = round();
    assert_eq!(b.get_conflict("old").unwrap().unwrap().status, "dismissed");
    assert_eq!(settled.0, before + 1);
    assert_eq!(
        (round(), round()),
        (settled, settled),
        "nothing more to say"
    );
}
