//! #465: a peer is handed ops in the order they arrived, so one that arrives
//! late is still handed out.

use super::*;
use crate::replication::{
    apply_ops, extract_ops_page, extract_ops_since, get_peer_cursor, get_peer_watermark,
    reset_peer_cursors, set_peer_cursor, set_peer_watermark, OplogEntry,
};
use crate::sync::sync_bidirectional;

fn store(actor: &str) -> YantrikDB {
    YantrikDB::new_with_actor(":memory:", 8, actor).unwrap()
}

fn rec(db: &YantrikDB, text: &str) -> String {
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

fn texts(db: &YantrikDB) -> Vec<String> {
    let conn = db.conn();
    let mut stmt = conn
        .prepare("SELECT text FROM memories ORDER BY text")
        .unwrap();
    let rows = stmt.query_map([], |r| r.get(0)).unwrap();
    rows.map(|r| r.unwrap()).collect()
}

/// Every op that replicates has a place in the arrival order, and nothing
/// else has. The rule is written three times (trigger, upgrade, here).
fn assert_all_numbered(db: &YantrikDB) {
    let wrong: i64 = db
        .conn()
        .query_row(
            "SELECT (SELECT COUNT(*) FROM oplog o WHERE \
                 (o.hlc IS NOT NULL AND o.op_type NOT LIKE 'materialize\\_%' ESCAPE '\\') \
                 != EXISTS (SELECT 1 FROM oplog_seq s \
                            WHERE s.op_id = o.op_id AND s.origin_actor = o.origin_actor)) \
             + (SELECT COUNT(*) FROM oplog_seq WHERE op_id NOT IN (SELECT op_id FROM oplog))",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(wrong, 0);
}

fn all_ops(db: &YantrikDB) -> Vec<OplogEntry> {
    extract_ops_since(&db.conn(), None, None, None, 100_000).unwrap()
}

#[test]
fn a_change_that_reaches_the_hub_late_reaches_the_third_store() {
    let (a, b, c, hub) = (store("a"), store("b"), store("c"), store("hub"));
    rec(&b, "written first, offline");
    std::thread::sleep(std::time::Duration::from_millis(5));
    rec(&a, "written later");
    sync_bidirectional(&a, &hub).unwrap();
    sync_bidirectional(&c, &hub).unwrap();
    sync_bidirectional(&b, &hub).unwrap();
    sync_bidirectional(&c, &hub).unwrap();
    sync_bidirectional(&a, &hub).unwrap();
    for db in [&a, &b, &c, &hub] {
        assert_eq!(texts(db), ["written first, offline", "written later"]);
        assert_all_numbered(db);
        let again = sync_bidirectional(db, &store("new")).unwrap();
        assert_eq!((again.a_pulled, again.b_pulled), (0, 2));
    }
    let again = sync_bidirectional(&c, &hub).unwrap();
    assert_eq!((again.a_pulled, again.b_pulled), (0, 0));
}

/// The calls the Python binding and yantrikdb-server make, unchanged.
#[test]
fn the_old_calls_do_not_skip_a_late_change_either() {
    let pull = |into: &YantrikDB, from: &YantrikDB| {
        let at = get_peer_watermark(&into.conn(), from.actor_id()).unwrap();
        let ops = extract_ops_since(
            &from.conn(),
            at.as_ref().map(|(hlc, _)| hlc.as_slice()),
            at.as_ref().map(|(_, op_id)| op_id.as_str()),
            Some(into.actor_id()),
            1000,
        )
        .unwrap();
        apply_ops(into, &ops).unwrap();
        if let Some(last) = ops.last() {
            set_peer_watermark(&into.conn(), from.actor_id(), &last.hlc, &last.op_id).unwrap();
        }
        ops.len()
    };
    let (a, b, c, hub) = (store("a"), store("b"), store("c"), store("hub"));
    rec(&b, "first");
    std::thread::sleep(std::time::Duration::from_millis(5));
    rec(&a, "second");
    pull(&hub, &a);
    pull(&c, &hub);
    pull(&hub, &b);
    assert_eq!(pull(&c, &hub), 1);
    assert_eq!(texts(&c), ["first", "second"]);
    assert_eq!(pull(&c, &hub), 0);
}

/// No hub is needed: two writers on one store take their HLC before they take
/// the write lock, so the later commit can carry the earlier time.
#[test]
fn a_commit_with_an_earlier_time_is_not_skipped() {
    let db = store("a");
    rec(&db, "one");
    let mut early = all_ops(&db).remove(0);
    let page = extract_ops_page(&db.conn(), None, None, None, 10).unwrap();
    let (_, at) = page.next.unwrap();
    early.op_id = "00000000-early".into();
    early.hlc = vec![0; early.hlc.len()];
    db.conn()
        .execute(
            "INSERT INTO oplog (op_id, op_type, timestamp, target_rid, payload, actor_id, \
                                hlc, origin_actor) \
             VALUES (?1, 'record', 0, 'r', '{}', 'a', ?2, 'a')",
            params![early.op_id, early.hlc],
        )
        .unwrap();
    let page = extract_ops_page(&db.conn(), None, Some(&at), None, 10).unwrap();
    assert_eq!(page.ops.len(), 1);
    assert_eq!(page.ops[0].op_id, "00000000-early");
}

#[test]
fn pages_cover_everything_once() {
    let db = store("a");
    for i in 0..25 {
        rec(&db, &format!("{i:02}"));
    }
    let all: Vec<String> = all_ops(&db).into_iter().map(|o| o.op_id).collect();
    for limit in [1, 7, 25, 100] {
        let (mut got, mut after, mut calls) = (Vec::new(), None::<String>, 0);
        loop {
            let page = extract_ops_page(&db.conn(), None, after.as_deref(), None, limit).unwrap();
            assert!(page.cursor_found && page.ops.len() <= limit);
            got.extend(page.ops.into_iter().map(|o| o.op_id));
            after = page.next.map(|(_, op_id)| op_id).or(after);
            calls += 1;
            if !page.has_more {
                break;
            }
        }
        assert_eq!(got, all, "limit {limit}");
        assert!(calls <= all.len().div_ceil(limit) + 1);
        let page = extract_ops_page(&db.conn(), None, after.as_deref(), None, limit).unwrap();
        assert!(page.ops.is_empty() && page.next.is_none() && !page.has_more);
    }
}

/// The peer's own ops are left out, and not looked at again next time.
#[test]
fn ops_left_out_for_the_peer_move_the_position_too() {
    let (a, b) = (store("a"), store("b"));
    rec(&b, "from b");
    apply_ops(&a, &all_ops(&b)).unwrap();
    let page = extract_ops_page(&a.conn(), None, None, Some("b"), 10).unwrap();
    assert!(page.ops.is_empty() && !page.has_more);
    let last = all_ops(&a).pop().unwrap().op_id;
    assert_eq!(page.next.unwrap().1, last);
}

#[test]
fn a_position_this_store_does_not_know_starts_over() {
    let db = store("a");
    rec(&db, "one");
    let page = extract_ops_page(&db.conn(), None, Some("never seen"), None, 10).unwrap();
    assert!(!page.cursor_found);
    assert_eq!(page.ops.len(), 1);
}

/// A store put back from a backup makes new ops where the lost ones were. A
/// peer that stopped at a lost op must still get them.
#[test]
fn a_restored_store_does_not_hide_its_new_changes() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
    let peer = store("peer");
    {
        let db = YantrikDB::new_with_actor(&path("a.db"), 8, "a").unwrap();
        rec(&db, "kept");
        db.conn()
            .execute("VACUUM INTO ?1", [path("backup.db")])
            .unwrap();
        rec(&db, "lost with the disk");
        sync_bidirectional(&peer, &db).unwrap();
    }
    let db = YantrikDB::new_with_actor(&path("backup.db"), 8, "a").unwrap();
    rec(&db, "made after the restore");
    sync_bidirectional(&peer, &db).unwrap();
    assert_eq!(
        texts(&peer),
        ["kept", "lost with the disk", "made after the restore"]
    );
}

#[test]
fn vacuum_does_not_move_a_position() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.db");
    let db = YantrikDB::new_with_actor(path.to_str().unwrap(), 8, "a").unwrap();
    for text in ["one", "two", "three"] {
        rec(&db, text);
    }
    let first = extract_ops_page(&db.conn(), None, None, None, 2).unwrap();
    db.conn().execute_batch("VACUUM").unwrap();
    rec(&db, "four");
    let rest = extract_ops_page(
        &db.conn(),
        None,
        first.next.as_ref().map(|n| &*n.1),
        None,
        9,
    );
    let rest = rest.unwrap().ops;
    assert_eq!(
        rest.iter()
            .map(|o| o.payload["text"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["three", "four"]
    );
    assert_all_numbered(&db);
}

/// Before v57 a store could have lost ops for good. After the upgrade the next
/// sync brings them in.
#[test]
fn an_upgraded_store_gets_what_it_missed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.db").to_str().unwrap().to_string();
    let hub = store("hub");
    rec(&hub, "missed");
    std::thread::sleep(std::time::Duration::from_millis(5));
    rec(&hub, "received");
    let ops = all_ops(&hub);
    {
        let c = YantrikDB::new_with_actor(&path, 8, "c").unwrap();
        rec(&c, "its own");
        apply_ops(&c, &ops[1..]).unwrap();
        let conn = c.conn();
        set_peer_cursor(&conn, "hub", &ops[1].hlc, &ops[1].op_id).unwrap();
        // As a v56 store has it.
        conn.execute_batch(
            "DROP TRIGGER oplog_seq_assign; DROP TABLE oplog_seq; \
             ALTER TABLE sync_peers DROP COLUMN cursor_kind; \
             UPDATE meta SET value = '56' WHERE key = 'schema_version';",
        )
        .unwrap();
    }
    let c = YantrikDB::new_with_actor(&path, 8, "c").unwrap();
    assert_all_numbered(&c);
    // Numbered as the old protocol handed them out, for peers that hold an
    // old position.
    let mut by_time = all_ops(&c);
    by_time.sort_by(|a, b| (&a.hlc, &a.op_id).cmp(&(&b.hlc, &b.op_id)));
    let ids = |ops: &[OplogEntry]| ops.iter().map(|o| o.op_id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&all_ops(&c)), ids(&by_time));

    sync_bidirectional(&c, &hub).unwrap();
    assert_eq!(texts(&c), ["its own", "missed", "received"]);
    drop(c);
    // Only once: the next open keeps the positions.
    let c = YantrikDB::new_with_actor(&path, 8, "c").unwrap();
    assert!(get_peer_cursor(&c.conn(), "hub").unwrap().is_some());
}

#[test]
fn a_position_from_an_older_peer_is_not_trusted() {
    let db = store("a");
    set_peer_watermark(&db.conn(), "p", &[1; 16], "op-1").unwrap();
    assert_eq!(get_peer_cursor(&db.conn(), "p").unwrap(), None);
    set_peer_cursor(&db.conn(), "p", &[1; 16], "op-2").unwrap();
    assert_eq!(
        get_peer_cursor(&db.conn(), "p").unwrap().as_deref(),
        Some("op-2")
    );
    assert_eq!(
        get_peer_watermark(&db.conn(), "p").unwrap().unwrap().1,
        "op-2"
    );
    set_peer_cursor(&db.conn(), "q", &[1; 16], "op-3").unwrap();
    assert_eq!(reset_peer_cursors(&db.conn(), Some("p")).unwrap(), 1);
    assert_eq!(get_peer_cursor(&db.conn(), "p").unwrap(), None);
    assert_eq!(reset_peer_cursors(&db.conn(), None).unwrap(), 1);
}

#[test]
fn two_copies_of_one_store_are_refused() {
    let (a, copy) = (store("same"), store("same"));
    rec(&a, "one");
    let err = sync_bidirectional(&a, &copy).unwrap_err().to_string();
    assert!(err.contains("actor id"), "{err}");
}

/// On an encrypted store the ops are sealed. Without the key they used to go
/// out empty, and the peer counted them as done.
#[test]
fn encrypted_stores_sync_their_contents() {
    let key = [7u8; 32];
    let a = YantrikDB::new_encrypted(":memory:", 8, &key).unwrap();
    let b = YantrikDB::new_encrypted(":memory:", 8, &key).unwrap();
    let rid = rec(&a, "sealed");
    sync_bidirectional(&a, &b).unwrap();
    assert_eq!(b.get(&rid).unwrap().unwrap().text, "sealed");
    assert!(extract_ops_page(&a.conn(), None, None, None, 10).is_err());
}

/// Writers and a reader at the same time: the reader ends up with every op.
#[test]
fn nothing_is_skipped_while_others_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.db");
    let db = YantrikDB::new_with_actor(path.to_str().unwrap(), 8, "a").unwrap();
    let writing = std::sync::atomic::AtomicUsize::new(4);
    let got = std::thread::scope(|scope| {
        for w in 0..4 {
            let (db, writing) = (&db, &writing);
            scope.spawn(move || {
                for i in 0..50 {
                    db.relate(&format!("w{w}"), &format!("t{i}"), "knows", 1.0)
                        .unwrap();
                }
                writing.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            });
        }
        // A connection of its own, as another process has.
        let conn = rusqlite::Connection::open(&path).unwrap();
        let (mut got, mut after) = (Vec::new(), None::<String>);
        loop {
            let last_round = writing.load(std::sync::atomic::Ordering::SeqCst) == 0;
            let page = extract_ops_page(&conn, None, after.as_deref(), None, 9).unwrap();
            got.extend(page.ops.into_iter().map(|o| o.op_id));
            after = page.next.map(|(_, op_id)| op_id).or(after);
            if last_round && !page.has_more {
                break got;
            }
        }
    });
    let all: Vec<String> = all_ops(&db).into_iter().map(|o| o.op_id).collect();
    assert_eq!(got, all);
    assert!(all.len() >= 200);
}
