//! Replicated ops must leave a store the same whatever order they arrive in.
//!
//! Ops normally arrive in the order they were made. They do not when a peer
//! was offline while others synced through a hub, or when a store fills a gap
//! left by an earlier sync (#465).

use super::*;
use crate::replication::{apply_ops, extract_ops_since, OplogEntry};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

/// Embeds from the text, so two texts have two vectors.
struct TextEmbedder;

impl crate::types::Embedder for TextEmbedder {
    fn embed(
        &self,
        text: &str,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(vec_seed(text.bytes().map(f32::from).sum::<f32>(), 8))
    }
    fn dim(&self) -> usize {
        8
    }
    fn fingerprint(&self) -> Option<String> {
        Some("sha256:text".to_string())
    }
    fn name(&self) -> Option<String> {
        Some("text".to_string())
    }
}

fn store(actor: &str) -> YantrikDB {
    let mut db = YantrikDB::new_with_actor(":memory:", 8, actor).unwrap();
    db.set_embedder(Box::new(TextEmbedder)).unwrap();
    db
}

fn rec(db: &YantrikDB, text: &str) -> String {
    db.record_text(
        text,
        "semantic",
        0.5,
        0.0,
        604800.0,
        &empty_meta(),
        "work",
        0.8,
        "general",
        "user",
        None,
    )
    .unwrap()
}

fn ops(db: &YantrikDB) -> Vec<OplogEntry> {
    extract_ops_since(&db.conn(), None, None, None, 10_000).unwrap()
}

fn of_type(all: &[OplogEntry], op_type: &str) -> Vec<OplogEntry> {
    all.iter()
        .filter(|o| o.op_type == op_type)
        .cloned()
        .collect()
}

fn text_and_status(db: &YantrikDB, rid: &str) -> (String, String) {
    let m = db.get(rid).unwrap().unwrap();
    (m.text, m.consolidation_status)
}

/// Everything the ops decide, as sorted lines. Times are left out: a replica
/// stamps some of them itself.
fn state(db: &YantrikDB) -> Vec<String> {
    let conn = db.conn();
    let mut out = Vec::new();
    for (what, sql) in [
        (
            "memory",
            // Of a forgotten memory only that it is forgotten, and why. Whether
            // its text ever reached this store depends on the order.
            "SELECT CASE WHEN consolidation_status = 'tombstoned' \
                    THEN rid || ' tombstoned ' || COALESCE(tombstone_reason, '-') \
                    ELSE rid || ' ' || consolidation_status || ' ' || type || ' ' \
                         || namespace || ' ' || source || ' ' || text || ' ' || metadata || ' ' \
                         || ROUND(importance, 6) || ' ' || COALESCE(consolidated_into, '-') \
                    END FROM memories",
        ),
        (
            "revision",
            "SELECT rid || ' ' || revision_num || ' ' || prior_text || ' ' || reason \
             FROM record_revisions",
        ),
        (
            "link",
            "SELECT link_id || ' ' || link_type || ' ' || status || ' ' || selection_state \
             FROM record_links",
        ),
        (
            "conflict",
            "SELECT conflict_id || ' ' || status || ' ' || COALESCE(strategy, '-') || ' ' \
                    || COALESCE(winner_rid, '-') FROM conflicts",
        ),
        (
            "trigger",
            "SELECT trigger_id || ' ' || status FROM trigger_log",
        ),
    ] {
        let mut stmt = conn.prepare(sql).unwrap();
        let rows = stmt.query_map([], |r| r.get::<_, String>(0)).unwrap();
        out.extend(rows.map(|r| format!("{what} {}", r.unwrap())));
    }
    drop(conn);
    for (rid, row) in db.scoring_cache.read().iter() {
        out.push(format!(
            "served {rid} {} {} {:.6}",
            row.consolidation_status, row.namespace, row.importance
        ));
    }
    out.sort();
    out
}

#[test]
fn a_forgotten_memory_stays_forgotten_when_its_record_arrives_late() {
    let a = store("a");
    let rid = rec(&a, "the old gate code");
    a.forget_with_reason(&rid, Some("wrong")).unwrap();
    let all = ops(&a);

    let b = store("b");
    apply_ops(&b, &of_type(&all, "forget")).unwrap();
    apply_ops(&b, &of_type(&all, "record")).unwrap();

    let m = b.get(&rid).unwrap().unwrap();
    assert_eq!(
        (
            m.consolidation_status.as_str(),
            m.text.as_str(),
            m.namespace.as_str()
        ),
        ("tombstoned", "", "work")
    );
    assert!(b.scoring_cache.read().get(&rid).is_none(), "still served");
    assert!(
        b.audit_leak_candidates(10)
            .unwrap()
            .candidate_rids
            .is_empty(),
        "the empty row must not be reported as a memory from nowhere"
    );
}

#[test]
fn a_correction_that_arrives_before_its_memory_is_applied() {
    let a = store("a");
    let rid = rec(&a, "the train leaves at nine");
    a.correct(
        &rid,
        Some("the train leaves at ten"),
        None,
        None,
        None,
        "moved",
    )
    .unwrap();
    let all = ops(&a);

    let b = store("b");
    apply_ops(&b, &of_type(&all, "correct")).unwrap();
    apply_ops(&b, &of_type(&all, "record")).unwrap();
    assert_eq!(text_and_status(&b, &rid).0, "the train leaves at ten");
    let history = b.history(&rid).unwrap();
    assert_eq!(history.len(), 1);
    assert_eq!(history[0].prior_text, "the train leaves at nine");
}

/// The one that loses data quietly: the older correction arrives last, and
/// used to replace the newer text.
#[test]
fn an_older_correction_that_arrives_last_does_not_win() {
    let a = store("a");
    let rid = rec(&a, "nine");
    for text in ["ten", "eleven", "twelve"] {
        a.correct(&rid, Some(text), None, None, None, text).unwrap();
    }
    let all = ops(&a);
    let fixes = of_type(&all, "correct");

    let b = store("b");
    apply_ops(&b, &of_type(&all, "record")).unwrap();
    for i in [2, 0, 1] {
        apply_ops(&b, &fixes[i..=i]).unwrap();
    }
    assert_eq!(text_and_status(&b, &rid).0, "twelve");
    let prior: Vec<String> = b
        .history(&rid)
        .unwrap()
        .into_iter()
        .map(|r| r.prior_text)
        .collect();
    assert_eq!(prior, ["nine", "ten", "eleven"]);
    // The vector is the final text's, not the last arrival's.
    let stored: Vec<u8> = b
        .conn()
        .query_row(
            "SELECT embedding FROM memories WHERE rid = ?1",
            [&rid],
            |r| r.get(0),
        )
        .unwrap();
    let expected = crate::types::Embedder::embed(&TextEmbedder, "twelve").unwrap();
    assert_eq!(stored, crate::serde_helpers::serialize_f32(&expected));
}

#[test]
fn a_source_that_arrives_after_its_consolidation_is_consolidated() {
    let a = store("a");
    let sources = [rec(&a, "met Ana on Monday"), rec(&a, "met Ana on Tuesday")];
    let done =
        crate::consolidate::consolidate_cluster(&a, &sources, "met Ana twice", None).unwrap();
    let all = ops(&a);

    let b = store("b");
    apply_ops(&b, &of_type(&all, "consolidate")).unwrap();
    apply_ops(&b, &of_type(&all, "record")).unwrap();
    for rid in &sources {
        assert_eq!(text_and_status(&b, rid).1, "consolidated");
    }

    // And back again, when the consolidation is undone.
    let summary = done["consolidated_rid"].as_str().unwrap();
    crate::consolidate::restore_from_consolidation(&a, summary, false).unwrap();
    let c = store("c");
    let mut backwards = ops(&a);
    backwards.reverse();
    apply_ops(&c, &backwards).unwrap();
    for rid in &sources {
        assert_eq!(text_and_status(&c, rid).1, "active");
        assert!((c.get(rid).unwrap().unwrap().importance - 0.5).abs() < 1e-9);
    }
}

#[test]
fn the_loser_of_a_conflict_does_not_come_back_when_it_arrives_late() {
    let a = store("a");
    let (keep, drop) = (rec(&a, "lives in Pune"), rec(&a, "lives in Delhi"));
    let conflict = crate::conflict::create_conflict(
        &a,
        &ConflictType::IdentityFact,
        &keep,
        &drop,
        None,
        None,
        "two cities",
    )
    .unwrap();
    a.resolve_conflict(&conflict.conflict_id, "keep_a", None, None, None)
        .unwrap();
    // Without the forget op the origin also writes: the resolution alone must
    // be enough, as it is when the loser is already here.
    let mut late: Vec<OplogEntry> = ops(&a)
        .into_iter()
        .filter(|o| o.op_type != "forget")
        .collect();
    late.reverse();
    let b = store("b");
    apply_ops(&b, &late).unwrap();
    assert_eq!(text_and_status(&b, &drop).1, "tombstoned");
    assert_eq!(text_and_status(&b, &keep).1, "active");
    let status: String = b
        .conn()
        .query_row("SELECT status FROM conflicts", [], |r| r.get(0))
        .unwrap();
    assert_eq!(status, "resolved");
}

#[test]
fn a_replica_drops_the_entity_links_of_a_forgotten_memory() {
    let a = store("a");
    let rid = rec(&a, "Alice runs the archive");
    a.relate("Alice", "archive", "runs", 1.0).unwrap();
    let b = store("b");
    apply_ops(&b, &ops(&a)).unwrap();
    let links = |db: &YantrikDB| -> i64 {
        db.conn()
            .query_row(
                "SELECT COUNT(*) FROM memory_entities WHERE memory_rid = ?1",
                [&rid],
                |r| r.get(0),
            )
            .unwrap()
    };
    assert!(links(&b) > 0, "precondition");
    a.forget(&rid).unwrap();
    apply_ops(&b, &of_type(&ops(&a), "forget")).unwrap();
    assert_eq!(links(&b), 0);
}

/// A step that fails after the memory's row was written is finished by the
/// next sync, although the row is no longer new.
#[test]
fn a_late_memory_is_settled_even_if_its_row_was_written_before() {
    let a = store("a");
    let rid = rec(&a, "draft");
    a.correct(&rid, Some("final"), None, None, None, "edit")
        .unwrap();
    let all = ops(&a);
    let b = store("b");
    apply_ops(&b, &all).unwrap();
    // What a crash between the row and the correction leaves behind.
    b.conn()
        .execute_batch(
            "UPDATE memories SET text = 'draft'; DELETE FROM record_revisions; \
             DELETE FROM oplog WHERE op_type = 'record';",
        )
        .unwrap();
    apply_ops(&b, &all).unwrap();
    assert_eq!(text_and_status(&b, &rid).0, "final");
}

/// The ops held here are sealed on an encrypted store, and so is the empty row
/// a forget leaves.
#[test]
fn late_arrivals_settle_on_an_encrypted_store() {
    let a = store("a");
    let (fixed, gone) = (rec(&a, "nine"), rec(&a, "gone"));
    a.correct(&fixed, Some("ten"), None, None, None, "one")
        .unwrap();
    a.correct(&fixed, Some("eleven"), None, None, None, "two")
        .unwrap();
    a.forget(&gone).unwrap();
    let mut backwards = ops(&a);
    backwards.reverse();

    let mut b = YantrikDB::new_encrypted(":memory:", 8, &[7u8; 32]).unwrap();
    b.set_embedder(Box::new(TextEmbedder)).unwrap();
    apply_ops(&b, &backwards).unwrap();
    assert_eq!(
        text_and_status(&b, &fixed),
        ("eleven".into(), "active".into())
    );
    assert_eq!(text_and_status(&b, &gone), ("".into(), "tombstoned".into()));
    assert_eq!(b.memory_plaintext_rows().unwrap(), 0);
}

/// One history with every kind of op that builds on another, on two origins.
fn history() -> Vec<OplogEntry> {
    let a = store("a");
    let m: Vec<String> = (0..8).map(|i| rec(&a, &format!("memory {i}"))).collect();

    a.correct(&m[0], Some("memory 0, fixed"), None, None, None, "one")
        .unwrap();
    a.correct(
        &m[0],
        None,
        Some(&serde_json::json!({"k": 1})),
        Some(0.7),
        None,
        "two",
    )
    .unwrap();

    let first = crate::consolidate::consolidate_cluster(&a, &m[1..3], "one and two", None).unwrap();
    let first = first["consolidated_rid"].as_str().unwrap().to_string();
    crate::consolidate::restore_from_consolidation(&a, &first, false).unwrap();
    let second = crate::consolidate::consolidate_cluster(
        &a,
        &[m[1].clone(), m[3].clone()],
        "one and three",
        None,
    )
    .unwrap();
    let second = second["consolidated_rid"].as_str().unwrap().to_string();
    a.correct(
        &second,
        Some("one and three, fixed"),
        None,
        None,
        None,
        "sum",
    )
    .unwrap();
    a.forget(&first).unwrap();

    let supports = RecordLink {
        target_rid: m[5].clone(),
        link_type: LinkType::Supports,
    };
    a.link(&m[4], &supports).unwrap();
    a.unlink(&m[4], &m[5], &LinkType::Supports).unwrap();
    a.link(&m[4], &supports).unwrap();
    let questions = RecordLink {
        target_rid: m[7].clone(),
        link_type: LinkType::Questions,
    };
    a.link(&m[4], &questions).unwrap();
    a.unlink(&m[4], &m[7], &LinkType::Questions).unwrap();

    let conflict = crate::conflict::create_conflict(
        &a,
        &ConflictType::Preference,
        &m[4],
        &m[6],
        None,
        None,
        "which",
    )
    .unwrap();
    a.resolve_conflict(&conflict.conflict_id, "keep_a", None, None, None)
        .unwrap();

    // A summary that loses: one source goes with it, one comes back (#472).
    let said = [
        rec(&a, "Alice Moreau lives in Berlin"),
        rec(&a, "Alice Moreau plays the cello"),
        rec(&a, "Alice Moreau lives in Lisbon"),
    ];
    let lives = |rid: &str, city: &str| {
        let claim = serde_json::json!({
            "src": "Alice Moreau", "rel_type": "lives_in", "dst": city,
        });
        a.attach_claims(rid, &[serde_json::from_value(claim).unwrap()])
            .unwrap();
    };
    let lost = crate::consolidate::consolidate_cluster(
        &a,
        &said[..2],
        "Alice Moreau lives in Berlin and plays the cello",
        None,
    )
    .unwrap();
    let lost = lost["consolidated_rid"].as_str().unwrap();
    lives(lost, "Berlin");
    lives(&said[2], "Lisbon");
    let conflict = crate::conflict::create_conflict(
        &a,
        &ConflictType::IdentityFact,
        &said[2],
        lost,
        Some("Alice Moreau"),
        Some("lives_in"),
        "city",
    )
    .unwrap();
    a.resolve_conflict(&conflict.conflict_id, "keep_a", None, None, None)
        .unwrap();
    for (rid, status) in said.iter().zip(["tombstoned", "active", "active"]) {
        assert_eq!(text_and_status(&a, rid).1, status);
    }

    let fire = |rids: &[String]| {
        let trigger = Trigger {
            trigger_type: "decay_review".into(),
            reason: "old".into(),
            urgency: 0.5,
            source_rids: rids.to_vec(),
            suggested_action: "ask".into(),
            context: Default::default(),
        };
        crate::triggers::persist_trigger(&a, &trigger, 1_000.0)
            .unwrap()
            .unwrap()
    };
    let done = fire(&m[0..1]);
    assert!(a.deliver_trigger(&done).unwrap());
    assert!(a.acknowledge_trigger(&done).unwrap());
    assert!(a.act_on_trigger(&done).unwrap());
    fire(&m[5..6]);

    // A second machine picks it up, corrects the same memory and forgets one.
    let b = store("b");
    apply_ops(&b, &ops(&a)).unwrap();
    b.correct(
        &m[0],
        Some("memory 0, fixed by b"),
        None,
        None,
        None,
        "three",
    )
    .unwrap();
    b.forget_with_reason(&m[5], Some("done")).unwrap();
    ops(&b)
}

#[test]
fn every_arrival_order_ends_in_the_same_state() {
    let all = history();
    for needed in [
        "record",
        "correct",
        "consolidate",
        "consolidation_restore",
        "forget",
        "link",
        "unlink",
        "conflict_detect",
        "conflict_resolve",
        "trigger_fire",
        "trigger_act",
    ] {
        assert!(!of_type(&all, needed).is_empty(), "no {needed} op");
    }
    let in_order = store("in-order");
    apply_ops(&in_order, &all).unwrap();
    let expected = state(&in_order);

    let mut rng = StdRng::seed_from_u64(465);
    for round in 0..300 {
        let mut shuffled = all.clone();
        match round {
            0 => shuffled.reverse(),
            _ => shuffled.shuffle(&mut rng),
        }
        let db = store("shuffled");
        // In several syncs, not one.
        for batch in shuffled.chunks(7) {
            apply_ops(&db, batch).unwrap();
        }
        let got = state(&db);
        if got != expected {
            let order: Vec<&str> = shuffled.iter().map(|o| o.op_type.as_str()).collect();
            let missing: Vec<_> = expected.iter().filter(|l| !got.contains(l)).collect();
            let extra: Vec<_> = got.iter().filter(|l| !expected.contains(l)).collect();
            panic!("round {round}\nmissing {missing:#?}\nextra {extra:#?}\norder {order:?}");
        }
        // And nothing changes when it all arrives again.
        assert_eq!(apply_ops(&db, &shuffled).unwrap().ops_applied, 0);
    }
}
