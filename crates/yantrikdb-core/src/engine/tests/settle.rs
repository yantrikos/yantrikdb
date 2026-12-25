//! #472: a summary that loses a conflict must not take unrelated memories out
//! of recall with it.

use super::*;
use crate::engine::graph_ops::StatedClaim;
use crate::sync::sync_bidirectional;

const BERLIN: &str = "Alice Moreau lives in Berlin";
const LISBON: &str = "Alice Moreau lives in Lisbon";
const CELLO: &str = "Alice Moreau plays the cello on Sundays";

fn rec(db: &YantrikDB, text: &str, seed: f32) -> String {
    db.record(
        text,
        "semantic",
        0.8,
        0.0,
        604800.0,
        &empty_meta(),
        &vec_seed(seed, 8),
        "default",
        0.8,
        "general",
        "user",
        None,
    )
    .unwrap()
}

fn merge(db: &YantrikDB, sources: &[&String], text: &str) -> String {
    let sources: Vec<String> = sources.iter().map(|s| s.to_string()).collect();
    let out =
        crate::consolidate::consolidate_cluster(db, &sources, text, Some(&vec_seed(5.0, 8)[..]))
            .unwrap();
    out["consolidated_rid"].as_str().unwrap().to_string()
}

fn states(db: &YantrikDB, rid: &str, city: &str) {
    let claim: StatedClaim = serde_json::from_value(serde_json::json!({
        "src": "Alice Moreau", "rel_type": "lives_in", "dst": city,
    }))
    .unwrap();
    let report = db.attach_claims(rid, &[claim]).unwrap();
    assert_eq!(report.accepted.len(), 1, "{report:?}");
}

/// Settle a conflict about where Alice lives, in favour of `winner`.
fn settle_city(db: &YantrikDB, winner: &str, loser: &str) {
    settle(db, winner, loser, Some("Alice Moreau"), Some("lives_in"));
}

fn settle(db: &YantrikDB, winner: &str, loser: &str, entity: Option<&str>, rel: Option<&str>) {
    let kind = if rel.is_some() {
        ConflictType::IdentityFact
    } else {
        ConflictType::Consolidation
    };
    let conflict =
        crate::conflict::create_conflict(db, &kind, winner, loser, entity, rel, "test").unwrap();
    let out = db
        .resolve_conflict(&conflict.conflict_id, "keep_a", None, None, None)
        .unwrap();
    assert!(out.loser_tombstoned);
}

fn status(db: &YantrikDB, rid: &str) -> String {
    let stored = db.get(rid).unwrap().unwrap().consolidation_status;
    // What recall goes by must agree with what is stored.
    let cached = db
        .scoring_cache
        .read()
        .get(rid)
        .map(|row| row.consolidation_status.clone());
    match cached {
        Some(cached) => assert_eq!(cached, stored, "{rid}"),
        None => assert_eq!(stored, "tombstoned", "{rid}"),
    }
    stored
}

#[test]
fn unrelated_memories_come_back_here_and_on_a_peer() {
    let (db, peer) = (
        YantrikDB::new(":memory:", 8).unwrap(),
        YantrikDB::new(":memory:", 8).unwrap(),
    );
    let (berlin, cello) = (rec(&db, BERLIN, 1.0), rec(&db, CELLO, 2.0));
    let summary = merge(&db, &[&berlin, &cello], &format!("{BERLIN} | {CELLO}"));
    states(&db, &summary, "Berlin");
    sync_bidirectional(&db, &peer).unwrap();
    let lisbon = rec(&db, LISBON, 3.0);
    states(&db, &lisbon, "Lisbon");
    settle_city(&db, &lisbon, &summary);
    sync_bidirectional(&db, &peer).unwrap();
    for db in [&db, &peer] {
        assert_eq!(status(db, &summary), "tombstoned");
        assert_eq!(status(db, &berlin), "tombstoned");
        assert_eq!(status(db, &cello), "active");
        assert_eq!(status(db, &lisbon), "active");
        let cello = db.get(&cello).unwrap().unwrap();
        assert!((cello.importance - 0.8).abs() < 1e-9);
        // Settled, not forgotten.
        assert_eq!(db.get(&berlin).unwrap().unwrap().text, BERLIN);
    }
}

#[test]
fn the_same_names_are_not_the_same_claim() {
    let photos = "Alice Moreau keeps the Berlin photos on the NAS";
    for (texts, gone) in [
        // Both name Alice and Berlin, one says that they live there.
        ([BERLIN, photos], vec![0]),
        // Said twice.
        ([BERLIN, "Alice Moreau still lives in Berlin"], vec![0, 1]),
        // In other words, and nothing else it could be.
        (["Berlin is home to Alice Moreau", CELLO], vec![0]),
        // In doubt, both stay.
        (["Berlin is home to Alice Moreau", photos], vec![]),
    ] {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let sources = [rec(&db, texts[0], 1.0), rec(&db, texts[1], 2.0)];
        let summary = merge(&db, &[&sources[0], &sources[1]], &texts.join(" | "));
        states(&db, &summary, "Berlin");
        // The winner may mention the old value.
        let lisbon = rec(&db, "Alice Moreau left Berlin and lives in Lisbon", 3.0);
        states(&db, &lisbon, "Lisbon");
        settle_city(&db, &lisbon, &summary);
        for (i, source) in sources.iter().enumerate() {
            let expected = if gone.contains(&i) {
                "tombstoned"
            } else {
                "active"
            };
            assert_eq!(status(&db, source), expected, "{texts:?} {i}");
        }
    }
}

#[test]
fn a_source_recorded_as_the_origin_of_the_claim_loses() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let origin = rec(&db, "Berlin is where Alice Moreau has a flat", 1.0);
    states(&db, &origin, "Berlin");
    let photos = rec(&db, "Alice Moreau keeps the Berlin photos on the NAS", 2.0);
    let summary = merge(&db, &[&origin, &photos], "Alice Moreau: flat in Berlin");
    let lisbon = rec(&db, LISBON, 3.0);
    states(&db, &lisbon, "Lisbon");
    settle_city(&db, &lisbon, &summary);
    assert_eq!(status(&db, &origin), "tombstoned");
    assert_eq!(status(&db, &photos), "active");
}

#[test]
fn through_a_summary_of_a_summary() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let (berlin, cello) = (rec(&db, BERLIN, 1.0), rec(&db, CELLO, 2.0));
    let inner = merge(&db, &[&berlin, &cello], &format!("{BERLIN} | {CELLO}"));
    let tea = rec(&db, "Alice Moreau drinks green tea", 3.0);
    let outer = merge(&db, &[&inner, &tea], &format!("{BERLIN}, cello, tea"));
    states(&db, &outer, "Berlin");
    let lisbon = rec(&db, LISBON, 4.0);
    states(&db, &lisbon, "Lisbon");
    settle_city(&db, &lisbon, &outer);
    for (rid, expected) in [
        (&outer, "tombstoned"),
        (&inner, "tombstoned"),
        (&berlin, "tombstoned"),
        (&cello, "active"),
        (&tea, "active"),
    ] {
        assert_eq!(status(&db, rid), expected);
    }
}

/// The loser is not a summary but was merged into one before the conflict was
/// settled, here together with the winner. The summary still said both.
#[test]
fn a_summary_of_the_loser_is_undone() {
    for corrected in [None, Some("Alice Moreau has a sister"), Some(BERLIN)] {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let (berlin, lisbon) = (rec(&db, BERLIN, 1.0), rec(&db, LISBON, 2.0));
        states(&db, &berlin, "Berlin");
        states(&db, &lisbon, "Lisbon");
        let summary = merge(&db, &[&berlin, &lisbon], &format!("{BERLIN} | {LISBON}"));
        if let Some(text) = corrected {
            db.correct_with_embedding(
                &summary,
                Some(text),
                &vec_seed(6.0, 8),
                db.search_generation(),
                None,
                None,
                None,
                "test",
            )
            .unwrap();
        }
        settle_city(&db, &lisbon, &berlin);
        assert_eq!(status(&db, &berlin), "tombstoned");
        // What someone wrote into a summary is not in its sources.
        let stays = corrected == Some("Alice Moreau has a sister");
        let expected = if stays {
            ["active", "consolidated"]
        } else {
            ["tombstoned", "active"]
        };
        assert_eq!(
            [status(&db, &summary), status(&db, &lisbon)],
            expected,
            "{corrected:?}"
        );
    }
}

/// Two summaries made at the same time from overlapping memories. The burn-down
/// settles these by itself.
#[test]
fn a_shared_source_stays_behind_the_winner() {
    let setup = || {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = [
            rec(&db, "the desk opens at nine", 1.0),
            rec(&db, "the desk is on the first floor", 2.0),
            rec(&db, "the desk has a bell", 3.0),
        ];
        let loser = merge(&db, &[&rids[0], &rids[1]], "desk: nine, first floor");
        let winner = merge(&db, &[&rids[2]], "desk: first floor, bell");
        // What a second store consolidating at the same time leaves here.
        db.conn()
            .execute(
                "INSERT INTO consolidation_members \
                 (consolidation_rid, source_rid, hlc, actor_id) \
                 SELECT ?1, ?2, hlc, actor_id FROM consolidation_members LIMIT 1",
                [&winner, &rids[1]],
            )
            .unwrap();
        crate::conflict::scan_conflicts(&db).unwrap();
        let report = db.auto_resolve_conflicts(false).unwrap();
        assert_eq!(report.auto_resolved, 1, "{report:?}");
        assert_eq!(status(&db, &loser), "tombstoned");
        assert_eq!(status(&db, &winner), "active");
        assert_eq!(status(&db, &rids[0]), "active", "only the loser had it");
        assert_eq!(status(&db, &rids[1]), "consolidated", "the winner has it");
        // And it does not start over.
        assert!(crate::conflict::scan_conflicts(&db).unwrap().is_empty());
        (db, rids, winner)
    };

    // It comes back when the winner is undone,
    let (db, rids, winner) = setup();
    db.forget(&rids[2]).unwrap();
    assert_eq!(status(&db, &winner), "tombstoned");
    assert_eq!(status(&db, &rids[1]), "active");

    // and is forgotten with it.
    let (db, rids, winner) = setup();
    db.forget(&winner).unwrap();
    for rid in &rids[1..] {
        let m = db.get(rid).unwrap().unwrap();
        assert_eq!(
            (m.consolidation_status, m.text),
            ("tombstoned".into(), String::new())
        );
    }
    assert_eq!(status(&db, &rids[0]), "active");
}

#[test]
fn a_winner_hidden_behind_the_loser_comes_back() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let (a, b) = (
        rec(&db, "the desk opens at nine", 1.0),
        rec(&db, "bell", 2.0),
    );
    let summary = merge(&db, &[&a, &b], "desk: nine, bell");
    settle(&db, &a, &summary, None, None);
    assert_eq!(status(&db, &a), "active");
    assert_eq!(status(&db, &b), "active");
}

/// A store where it has already happened.
#[test]
fn an_upgrade_brings_them_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.db");
    let path = path.to_str().unwrap();
    let (berlin, cello, hidden);
    {
        let db = YantrikDB::new(path, 8).unwrap();
        berlin = rec(&db, BERLIN, 1.0);
        cello = rec(&db, CELLO, 2.0);
        let summary = merge(&db, &[&berlin, &cello], &format!("{BERLIN} | {CELLO}"));
        states(&db, &summary, "Berlin");
        let lisbon = rec(&db, LISBON, 3.0);
        states(&db, &lisbon, "Lisbon");
        let conflict = crate::conflict::create_conflict(
            &db,
            &ConflictType::IdentityFact,
            &lisbon,
            &summary,
            Some("Alice Moreau"),
            Some("lives_in"),
            "test",
        )
        .unwrap();
        db.forget_keep_text(&summary, None).unwrap();
        // Hidden by whoever forgot the summary. That is not ours to undo.
        hidden = rec(&db, "the old door code", 4.0);
        let forgotten = merge(&db, &[&hidden], "door code");
        db.forget_keep_text(&forgotten, None).unwrap();
        db.conn()
            .execute(
                "UPDATE conflicts SET status = 'resolved', strategy = 'keep_a', winner_rid = ?2 \
                 WHERE conflict_id = ?1",
                [&conflict.conflict_id, &lisbon],
            )
            .unwrap();
        db.conn()
            .execute(
                "UPDATE meta SET value = '57' WHERE key = 'schema_version'",
                [],
            )
            .unwrap();
        assert_eq!(status(&db, &cello), "consolidated");
    }
    let db = YantrikDB::new(path, 8).unwrap();
    assert_eq!(status(&db, &cello), "active");
    assert_eq!(status(&db, &berlin), "tombstoned");
    assert_eq!(status(&db, &hidden), "consolidated");
}
