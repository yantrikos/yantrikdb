//! Merging similar memories happens only when the caller asks for it.

use super::*;
use crate::tick::{TickConfig, TickState};
use crate::MaintenanceCycleConfig;

/// Twelve near-identical memories: enough, and similar enough, for every
/// path below to merge once it is told to.
fn store() -> YantrikDB {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for i in 0..12 {
        db.record(
            &format!("Alice met Bob at the harbour, visit {i}"),
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &vec_seed(1.0 + (i % 3) as f32 * 0.001, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }
    db
}

fn merged(db: &YantrikDB) -> i64 {
    db.stats(None).unwrap().consolidated_memories
}

/// Run the tick whose number is a multiple of the consolidation interval.
fn due_tick(db: &YantrikDB) -> bool {
    let mut state = TickState::new();
    state.tick_count = TickConfig::default().consolidation_interval;
    db.save_tick_state(&state).unwrap();
    db.cognitive_tick().unwrap().consolidation_ran
}

#[test]
fn nothing_merges_by_default() {
    let db = store();

    assert_eq!(
        db.think(&ThinkConfig::default())
            .unwrap()
            .consolidation_count,
        0
    );
    let cycle = db
        .run_maintenance_cycle(&MaintenanceCycleConfig::default())
        .unwrap();
    assert_eq!(cycle.think_consolidations, Some(0));
    assert!(!due_tick(&db));

    assert_eq!(merged(&db), 0);
    assert_eq!(db.stats(None).unwrap().active_memories, 12);
}

#[test]
fn think_merges_when_asked() {
    let db = store();
    let report = db
        .think(&ThinkConfig {
            run_consolidation: true,
            ..ThinkConfig::default()
        })
        .unwrap();
    assert!(report.consolidation_count > 0);
    assert!(merged(&db) > 0);
}

#[test]
fn the_maintenance_cycle_merges_when_asked() {
    let db = store();
    let report = db
        .run_maintenance_cycle(&MaintenanceCycleConfig {
            run_consolidation: true,
            ..Default::default()
        })
        .unwrap();
    assert!(report.think_consolidations.unwrap() > 0);
    assert!(merged(&db) > 0);
}

#[test]
fn a_tick_merges_when_asked() {
    let db = store();
    db.save_tick_config(&TickConfig {
        run_consolidation: true,
        ..Default::default()
    })
    .unwrap();
    // The tick skips the pass when its time budget is spent, which a busy
    // machine can do to one tick but not to twenty.
    assert!((0..20).any(|_| due_tick(&db)));
    assert!(merged(&db) > 0);
}

/// A tick config saved by an earlier version has no such field.
#[test]
fn a_saved_tick_config_without_the_field_loads_as_off() {
    let mut old = serde_json::to_value(TickConfig::default()).unwrap();
    old.as_object_mut().unwrap().remove("run_consolidation");
    let config: TickConfig = serde_json::from_value(old).unwrap();
    assert!(!config.run_consolidation);
    assert_eq!(config.consolidation_interval, 1000);
}

/// With merging off nothing would ever clear the trigger.
#[test]
fn the_ready_trigger_needs_merging_to_be_on() {
    let ready = |on: bool| {
        store()
            .think(&ThinkConfig {
                run_consolidation: on,
                max_triggers: 100,
                ..ThinkConfig::default()
            })
            .unwrap()
            .triggers
            .iter()
            .any(|t| t.trigger_type == "consolidation_ready")
    };
    assert!(!ready(false));
    assert!(ready(true));
}

/// Undoing a merge and then forgetting the leftover summary must erase the
/// summary only. Forgetting it before the undo takes the members with it.
#[test]
fn forgetting_the_summary_of_an_undone_merge_keeps_the_members() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let mut members: Vec<String> = Vec::new();
    for text in ["the first note", "the second note"] {
        let rid = db
            .record(
                text,
                "semantic",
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
            .unwrap();
        members.push(rid);
    }
    let out = crate::consolidate::consolidate_cluster(
        &db,
        &members,
        "both notes together",
        Some(&vec_seed(2.0, 8)[..]),
    )
    .unwrap();
    let summary = out["consolidated_rid"].as_str().unwrap();

    crate::consolidate::restore_from_consolidation(&db, summary, false).unwrap();
    assert!(db.forget(summary).unwrap());

    for (rid, text) in members.iter().zip(["the first note", "the second note"]) {
        let memory = db.get(rid).unwrap().unwrap();
        assert_eq!(memory.text, text);
        assert_eq!(memory.consolidation_status, "active");
    }
    assert_eq!(merged(&db), 0);
}
