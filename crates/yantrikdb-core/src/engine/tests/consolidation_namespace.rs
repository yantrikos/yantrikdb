//! Namespace scoping for `think()` consolidation and `consolidate_in()` (#462).

use rusqlite::OptionalExtension;

use super::*;

fn record_in_ns(db: &YantrikDB, text: &str, namespace: &str, emb: &[f32], created_at: Option<f64>) {
    db.record_with_idempotency(
        text,
        "episodic",
        0.6,
        0.0,
        604800.0,
        &empty_meta(),
        emb,
        namespace,
        0.8,
        "general",
        "user",
        None,
        None,
        created_at,
    )
    .unwrap();
}

fn scoped_think_config(ns: Option<&str>) -> ThinkConfig {
    ThinkConfig {
        run_consolidation: true,
        run_conflict_scan: false,
        run_pattern_mining: false,
        run_personality: false,
        consolidation_sim_threshold: 0.9,
        consolidation_time_window_days: 3650.0,
        consolidation_min_cluster: 2,
        consolidation_limit: 100,
        consolidation_require_entity_overlap: false,
        consolidation_namespace: ns.map(str::to_owned),
        min_active_memories: 1,
        max_triggers: 100,
        ..ThinkConfig::default()
    }
}

fn meta_value(db: &YantrikDB, key: &str) -> Option<String> {
    db.conn()
        .query_row("SELECT value FROM meta WHERE key = ?1", [key], |row| {
            row.get::<_, String>(0)
        })
        .optional()
        .unwrap()
}

fn seed_two_tenants() -> YantrikDB {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let emb_a = vec_seed(1.0, 8);
    let emb_b = vec_seed(2.0, 8);
    for i in 0..3 {
        record_in_ns(&db, &format!("tenant a note {i}"), "tenant:a", &emb_a, None);
        record_in_ns(&db, &format!("tenant b note {i}"), "tenant:b", &emb_b, None);
    }
    db
}

#[test]
fn scoped_pass_merges_only_its_own_namespace_with_none_control() {
    // Scoped via think(): only tenant:a consolidates; tenant:b stays untouched.
    let db = seed_two_tenants();
    let res = db.think(&scoped_think_config(Some("tenant:a"))).unwrap();
    assert_eq!(res.consolidation_count, 1);

    let stats_a = db.stats(Some("tenant:a")).unwrap();
    let stats_b = db.stats(Some("tenant:b")).unwrap();
    assert_eq!(stats_a.consolidated_memories, 3);
    assert_eq!(
        stats_a.active_memories, 1,
        "one synthesis active in tenant:a"
    );
    assert_eq!(
        stats_b.consolidated_memories, 0,
        "foreign namespace must not be consolidated"
    );
    assert_eq!(stats_b.active_memories, 3);

    // Direct consolidate_in(): same isolation guarantee.
    let direct = seed_two_tenants();
    let out = crate::consolidate_in(&direct, Some("tenant:a"), 0.9, 3650.0, 2, 100, false, false)
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(
        direct
            .stats(Some("tenant:a"))
            .unwrap()
            .consolidated_memories,
        3
    );
    assert_eq!(
        direct
            .stats(Some("tenant:b"))
            .unwrap()
            .consolidated_memories,
        0
    );

    // Positive control (`None`): store-wide pass merges both namespaces.
    let control = seed_two_tenants();
    let ctrl_res = control.think(&scoped_think_config(None)).unwrap();
    assert_eq!(ctrl_res.consolidation_count, 2);
    assert_eq!(
        control
            .stats(Some("tenant:a"))
            .unwrap()
            .consolidated_memories,
        3
    );
    assert_eq!(
        control
            .stats(Some("tenant:b"))
            .unwrap()
            .consolidated_memories,
        3
    );
}

#[test]
fn scoped_and_store_wide_cursors_do_not_move_each_other_and_small_namespace_wraps() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let base = 1_700_000_000.0;
    let emb_big = vec_seed(1.0, 8);
    let emb_other = vec_seed(2.0, 8);
    let emb_small = vec_seed(3.0, 8);
    let emb_default = vec_seed(4.0, 8);

    // `big`: 100 rows spaced 10 days apart (> 7-day window, so page 1 finds 0
    // clusters) followed by 2 identical rows at the same timestamp (found on
    // page 2).
    for i in 0..100 {
        record_in_ns(
            &db,
            &format!("big spaced entry {i}"),
            "big",
            &emb_big,
            Some(base + (i as f64) * 10.0 * 86_400.0),
        );
    }
    let tail_ts = base + 101.0 * 10.0 * 86_400.0;
    record_in_ns(&db, "big tail pair one", "big", &emb_big, Some(tail_ts));
    record_in_ns(&db, "big tail pair two", "big", &emb_big, Some(tail_ts));

    // `other`: 110 spaced rows so the store-wide cursor has multiple pages.
    for i in 0..110 {
        record_in_ns(
            &db,
            &format!("other spaced entry {i}"),
            "other",
            &emb_other,
            Some(base + (i as f64) * 10.0 * 86_400.0),
        );
    }

    // `small` and `default`: 2 identical rows each (well under the 100-row page).
    record_in_ns(&db, "small pair one", "small", &emb_small, Some(base));
    record_in_ns(&db, "small pair two", "small", &emb_small, Some(base));
    record_in_ns(&db, "default pair one", "default", &emb_default, Some(base));
    record_in_ns(&db, "default pair two", "default", &emb_default, Some(base));

    // 1. Store-wide pass moves only the bare cursor to 100.
    let _ = crate::consolidate(&db, 0.9, 7.0, 2, 1, false, false).unwrap();
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset").as_deref(),
        Some("100")
    );
    assert_eq!(meta_value(&db, "consolidation_scan_offset:big"), None);
    assert_eq!(meta_value(&db, "consolidation_scan_offset:small"), None);
    assert_eq!(meta_value(&db, "consolidation_scan_offset:default"), None);

    // 2. Dry-run scoped pass does not write or move any cursor.
    let preview = crate::consolidate_in(&db, Some("big"), 0.9, 7.0, 2, 1, false, true).unwrap();
    assert!(preview.is_empty(), "first page of `big` has no cluster");
    assert_eq!(meta_value(&db, "consolidation_scan_offset:big"), None);
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset").as_deref(),
        Some("100")
    );

    // 3. Real scoped pass #1 on `big`: advances `big`'s cursor to 100; bare stays 100.
    let page1 = crate::consolidate_in(&db, Some("big"), 0.9, 7.0, 2, 1, false, false).unwrap();
    assert!(page1.is_empty());
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset:big").as_deref(),
        Some("100")
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset").as_deref(),
        Some("100"),
        "scoped pass must not move the store-wide cursor"
    );

    // 4. Real scoped pass #2 on `big`: reaches the tail pair and wraps `big`'s
    // cursor back to 0 without touching the store-wide cursor.
    let page2 = crate::consolidate_in(&db, Some("big"), 0.9, 7.0, 2, 1, false, false).unwrap();
    assert_eq!(
        page2.len(),
        1,
        "second page of `big` must merge the tail pair"
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset:big").as_deref(),
        Some("0"),
        "`big`'s cursor must wrap using `big`'s own eligible count"
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset").as_deref(),
        Some("100")
    );

    // 5. Small namespace wraps to 0 immediately (eligible count = 2 < scan_limit = 100)
    // and leaves the store-wide cursor untouched.
    let small_out =
        crate::consolidate_in(&db, Some("small"), 0.9, 7.0, 2, 1, false, false).unwrap();
    assert_eq!(small_out.len(), 1);
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset:small").as_deref(),
        Some("0")
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset").as_deref(),
        Some("100")
    );

    // 6. Scoped `default` uses `consolidation_scan_offset:default`, NEVER the
    // bare store-wide key.
    let default_out =
        crate::consolidate_in(&db, Some("default"), 0.9, 7.0, 2, 1, false, false).unwrap();
    assert_eq!(default_out.len(), 1);
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset:default").as_deref(),
        Some("0")
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset").as_deref(),
        Some("100"),
        "scoped `default` must not reuse or overwrite the bare store-wide cursor"
    );

    // 7. Store-wide pass advances the bare cursor to 200 without moving any
    // scoped cursor.
    let _ = crate::consolidate(&db, 0.9, 7.0, 2, 1, false, false).unwrap();
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset").as_deref(),
        Some("200")
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset:big").as_deref(),
        Some("0")
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset:small").as_deref(),
        Some("0")
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset:default").as_deref(),
        Some("0")
    );
}

#[test]
fn namespace_below_min_active_memories_is_skipped_even_when_store_exceeds_gate() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let emb_small = vec_seed(1.0, 8);
    let emb_large = vec_seed(2.0, 8);

    // 2 active memories in `small`, 10 in `large` (12 store-wide).
    for i in 0..2 {
        record_in_ns(&db, &format!("small note {i}"), "small", &emb_small, None);
    }
    for i in 0..10 {
        record_in_ns(&db, &format!("large note {i}"), "large", &emb_large, None);
    }

    // Gate is 5: store total (12) >= 5, but `small` (2) < 5 -> skipped.
    let skipped = db
        .think(&ThinkConfig {
            min_active_memories: 5,
            ..scoped_think_config(Some("small"))
        })
        .unwrap();
    assert_eq!(skipped.consolidation_count, 0);
    assert_eq!(db.stats(Some("small")).unwrap().consolidated_memories, 0);
    assert_eq!(db.stats(Some("large")).unwrap().consolidated_memories, 0);

    // Positive control: lowering gate to 2 lets `small` merge while `large` stays untouched.
    let merged = db
        .think(&ThinkConfig {
            min_active_memories: 2,
            ..scoped_think_config(Some("small"))
        })
        .unwrap();
    assert_eq!(merged.consolidation_count, 1);
    assert_eq!(db.stats(Some("small")).unwrap().consolidated_memories, 2);
    assert_eq!(db.stats(Some("large")).unwrap().consolidated_memories, 0);
}

#[test]
fn empty_and_whitespace_namespace_behave_as_default() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let emb_def = vec_seed(1.0, 8);
    let emb_foreign = vec_seed(2.0, 8);

    for i in 0..3 {
        record_in_ns(&db, &format!("default note {i}"), "default", &emb_def, None);
        record_in_ns(
            &db,
            &format!("foreign note {i}"),
            "foreign",
            &emb_foreign,
            None,
        );
    }

    // `""` must normalize to `"default"` for both `stats()` gate and scan,
    // never store-wide and never `namespace = ''`.
    let res = db
        .think(&ThinkConfig {
            min_active_memories: 3,
            ..scoped_think_config(Some(""))
        })
        .unwrap();
    assert_eq!(res.consolidation_count, 1);
    assert_eq!(db.stats(Some("default")).unwrap().consolidated_memories, 3);
    assert_eq!(
        db.stats(Some("foreign")).unwrap().consolidated_memories,
        0,
        "empty string must scope to `default`, not the whole store"
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset:default").as_deref(),
        Some("0")
    );
    assert_eq!(
        meta_value(&db, "consolidation_scan_offset"),
        None,
        "empty string must use the `:default` cursor, not the bare store-wide cursor"
    );

    // Whitespace-only on direct `consolidate_in()` also targets `default`.
    let db2 = YantrikDB::new(":memory:", 8).unwrap();
    for i in 0..2 {
        record_in_ns(&db2, &format!("def ws {i}"), "default", &emb_def, None);
        record_in_ns(
            &db2,
            &format!("other ws {i}"),
            "foreign",
            &emb_foreign,
            None,
        );
    }
    let out = crate::consolidate_in(&db2, Some("   "), 0.9, 3650.0, 2, 100, false, false).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(db2.stats(Some("default")).unwrap().consolidated_memories, 2);
    assert_eq!(db2.stats(Some("foreign")).unwrap().consolidated_memories, 0);
}

#[test]
fn saved_think_config_without_consolidation_namespace_still_loads() {
    let mut old = serde_json::to_value(ThinkConfig::default()).unwrap();
    assert!(
        old.as_object_mut()
            .unwrap()
            .remove("consolidation_namespace")
            .is_some(),
        "precondition: field is present in current ThinkConfig JSON"
    );
    let cfg: ThinkConfig = serde_json::from_value(old).unwrap();
    assert_eq!(cfg.consolidation_namespace, None);
    assert!(!cfg.run_consolidation);
    assert_eq!(cfg.min_active_memories, 10);
}

#[test]
fn scoped_think_emits_no_consolidation_ready_trigger() {
    let make_store = || {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let emb_a = vec_seed(1.0, 8);
        let emb_b = vec_seed(2.0, 8);
        for i in 0..12 {
            record_in_ns(&db, &format!("tenant a msg {i}"), "tenant:a", &emb_a, None);
        }
        for i in 0..2 {
            record_in_ns(&db, &format!("tenant b msg {i}"), "tenant:b", &emb_b, None);
        }
        db
    };

    // Positive control: store-wide think() with consolidation on DOES emit
    // `consolidation_ready`.
    let store_wide = make_store()
        .think(&ThinkConfig {
            min_active_memories: 10,
            ..scoped_think_config(None)
        })
        .unwrap();
    assert!(
        store_wide
            .triggers
            .iter()
            .any(|t| t.trigger_type == "consolidation_ready"),
        "control: store-wide think with run_consolidation=true must emit consolidation_ready"
    );

    // Scoped pass: never emits `consolidation_ready` (for named, default, or ""),
    // even when the scoped consolidation pass itself runs and merges records.
    for ns in ["tenant:a", "default", ""] {
        let db = make_store();
        let scoped = db
            .think(&ThinkConfig {
                min_active_memories: 10,
                ..scoped_think_config(Some(ns))
            })
            .unwrap();
        assert!(
            !scoped
                .triggers
                .iter()
                .any(|t| t.trigger_type == "consolidation_ready"),
            "scoped think({ns:?}) must not emit store-wide consolidation_ready trigger"
        );
        if ns == "tenant:a" {
            assert!(
                scoped.consolidation_count > 0,
                "scoped pass on tenant:a should still consolidate while suppressing the store-wide trigger"
            );
            assert_eq!(db.stats(Some("tenant:b")).unwrap().consolidated_memories, 0);
        }
    }
}
