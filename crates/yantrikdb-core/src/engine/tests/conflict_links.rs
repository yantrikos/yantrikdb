use super::*;

/// Issue #110 — `contradicts` links must reach `disputed_with`.
///
/// `disputed_with` had exactly one writer, `stamp_open_conflicts`, and that
/// pass read only the `conflicts` ledger. The ledger is written by the
/// detection paths (`create_conflict` has no Python binding), so a caller who
/// faithfully recorded a contradiction through `link()` got no dispute signal
/// at recall time.
fn rec(db: &YantrikDB, text: &str, seed: f32, namespace: &str) -> String {
    db.record(
        text,
        "episodic",
        0.5,
        0.0,
        604800.0,
        &serde_json::json!({}),
        &vec_seed(seed, 8),
        namespace,
        0.5,
        "general",
        "user",
        None,
    )
    .unwrap()
}

fn recall(
    db: &YantrikDB,
    seed: f32,
    top_k: usize,
    query: &str,
    namespace: &str,
) -> Vec<RecallResult> {
    db.recall(
        &vec_seed(seed, 8),
        top_k,
        None,
        None,
        false,
        false,
        Some(query),
        true, // skip_reinforce — the test must not change the store
        Some(namespace),
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )
    .unwrap()
}

#[test]
fn a_contradicts_link_surfaces_in_disputed_with() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let a = rec(&db, "the deploy window is Friday", 1.0, "default");
    let b = rec(&db, "the deploy window is Tuesday", 1.05, "default");

    db.link(
        &a,
        &RecordLink {
            target_rid: b.clone(),
            link_type: LinkType::Contradicts,
        },
    )
    .unwrap();

    let hits = recall(&db, 1.0, 5, "deploy window", "default");
    let hit_a = hits.iter().find(|r| r.rid == a).expect("a is a hit");
    assert!(
        hit_a.disputed_with.contains(&b),
        "disputed_with={:?} does not name the linked counterpart",
        hit_a.disputed_with
    );
    assert!(
        hit_a
            .why_retrieved
            .iter()
            .any(|w| w.contains(&b) && w.contains("contradiction")),
        "no prose stamp naming {b}: {:?}",
        hit_a.why_retrieved
    );

    // The edge is quasi-symmetric: the other side carries the same dispute
    // without a second row in record_links.
    let hit_b = hits.iter().find(|r| r.rid == b).expect("b is a hit");
    assert!(
        hit_b.disputed_with.contains(&a),
        "the reverse direction must be stamped too: {:?}",
        hit_b.disputed_with
    );
}

/// The link is stamped from the `record_links` row in both directions, so a
/// hit keeps its dispute even when the counterpart is not returned — the
/// normal case after a consolidation filtered it out of the candidate pool.
#[test]
fn the_counterpart_is_stamped_when_it_is_not_a_hit() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let a = rec(&db, "the deploy window is Friday", 1.0, "default");
    let b = rec(&db, "the deploy window is Tuesday", 2.5, "default");

    db.link(
        &a,
        &RecordLink {
            target_rid: b.clone(),
            link_type: LinkType::Contradicts,
        },
    )
    .unwrap();

    // top_k = 1: only one of the two can be in the result set. Whichever it
    // is, it must carry the counterpart that was *not* returned — the stamp
    // comes from the link row, not from the result set.
    let hits = recall(&db, 1.0, 1, "Friday deploy window", "default");
    assert_eq!(hits.len(), 1, "expected exactly one hit");
    let only = &hits[0];
    let other = if only.rid == a { &b } else { &a };
    assert!(
        only.disputed_with.contains(other),
        "counterpart {other} must be stamped even when it was not returned"
    );
}

#[test]
fn a_supports_link_is_not_a_dispute() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let a = rec(&db, "the deploy window is Friday", 1.0, "default");
    let b = rec(&db, "the release train leaves Thursday", 1.05, "default");

    db.link(
        &a,
        &RecordLink {
            target_rid: b.clone(),
            link_type: LinkType::Supports,
        },
    )
    .unwrap();

    let hits = recall(&db, 1.0, 5, "deploy window", "default");
    let hit_a = hits.iter().find(|r| r.rid == a).unwrap();
    assert!(
        hit_a.disputed_with.is_empty(),
        "a supports edge is not a contradiction: {:?}",
        hit_a.disputed_with
    );
}

/// The cap is shared by both sources: ledger entries have priority, links fill
/// the remaining slots, and the field never grows past three.
#[test]
fn the_dispute_cap_is_three_across_both_sources() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let a = rec(&db, "the deploy window is Friday", 1.0, "default");
    for i in 0..5 {
        let other = rec(
            &db,
            &format!("variant {i} of the deploy window"),
            1.1 + i as f32,
            "default",
        );
        db.link(
            &a,
            &RecordLink {
                target_rid: other,
                link_type: LinkType::Contradicts,
            },
        )
        .unwrap();
    }

    let hits = recall(&db, 1.0, 10, "deploy window", "default");
    let hit_a = hits.iter().find(|r| r.rid == a).unwrap();
    assert_eq!(
        hit_a.disputed_with.len(),
        3,
        "disputed_with={:?}",
        hit_a.disputed_with
    );
    let notes = hit_a
        .why_retrieved
        .iter()
        .filter(|w| w.starts_with("⚠ recorded contradiction"))
        .count();
    assert!(notes <= 3, "{notes} link notes for a capped field");
}

/// A `contradicts` link is not namespace-gated at write time (only
/// `supersedes` is). Recall is namespace-scoped, so a counterpart from
/// another namespace must not be stamped.
#[test]
fn a_cross_namespace_contradiction_stays_silent() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let a = rec(&db, "the deploy window is Friday", 1.0, "default");
    let b = rec(&db, "the deploy window is Tuesday", 1.05, "other");

    db.link(
        &a,
        &RecordLink {
            target_rid: b.clone(),
            link_type: LinkType::Contradicts,
        },
    )
    .unwrap();

    let hits = recall(&db, 1.0, 5, "deploy window", "default");
    let hit_a = hits.iter().find(|r| r.rid == a).unwrap();
    assert!(
        hit_a.disputed_with.is_empty(),
        "cross-namespace counterpart leaked: {:?}",
        hit_a.disputed_with
    );
    assert!(
        !hit_a.why_retrieved.iter().any(|w| w.contains(&b)),
        "cross-namespace counterpart named in prose: {:?}",
        hit_a.why_retrieved
    );
}
