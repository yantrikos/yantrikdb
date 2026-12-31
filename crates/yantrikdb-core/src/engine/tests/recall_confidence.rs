use super::*;

#[test]
fn creation_window_precedes_global_cap_in_recall_with_response() {
    use crate::engine::recall::MAX_OVERSAMPLED_RECALL_CANDIDATES as CAP;
    use crate::engine::reembed::SearchState;
    use crate::vector::delta_index::DeltaIndex;
    use std::sync::Arc;

    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = seed_for_certainty_test(&db, 1).pop().unwrap();
    // Only the eligible row needs SQL data. Fill an isolated index with
    // stronger vectors so this test exercises the real cap without 10k
    // writes or waiting for background compaction.
    let index = Arc::new(DeltaIndex::with_capacity(8, CAP + 2));
    let query = vec_seed(2.0, 8);
    index.append(rid.clone(), vec_seed(1.0, 8), 1).unwrap();
    for i in 0..CAP {
        index
            .append(format!("decoy-{i}"), query.clone(), i as u64 + 2)
            .unwrap();
    }
    db.search_state
        .store(Arc::new(SearchState::initial(8, 16, 100, 50, index)));
    let recall = |window| {
        db.recall_with_response(
            &query,
            1,
            Some(window),
            None,
            false,
            false,
            None,
            true,
            None,
            None,
            None,
            false,
        )
        .unwrap()
    };
    let hit = recall((0.0, crate::engine::now() + 1.0));
    assert_eq!(hit.results.len(), 1);
    assert_eq!(hit.results[0].rid, rid);
    assert_eq!(hit.retrieval_limits.requested_candidates, CAP);
    assert_eq!(hit.retrieval_limits.fetch_k, 1);
    assert!(!hit.retrieval_limits.cap_bound);

    let empty = recall((0.0, 1.0));
    assert!(empty.results.is_empty());
    assert_eq!(empty.retrieval_limits.requested_candidates, CAP);
    assert_eq!(empty.retrieval_limits.fetch_k, 0);
    assert!(!empty.retrieval_limits.cap_bound);
}

#[test]
fn recall_fetch_plan_reports_only_effective_cap_binding() {
    let ordinary = crate::engine::recall::recall_fetch_plan(20, 5_000, false, 0);
    assert_eq!(ordinary.fetch_k, 400);
    assert_eq!(ordinary.requested_candidates, 400);
    assert_eq!(ordinary.candidate_cap, 10_000);
    assert!(!ordinary.cap_bound);

    let excluded = crate::engine::recall::recall_fetch_plan(1, 5_000, false, 24);
    assert_eq!(excluded.fetch_k, 44);
    let huge = crate::engine::recall::recall_fetch_plan(1, 20_000, false, usize::MAX);
    assert_eq!(huge.fetch_k, 10_000);
    assert!(huge.cap_bound);

    let filtered = crate::engine::recall::recall_fetch_plan(20, 20_000, true, 0);
    assert_eq!(filtered.fetch_k, 10_000);
    assert_eq!(filtered.requested_candidates, 20_000);
    assert!(filtered.cap_bound);

    let small_index = crate::engine::recall::recall_fetch_plan(1_000, 5_000, false, 0);
    assert_eq!(small_index.fetch_k, 5_000);
    assert!(!small_index.cap_bound);

    let above_static_cap = crate::engine::recall::recall_fetch_plan(10_001, 20_000, false, 0);
    assert_eq!(above_static_cap.fetch_k, 10_001);
    assert_eq!(above_static_cap.candidate_cap, 10_001);
    assert!(above_static_cap.cap_bound);
}

// ── Issue #46: confidence first-class on recall ───────────────────────

/// Seed a small DB with N records, each carrying a different `certainty`.
/// The i-th record has `certainty = (i + 1) as f64 / N as f64` (so 1..=N
/// maps to evenly-spaced certainty in (0, 1.0]). Embeddings are nearly
/// identical (same `vec_seed(1.0, ...)` shape) so that all candidates
/// survive the HNSW pass and downstream filtering / re-sorting is the
/// only thing distinguishing them.
fn seed_for_certainty_test(db: &YantrikDB, n: usize) -> Vec<String> {
    let mut rids = Vec::with_capacity(n);
    for i in 0..n {
        let certainty = (i as f64 + 1.0) / (n as f64);
        let rid = db
            .record(
                &format!("certainty test memory {i}"),
                "semantic",
                0.5,
                0.0,
                604800.0,
                &empty_meta(),
                &vec_seed(1.0 + (i as f32) * 0.001, 8),
                "default",
                certainty,
                "general",
                "user",
                None,
            )
            .unwrap();
        rids.push(rid);
        // Space out created_at so order=recency has a meaningful ranking.
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    rids
}

#[test]
fn recall_certainty_min_filters_low_certainty() {
    // Issue #46: candidates whose certainty falls below the requested
    // floor must NOT appear in results. Seed 5 memories with certainty
    // 0.2, 0.4, 0.6, 0.8, 1.0; recall with certainty_min=0.5 must
    // return at most 3 (the 0.6/0.8/1.0 ones).
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let _rids = seed_for_certainty_test(&db, 5);

    let results = db
        .recall(
            &vec_seed(1.0, 8),
            10,
            None,
            None,
            false,
            false,
            None,
            true,
            None,
            None,
            None,
            Some(0.5), // certainty_min
            None,
            false,
            None, // event_after (#149)
            None, // event_before (#149)
        )
        .unwrap();

    assert!(
        !results.is_empty(),
        "expected at least one high-certainty result"
    );
    for r in &results {
        assert!(
            r.certainty >= 0.5,
            "certainty_min=0.5 must filter out cert={}: rid={}",
            r.certainty,
            r.rid
        );
    }
}

#[test]
fn recall_order_certainty_returns_results_in_certainty_desc() {
    // Issue #46: order="certainty" must re-sort the final top_k by
    // certainty descending. Seed 5 memories with varying certainty,
    // recall all 5 with order="certainty", assert the sequence is
    // monotonically non-increasing.
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let _rids = seed_for_certainty_test(&db, 5);

    let results = db
        .recall(
            &vec_seed(1.0, 8),
            10,
            None,
            None,
            false,
            false,
            None,
            true,
            None,
            None,
            None,
            None,
            Some("certainty"),
            false,
            None, // event_after (#149)
            None, // event_before (#149)
        )
        .unwrap();

    assert!(
        results.len() >= 2,
        "need at least 2 results to verify ordering, got {}",
        results.len()
    );
    for w in results.windows(2) {
        assert!(
            w[0].certainty >= w[1].certainty,
            "order=certainty must be non-increasing; got [{}, {}]",
            w[0].certainty,
            w[1].certainty,
        );
    }
}

#[test]
fn recall_order_recency_returns_results_in_created_at_desc() {
    // Issue #46: order="recency" must re-sort the final top_k by
    // created_at descending (newest first). The seed helper spaces out
    // writes by 2ms each so created_at has a strict ordering.
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let _rids = seed_for_certainty_test(&db, 5);

    let results = db
        .recall(
            &vec_seed(1.0, 8),
            10,
            None,
            None,
            false,
            false,
            None,
            true,
            None,
            None,
            None,
            None,
            Some("recency"),
            false,
            None, // event_after (#149)
            None, // event_before (#149)
        )
        .unwrap();

    assert!(
        results.len() >= 2,
        "need at least 2 results to verify ordering, got {}",
        results.len()
    );
    for w in results.windows(2) {
        assert!(
            w[0].created_at >= w[1].created_at,
            "order=recency must be non-increasing on created_at; got [{}, {}]",
            w[0].created_at,
            w[1].created_at,
        );
    }
}

#[test]
fn recall_order_first_mention_uses_metadata_then_created_at() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let inputs = [
        ("first concern", 300.0, Some(100.0)),
        ("second concern", 200.0, None),
        ("third concern", 100.0, Some(250.0)),
    ];
    for (text, created_at, first_mention_at) in inputs {
        let metadata = first_mention_at
            .map(|value| serde_json::json!({"first_mention_at": value}))
            .unwrap_or_else(empty_meta);
        db.record_with_idempotency(
            text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &metadata,
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "inference",
            None,
            None,
            Some(created_at),
        )
        .unwrap();
    }

    for order in ["first_mention", "chronological"] {
        let results = db
            .recall(
                &vec_seed(1.0, 8),
                3,
                None,
                None,
                false,
                false,
                None,
                true,
                None,
                None,
                None,
                None,
                Some(order),
                false,
                None, // event_after (#149)
                None, // event_before (#149)
            )
            .unwrap();
        assert_eq!(
            results
                .iter()
                .map(|result| result.text.as_str())
                .collect::<Vec<_>>(),
            vec!["first concern", "second concern", "third concern"],
            "order={order} must use first_mention_at and fall back to created_at"
        );
    }
}

#[test]
fn recall_order_invalid_string_returns_invalid_input_error() {
    // Issue #46: unknown `order` values must surface as a typed
    // InvalidInput error rather than silently falling back to relevance.
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let _rids = seed_for_certainty_test(&db, 3);

    let err = db
        .recall(
            &vec_seed(1.0, 8),
            10,
            None,
            None,
            false,
            false,
            None,
            true,
            None,
            None,
            None,
            None,
            Some("most_relevant"), // typo / not a valid order
            false,
            None, // event_after (#149)
            None, // event_before (#149)
        )
        .expect_err("invalid order string must return error");

    match err {
        crate::error::YantrikDbError::InvalidInput(msg) => {
            assert!(
                msg.contains("order") && msg.contains("most_relevant"),
                "error message should name the bad order value, got: {msg}"
            );
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn recall_default_order_is_relevance_unchanged() {
    // Issue #46: passing None for `order` must NOT change the existing
    // relevance-based behaviour. The first result's score must be >= the
    // last result's score (monotone non-increasing on score).
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let _rids = seed_for_certainty_test(&db, 5);

    let results = db
        .recall(
            &vec_seed(1.0, 8),
            10,
            None,
            None,
            false,
            false,
            None,
            true,
            None,
            None,
            None,
            None,
            None, // default order = relevance
            false,
            None, // event_after (#149)
            None, // event_before (#149)
        )
        .unwrap();

    assert!(
        results.len() >= 2,
        "need at least 2 results to verify default order, got {}",
        results.len()
    );
    for w in results.windows(2) {
        assert!(
            w[0].score >= w[1].score,
            "default order must be score-desc (relevance); got [{}, {}]",
            w[0].score,
            w[1].score,
        );
    }
}

// ── recall_as_of: bitemporal recall over the revision + link ledgers ──

#[test]
fn recall_as_of_returns_pre_correction_state() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let rid = db
        .record(
            "The deadline is March 1st",
            "semantic",
            0.9,
            0.0,
            604800.0,
            &serde_json::json!({"rev": "v1"}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "work",
            "user",
            None,
        )
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(25));
    let t_mid = super::super::now();
    std::thread::sleep(std::time::Duration::from_millis(25));
    let generation = db.search_generation();
    db.correct_with_embedding(
        &rid,
        Some("The deadline is March 15th"),
        &vec_seed(1.0, 8),
        generation,
        None,
        None,
        None,
        "slip",
    )
    .unwrap();

    // Present-day recall sees the corrected text.
    let today = db
        .recall_as_of(&vec_seed(1.0, 8), 5, super::super::now(), None, None)
        .unwrap();
    assert_eq!(today.len(), 1);
    assert_eq!(today[0].text, "The deadline is March 15th");
    assert!(
        !today[0]
            .why_retrieved
            .iter()
            .any(|w| w.starts_with("as_of:")),
        "no rollback tag when nothing was rolled back"
    );

    // As of t_mid, the belief was the ORIGINAL text — the correction
    // archived exactly that state in record_revisions.
    let then = db
        .recall_as_of(&vec_seed(1.0, 8), 5, t_mid, None, None)
        .unwrap();
    assert_eq!(then.len(), 1);
    assert_eq!(then[0].text, "The deadline is March 1st");
    assert!((then[0].importance - 0.9).abs() < 1e-9);
    assert_eq!(
        then[0].metadata.get("rev").and_then(|v| v.as_str()),
        Some("v1")
    );
    assert!(
        then[0]
            .why_retrieved
            .iter()
            .any(|w| w.starts_with("as_of:")),
        "rolled-back hit is labeled"
    );

    // Before the record existed there was nothing to believe.
    let before = db
        .recall_as_of(&vec_seed(1.0, 8), 5, then[0].created_at - 10.0, None, None)
        .unwrap();
    assert!(before.is_empty());
}

#[test]
fn recall_as_of_respects_supersede_edge_time() {
    use crate::types::{LinkType, RecordLink};

    let db = YantrikDB::new(":memory:", 8).unwrap();
    let old = db
        .record(
            "Use the v1 endpoint",
            "semantic",
            0.8,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "work",
            "user",
            None,
        )
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(25));
    let t_mid = super::super::now();
    std::thread::sleep(std::time::Duration::from_millis(25));
    let new = db
        .record(
            "Use the v2 endpoint",
            "semantic",
            0.8,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "work",
            "user",
            None,
        )
        .unwrap();
    db.link(
        &new,
        &RecordLink {
            target_rid: old.clone(),
            link_type: LinkType::Supersedes,
        },
    )
    .unwrap();

    // As of t_mid: the old record was still current (the supersede edge
    // did not exist yet) and the successor did not exist at all.
    let then = db
        .recall_as_of(&vec_seed(1.0, 8), 5, t_mid, None, None)
        .unwrap();
    let then_rids: Vec<&str> = then.iter().map(|r| r.rid.as_str()).collect();
    assert!(
        then_rids.contains(&old.as_str()),
        "old was current at t_mid"
    );
    assert!(
        !then_rids.contains(&new.as_str()),
        "successor did not exist at t_mid"
    );

    // As of now: the edge exists, so the old record is out and the
    // successor is in.
    let today = db
        .recall_as_of(&vec_seed(1.0, 8), 5, super::super::now(), None, None)
        .unwrap();
    let today_rids: Vec<&str> = today.iter().map(|r| r.rid.as_str()).collect();
    assert!(today_rids.contains(&new.as_str()));
    assert!(!today_rids.contains(&old.as_str()));
}

#[test]
fn recall_as_of_excludes_later_and_replaced_choices_before_selecting_a_winner() {
    use crate::types::{LinkType, RecordLink};
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let at = 1_780_000_000.0;
    let mut query = vec![0.0f32; 8];
    query[0] = 1.0;
    let write = |text: &str, date: f64, angle: f32| {
        let mut v = vec![0.0f32; 8];
        v[0] = angle.cos();
        v[1] = angle.sin();
        db.record_with_idempotency(
            text,
            "episodic",
            0.4,
            0.0,
            604800.0,
            &empty_meta(),
            &v,
            "work",
            0.8,
            "general",
            "user",
            None,
            None,
            Some(date),
        )
        .unwrap()
    };
    let original = write("approved room", at, 1.3);
    let mut choices = vec![original.clone()];
    // At k=1, four ranking slots request 80 vector candidates. Force
    // the first pass to be entirely ineligible for both cutoffs.
    for i in 1..=100 {
        choices.push(write(
            &format!("alternative {i}"),
            at + 1.0,
            i as f32 * 0.006,
        ));
    }
    let read = |time| {
        db.recall_as_of(&query, 1, time, Some("work"), None)
            .unwrap()
    };
    let earlier = read(at);
    assert_eq!(
        earlier.len(),
        1,
        "later rows occupied the entire historical pool"
    );
    assert_eq!(earlier[0].rid, original);

    let cancelled = write("event cancelled", at + 2.0, 1.4);
    for old in choices {
        db.link(
            &cancelled,
            &RecordLink {
                target_rid: old,
                link_type: LinkType::Supersedes,
            },
        )
        .unwrap();
    }
    let latest = read(crate::engine::now() + 1.0);
    assert_eq!(
        latest.len(),
        1,
        "superseded rows occupied the entire historical pool"
    );
    assert_eq!(latest[0].rid, cancelled);
    let then = read(at);
    assert_eq!(then[0].rid, original);
    assert_eq!(then[0].superseded_by.as_deref(), Some(cancelled.as_str()));
    assert!(read(at - 1.0).is_empty());
    assert!(db
        .recall_as_of(&query, 0, at, None, None)
        .unwrap()
        .is_empty());
    assert_eq!(read(f64::INFINITY)[0].rid, cancelled);
    for invalid in [f64::NAN, f64::NEG_INFINITY] {
        assert!(db.recall_as_of(&query, 1, invalid, None, None).is_err());
    }
}
