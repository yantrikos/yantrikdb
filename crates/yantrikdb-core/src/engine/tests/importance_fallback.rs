//! What the importance fallback lane is for, and the namespace lane that
//! replaced its side effect (2026-12 perf plan, item 2 with #414).
//!
//! The fallback lane (recall.rs Step 2.5) admits IMPORTANT records the
//! vector pool missed. Above 5,000 records its threshold used to be
//! `importance >= 0.5`, the default importance, so it scanned the whole
//! store on every recall. Nothing tested what the lane is for, so the scan
//! could not be bounded safely. These tests pin it:
//!
//! - an important anchor with moderate similarity and no keyword route,
//!   behind more near distractors than the vector pool holds, in a store
//!   above 5,000 records, reaches the top 10 — through the fallback lane;
//! - default-importance records no longer enter that lane;
//! - a scoped recall over a small namespace beside a large one returns the
//!   namespace's own best records (#414), which the unbounded lane used to
//!   provide by accident above 5,000 records and nothing provided below.

use super::*;
use rand::{rngs::SmallRng, Rng, SeedableRng};

const DIM: usize = 16;

/// A unit vector whose cosine with `e0` is exactly `c` (up to float).
fn unit_with_cos(rng: &mut SmallRng, c: f32) -> Vec<f32> {
    let mut tail: Vec<f32> = (1..DIM).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let n = tail.iter().map(|x| x * x).sum::<f32>().sqrt();
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut v = Vec::with_capacity(DIM);
    v.push(c);
    v.extend(tail.iter_mut().map(|x| *x / n * s));
    v
}

fn query() -> Vec<f32> {
    let mut q = vec![0.0f32; DIM];
    q[0] = 1.0;
    q
}

fn input(text: String, importance: f64, embedding: Vec<f32>, namespace: &str) -> RecordInput {
    RecordInput {
        idempotency_key: None,
        // One fixed write time: recency and decay are then equal for every
        // record, so only similarity and importance separate them.
        created_at: Some(1_790_000_000.0),
        text,
        memory_type: "semantic".to_string(),
        importance,
        valence: 0.0,
        half_life: 604800.0,
        metadata: serde_json::json!({}),
        embedding,
        namespace: namespace.to_string(),
        certainty: 0.8,
        domain: "general".to_string(),
        source: "user".to_string(),
        emotional_state: None,
    }
}

fn write_all(db: &YantrikDB, inputs: Vec<RecordInput>) -> Vec<String> {
    // No background compactor runs in a unit test, so the delta tier
    // (256 slots) is sealed into the cold index after every batch.
    let mut rids = Vec::with_capacity(inputs.len());
    for chunk in inputs.chunks(200) {
        rids.extend(db.record_batch(chunk).expect("record_batch"));
        db.search_state.load().vec_index.compact().unwrap();
    }
    rids
}

/// The guard PERF.md asked for: a store above 5,000 records, 300 near
/// distractors (more than the vector pool's 200), and one important anchor
/// with moderate similarity whose text shares no word with the query. The
/// anchor must reach the top 10, and it must get there through the
/// fallback lane — the vector pool cannot hold it.
#[test]
fn important_anchor_behind_near_distractors_reaches_top_10() {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let mut rng = SmallRng::seed_from_u64(414);
    let mut inputs = Vec::new();
    for i in 0..5_100 {
        let c = rng.gen_range(-0.05f32..0.05);
        inputs.push(input(
            format!("filler entry {i} about routine logistics"),
            0.5,
            unit_with_cos(&mut rng, c),
            "default",
        ));
    }
    for i in 0..300 {
        let c = rng.gen_range(0.451f32..0.46);
        inputs.push(input(
            format!("distractor entry {i} on assorted chores"),
            0.5,
            unit_with_cos(&mut rng, c),
            "default",
        ));
    }
    write_all(&db, inputs);
    let anchor = write_all(
        &db,
        vec![input(
            "lighthouse keeper retired to the coast".to_string(),
            0.95,
            unit_with_cos(&mut rng, 0.45),
            "default",
        )],
    )
    .remove(0);
    assert!(db.scoring_cache.read().len() > 5000, "above the 5,000 mark");

    let q = query();
    let text = Some("what happened during the xylophone repair");
    let (results, explain) = db
        .recall_explained(
            &q, 10, None, None, false, true, text, true, None, None, None, None, None, false, None,
            None,
        )
        .unwrap();
    let rank = results.iter().position(|r| r.rid == anchor);
    assert!(
        rank.is_some(),
        "the important anchor must reach the top 10: anchor {:?}, top 10 {:?}",
        explain.pool.iter().find(|p| p.rid == anchor).map(|p| (
            p.score_q,
            p.similarity,
            &p.lanes_admitted
        )),
        results
            .iter()
            .map(|r| (r.importance, r.scores.similarity, r.score))
            .collect::<Vec<_>>()
    );
    let row = explain
        .pool
        .iter()
        .find(|p| p.rid == anchor)
        .expect("anchor in pool");
    assert!(
        row.lanes_admitted
            .iter()
            .any(|l| l == "importance_fallback"),
        "the anchor must come from the fallback lane: {:?}",
        row.lanes_admitted
    );
    assert!(
        !row.lanes_admitted
            .iter()
            .any(|l| l == "vector" || l == "fts"),
        "precondition: no vector or keyword route to the anchor: {:?}",
        row.lanes_admitted
    );

    // Route A: default-importance records no longer qualify above 5,000
    // records, so the lane holds the anchor and nothing else (it used to
    // admit every one of the ~100 distractors the vector pool left out).
    let fallback = &explain.lanes["importance_fallback"];
    assert_eq!(
        fallback.candidates, 1,
        "only the anchor qualifies: {fallback:?}"
    );
}

/// #414: a scoped recall over a small namespace beside a much larger one.
/// The larger namespace holds more near records than the vector pool, so
/// the global vector search returns none of the small namespace's records.
/// The store is below 5,000 records, where the fallback lane never covered
/// default-importance records, so before the namespace lane this recall
/// came back empty. It must return a full top 10, ranked as the same records
/// rank alone in a store (#414's own measure).
#[test]
fn small_namespace_beside_a_large_one_gets_its_own_best_records() {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let mut rng = SmallRng::seed_from_u64(7);
    let mut big = Vec::new();
    for i in 0..300 {
        let c = rng.gen_range(0.50f32..0.60);
        big.push(input(
            format!("big lane note {i}"),
            0.5,
            unit_with_cos(&mut rng, c),
            "big",
        ));
    }
    for i in 0..300 {
        let c = rng.gen_range(-0.05f32..0.05);
        big.push(input(
            format!("big lane filler {i}"),
            0.5,
            unit_with_cos(&mut rng, c),
            "big",
        ));
    }
    write_all(&db, big);
    let mut small = Vec::new();
    let mut cosines = Vec::new();
    for i in 0..40 {
        let c = 0.20 + 0.005 * i as f32;
        cosines.push(c);
        small.push(input(
            format!("small lane note {i}"),
            0.5,
            unit_with_cos(&mut rng, c),
            "small",
        ));
    }
    let small_again = small.clone();
    let small_rids = write_all(&db, small);

    let q = query();
    let (results, explain) = db
        .recall_explained(
            &q,
            10,
            None,
            None,
            false,
            false,
            None,
            true,
            Some("small"),
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();
    assert!(results.iter().all(|r| r.namespace == "small"));
    assert_eq!(results.len(), 10, "a full top_k from the namespace");
    assert_eq!(results[0].rid, small_rids[39], "most similar first");

    // #414's measure: the same records alone in a store rank the same.
    let lone = YantrikDB::new(":memory:", DIM).unwrap();
    write_all(&lone, small_again);
    let alone = lone
        .recall(
            &q,
            10,
            None,
            None,
            false,
            false,
            None,
            true,
            Some("small"),
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();
    let texts = |rs: &[RecallResult]| rs.iter().map(|r| r.text.clone()).collect::<Vec<_>>();
    assert_eq!(
        texts(&results),
        texts(&alone),
        "beside a larger namespace, scoped recall must rank as it does alone"
    );
    let lane = &explain.lanes["namespace"];
    assert_eq!(lane.status, "ran", "{lane:?}");

    // The namespace lane's similarity is the vector lane's formula.
    let best = &results[0];
    assert!((best.scores.similarity - cosines[39] as f64).abs() < 1e-4);

    // A namespace that fills the vector pool by itself skips the scan.
    let (_, explain_big) = db
        .recall_explained(
            &q,
            10,
            None,
            None,
            false,
            false,
            None,
            true,
            Some("big"),
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();
    assert_eq!(explain_big.lanes["namespace"].status, "never_ran");

    // Unscoped recall does not report the lane at all.
    let (_, explain_all) = db
        .recall_explained(
            &q, 10, None, None, false, false, None, true, None, None, None, None, None, false,
            None, None,
        )
        .unwrap();
    assert!(!explain_all.lanes.contains_key("namespace"));
}
