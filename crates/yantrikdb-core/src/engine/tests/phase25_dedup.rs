//! Phase 2.5 of the keyword lane (the per-keyword anchor scan) yields unique
//! rids when `YANTRIKDB_PHASE25_DEDUP` is on (DESIGN 2026-12-15, 3.5.1).
//!
//! The defect: the scan's "already seen" set was a snapshot taken before its
//! per-group loop, and the FTS-sourced admission did not deduplicate, so a
//! record that matches two anchor groups, is missing from phases 1 and 2,
//! and was not found by the vector lane entered the pool twice.
//!
//! The fixture builds exactly that record: three query groups, a dozen
//! records matching all three (so phases 1 and 2 stay on the AND result),
//! and a target matching two of the three with the only importance above
//! 0.5 (so it heads both of its anchor scans) and a cosine low enough that
//! the vector pool at `top_k = 1` (20 candidates) cannot hold it.

use super::*;
use rand::{rngs::SmallRng, Rng, SeedableRng};

const DIM: usize = 16;

fn unit_with_cos(rng: &mut SmallRng, c: f32) -> Vec<f32> {
    let mut tail: Vec<f32> = (1..DIM).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let n = tail.iter().map(|x| x * x).sum::<f32>().sqrt();
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut v = Vec::with_capacity(DIM);
    v.push(c);
    v.extend(tail.iter_mut().map(|x| *x / n * s));
    v
}

fn input(text: String, importance: f64, embedding: Vec<f32>) -> RecordInput {
    RecordInput {
        idempotency_key: None,
        created_at: Some(1_790_000_000.0),
        text,
        memory_type: "semantic".to_string(),
        importance,
        valence: 0.0,
        half_life: 604800.0,
        metadata: serde_json::json!({}),
        embedding,
        namespace: "default".to_string(),
        certainty: 0.8,
        domain: "general".to_string(),
        source: "user".to_string(),
        emotional_state: None,
    }
}

fn fixture() -> (YantrikDB, String) {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let mut rng = SmallRng::seed_from_u64(2383);
    let mut inputs = Vec::new();
    for i in 0..40 {
        inputs.push(input(
            format!("filler entry {i} on routine logistics"),
            0.5,
            unit_with_cos(&mut rng, 0.9),
        ));
    }
    for i in 0..12 {
        inputs.push(input(
            format!("walrus pelican marmot entry {i} shared note"),
            0.5,
            unit_with_cos(&mut rng, 0.5),
        ));
    }
    inputs.push(input(
        "walrus pelican target record without the third word".to_string(),
        0.6,
        unit_with_cos(&mut rng, 0.2),
    ));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();
    (db, rids.last().unwrap().clone())
}

fn pool_count(db: &YantrikDB, rid: &str) -> usize {
    let mut q = vec![0.0f32; DIM];
    q[0] = 1.0;
    let (_, explain) = db
        .recall_explained(
            &q,
            1,
            None,
            None,
            false,
            true,
            Some("walrus pelican marmot"),
            true,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();
    explain.pool.iter().filter(|p| p.rid == rid).count()
}

struct DedupGuard;
impl DedupGuard {
    fn set(on: bool) -> Self {
        crate::engine::recall::PHASE25_DEDUP_IN_THIS_THREAD.with(|c| c.set(Some(on)));
        DedupGuard
    }
}
impl Drop for DedupGuard {
    fn drop(&mut self) {
        crate::engine::recall::PHASE25_DEDUP_IN_THIS_THREAD.with(|c| c.set(None));
    }
}

#[test]
fn without_the_fix_the_fixture_reproduces_the_duplicate() {
    // Pins that the fixture reaches the defect, so the next test is not
    // vacuous.
    let (db, target) = fixture();
    let _g = DedupGuard::set(false);
    assert_eq!(
        pool_count(&db, &target),
        2,
        "the target entered the pool twice"
    );
}

#[test]
fn phase_2_5_yields_unique_rids() {
    let (db, target) = fixture();
    let _g = DedupGuard::set(true);
    assert_eq!(
        pool_count(&db, &target),
        1,
        "the target entered the pool once"
    );
    let mut q = vec![0.0f32; DIM];
    q[0] = 1.0;
    let (_, explain) = db
        .recall_explained(
            &q,
            1,
            None,
            None,
            false,
            true,
            Some("walrus pelican marmot"),
            true,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();
    let mut rids: Vec<&str> = explain.pool.iter().map(|p| p.rid.as_str()).collect();
    let n = rids.len();
    rids.sort_unstable();
    rids.dedup();
    assert_eq!(rids.len(), n, "every pool rid is unique");
}
