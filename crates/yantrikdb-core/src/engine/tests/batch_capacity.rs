use super::*;

use crate::error::YantrikDbError;
use crate::vector::delta_index::{DeltaIndex, DEFAULT_DELTA_MAX};

// ─────────────────────────────────────────────────────────────────
// #415: a write that can never fit the delta tier must say so.
//
// Every write reserves its delta slots all at once before it commits (one
// per written batch item; one per record plus one per chunk window).
// Reserved entries are unpublished, compaction skips them, and the most a
// write can ever get is the whole of an empty delta, `delta_max`. A write
// needing more used to get `Backpressure { retry_after_ms: 50 }` on every
// attempt, so a caller obeying the hint looped forever.
// ─────────────────────────────────────────────────────────────────

const DIM: usize = 8;

fn input(i: usize) -> RecordInput {
    RecordInput {
        created_at: None,
        idempotency_key: None,
        text: format!("capacity probe {i}"),
        memory_type: "episodic".to_string(),
        importance: 0.5,
        valence: 0.0,
        half_life: 604800.0,
        metadata: empty_meta(),
        embedding: (0..DIM)
            .map(|j| ((i * 7 + j) as f32) * 0.01 + 0.1)
            .collect(),
        namespace: "default".to_string(),
        certainty: 0.8,
        domain: "general".to_string(),
        source: "user".to_string(),
        emotional_state: None,
    }
}

fn inputs(range: std::ops::Range<usize>) -> Vec<RecordInput> {
    range.map(input).collect()
}

fn row_count(db: &YantrikDB) -> i64 {
    db.conn()
        .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
        .unwrap()
}

/// Swap a FRESH engine's (empty) delta for one with a smaller capacity, so
/// the chunked-record path can be driven past it with a few windows.
fn shrink_delta(db: &YantrikDB, delta_max: usize) {
    let old = db.search_state.load_full();
    assert_eq!(old.vec_index.len(), 0, "only for a fresh, empty engine");
    let state = crate::engine::reembed::SearchState {
        index_embedding: old.index_embedding.clone(),
        embedder: old.embedder.clone(),
        runtime_embedder_name: old.runtime_embedder_name.clone(),
        runtime_embedder_digest: old.runtime_embedder_digest.clone(),
        generation: old.generation,
        covers_through_seq: old.covers_through_seq,
        hnsw_m: old.hnsw_m,
        hnsw_ef_construction: old.hnsw_ef_construction,
        hnsw_ef_search: old.hnsw_ef_search,
        vec_index: std::sync::Arc::new(DeltaIndex::with_capacity(old.vec_index.dim(), delta_max)),
    };
    db.try_publish_search_state(state).unwrap();
}

fn compact(db: &YantrikDB) {
    db.search_state.load().vec_index.compact().unwrap();
}

/// The reproduction from the profile: one `record_batch` of 300 new records on
/// a fresh store, with the compactor RUNNING, retried the way the error tells a
/// caller to. Before the fix every attempt was `Backpressure`, forever.
#[test]
fn over_large_batch_is_refused_not_retried_forever() {
    let db = std::sync::Arc::new(YantrikDB::new(":memory:", DIM).unwrap());
    let _workers = crate::engine::materializer::spawn_all_workers(&db, 1);
    let batch = inputs(0..300);

    let mut backpressured = 0;
    let err = loop {
        match db.record_batch(&batch) {
            Ok(_) => panic!("a 300-slot batch cannot fit a 256-slot delta"),
            Err(YantrikDbError::Backpressure { retry_after_ms, .. }) => {
                backpressured += 1;
                assert!(
                    backpressured < 20,
                    "still Backpressure after {backpressured} obeyed retry hints with \
                     the compactor running: the retry hint can never be satisfied"
                );
                std::thread::sleep(std::time::Duration::from_millis(retry_after_ms));
            }
            Err(e) => break e,
        }
    };
    assert_eq!(backpressured, 0, "an impossible batch must fail first time");
    match err {
        YantrikDbError::WriteExceedsDeltaCapacity { op, needed, max } => {
            assert_eq!(op, "record_batch");
            assert_eq!(needed, 300);
            assert_eq!(max, DEFAULT_DELTA_MAX);
        }
        other => panic!("expected WriteExceedsDeltaCapacity, got {other:?}"),
    }
    let msg = err_text(&db, &batch);
    assert!(
        msg.contains("300") && msg.contains("256") && !msg.contains("retry after"),
        "message must name the size and the limit and carry no retry hint: {msg}"
    );
    assert_eq!(row_count(&db), 0, "a refused batch writes nothing");

    // The advice in the error works: the same records split at delta_max land.
    for part in batch.chunks(db.delta_max()) {
        loop {
            match db.record_batch(part) {
                Ok(_) => break,
                Err(YantrikDbError::Backpressure { retry_after_ms, .. }) => {
                    std::thread::sleep(std::time::Duration::from_millis(retry_after_ms))
                }
                Err(e) => panic!("split batch failed: {e}"),
            }
        }
    }
    assert_eq!(row_count(&db), 300);
}

fn err_text(db: &YantrikDB, batch: &[RecordInput]) -> String {
    db.record_batch(batch).unwrap_err().to_string()
}

/// The boundary: exactly `delta_max` fresh slots fits an empty delta; one more
/// can never fit, and is refused with nothing reserved or written.
#[test]
fn batch_at_delta_max_fits_and_one_over_is_refused() {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let max = db.delta_max();
    assert_eq!(max, DEFAULT_DELTA_MAX);
    let rids = db.record_batch(&inputs(0..max)).unwrap();
    assert_eq!(rids.len(), max);
    assert_eq!(row_count(&db), max as i64);

    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let err = db.record_batch(&inputs(0..max + 1)).unwrap_err();
    assert!(
        matches!(
            err,
            YantrikDbError::WriteExceedsDeltaCapacity { needed, max: m, .. }
                if needed == max + 1 && m == max
        ),
        "one over delta_max must be refused as non-retryable, got {err:?}"
    );
    assert_eq!(row_count(&db), 0);
    assert_eq!(
        db.delta_len(),
        0,
        "the refusal must not hold any reservation"
    );
    // The engine is untouched: a fitting batch still lands.
    db.record_batch(&inputs(0..max)).unwrap();
}

/// Ordinary backpressure is NOT this error: a batch that would fit an empty
/// delta but not the current one stays retryable, and the retry succeeds once
/// the delta drains.
#[test]
fn full_delta_stays_retryable_and_succeeds_after_drain() {
    // No compactor: the delta only drains when the test compacts it.
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let max = DEFAULT_DELTA_MAX;
    let mut next = 0usize;
    let mut fresh = |n: usize| {
        let batch = inputs(next..next + n);
        next += n;
        batch
    };

    // (occupied before, batch size): a full delta and a single record; a full
    // delta and a large batch; a partly full delta and a batch that overflows
    // it. Every batch fits an EMPTY delta, so every refusal must be retryable.
    for (occupied, size) in [(max, 1), (max, 200), (200, 100), (1, max)] {
        compact(&db);
        assert_eq!(db.delta_len(), 0);
        db.record_batch(&fresh(occupied)).unwrap();
        let batch = fresh(size);
        let err = db.record_batch(&batch).unwrap_err();
        assert!(
            matches!(err, YantrikDbError::Backpressure { .. }),
            "{size} fresh slots on a delta holding {occupied} must stay retryable              Backpressure, got {err:?}"
        );
        compact(&db);
        db.record_batch(&batch).unwrap_or_else(|e| {
            panic!("{size} after {occupied}: the retry must succeed after a drain: {e}")
        });
    }
}

/// The limit counts FRESH slots, not batch length: idempotent hits and
/// in-batch aliases reserve nothing, so a 300-item batch with 100 committed
/// duplicates needs 200 slots and lands.
#[test]
fn capacity_counts_fresh_slots_not_batch_length() {
    let keyed = |i: usize| {
        let mut r = input(i);
        r.idempotency_key = Some(format!("k-{i}"));
        r
    };
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let first: Vec<RecordInput> = (0..100).map(keyed).collect();
    let first_rids = db.record_batch(&first).unwrap();
    compact(&db);

    let mut batch: Vec<RecordInput> = (0..100).map(keyed).collect();
    batch.extend(inputs(100..300));
    let rids = db.record_batch(&batch).unwrap();
    assert_eq!(
        &rids[..100],
        &first_rids[..],
        "duplicates resolve to their rids"
    );
    assert_eq!(row_count(&db), 300);
}

// ── the same class on the single-record path: chunk windows ──

/// Embeds only the first `window` chars, so the engine's window probe finds a
/// window and long records are chunked (one delta slot per window).
struct TruncatingEmbedder {
    window: usize,
}

impl crate::types::Embedder for TruncatingEmbedder {
    fn embed(
        &self,
        text: &str,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        let seen = &text[..self.window.min(text.len())];
        let mut v = vec![0.0_f32; 256];
        for (i, b) in seen.bytes().enumerate() {
            v[(b as usize + i % 3) % 256] += 1.0;
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        Ok(v)
    }
    fn dim(&self) -> usize {
        256
    }
}

fn record_text(db: &YantrikDB, text: &str) -> crate::error::Result<String> {
    db.record_text(
        text,
        "episodic",
        0.5,
        0.0,
        604800.0,
        &empty_meta(),
        "default",
        0.8,
        "general",
        "user",
        None,
    )
}

/// A single record needs 1 + windows slots, reserved together. Under a delta
/// smaller than that it can never fit, and must say so instead of asking for a
/// retry; a correction that re-chunks is the same unit and gets the same answer.
#[test]
fn chunked_record_larger_than_delta_is_refused_not_backpressured() {
    let mut db = YantrikDB::new(":memory:", 256).unwrap();
    db.set_embedder(Box::new(TruncatingEmbedder { window: 400 }))
        .unwrap();
    db.detect_embedder_window().unwrap().expect("truncation");
    shrink_delta(&db, 4);

    let long = "the quick brown fox sits idle. ".repeat(80); // ~2,500 chars
    let windows = db.chunk_plan(&long).expect("long text is chunked").len();
    assert!(windows + 1 > 4, "the record must need more than 4 slots");

    let err = record_text(&db, &long).unwrap_err();
    match err {
        YantrikDbError::WriteExceedsDeltaCapacity { op, needed, max } => {
            assert_eq!(op, "record");
            assert_eq!(needed, windows + 1);
            assert_eq!(max, 4);
        }
        other => panic!("expected WriteExceedsDeltaCapacity, got {other:?}"),
    }
    assert_eq!(row_count(&db), 0);
    assert_eq!(
        db.delta_len(),
        0,
        "the refusal must not hold any reservation"
    );

    // A record that fits is unaffected, and so is a metadata-only correction.
    let rid = record_text(&db, "short").unwrap();
    compact(&db);

    // A text correction to the long text re-chunks: the same impossible unit.
    let err = db
        .correct(&rid, Some(&long), None, None, None, "grow")
        .unwrap_err();
    assert!(
        matches!(
            err,
            YantrikDbError::WriteExceedsDeltaCapacity { op: "correct", needed, max: 4 }
                if needed == windows + 1
        ),
        "a re-chunking correction that can never fit must be refused, got {err:?}"
    );
    db.correct(&rid, Some("still short"), None, None, None, "fits")
        .unwrap();
}
