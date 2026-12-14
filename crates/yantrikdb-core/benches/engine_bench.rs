use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use std::sync::Arc;
use std::time::Duration;
use yantrikdb::bench_utils::{query_embedding, seed_db_scaled, vec_seed_dim};
use yantrikdb::engine::materializer::{
    recommended_worker_count, spawn_all_workers, AllWorkerGuards,
};
use yantrikdb::error::YantrikDbError;
use yantrikdb::{RecordInput, YantrikDB};

// ── Bench harness discipline (post v0.7.18) ──────────────────────────
//
// Every bench MUST spawn the materializer + compactor workers via
// `spawn_all_workers`, otherwise `db.record()` saturates the in-memory
// delta tier at `delta_max=256` during warm-up and the harness panics
// (see materializer.rs comment block on the CT 132 wedge).
//
// Writers inside `b.iter()` also need to tolerate transient `Backpressure`
// — at criterion's hot-loop iteration rate (microsecond record latency),
// the compactor cycle (~5-20ms) cannot keep up indefinitely, so peaks
// will see `Backpressure { retry_after_ms }` and the bench retries after
// sleeping. This means measured latency is *sustained throughput under
// saturation*, not pure cold-path latency. That is the production-honest
// number — callers experience backpressure too. Pure cold-path latency
// requires a separate bench shape (iter_batched fresh-db per closure)
// and can be added in a follow-up.

fn vec_seed(seed: f32, dim: usize) -> Vec<f32> {
    let raw: Vec<f32> = (0..dim).map(|i| (seed + i as f32) * 0.1).collect();
    let norm: f32 = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
    raw.iter().map(|x| x / norm).collect()
}

fn open_db_with_workers(dim: usize) -> (Arc<YantrikDB>, AllWorkerGuards) {
    let db = Arc::new(YantrikDB::new(":memory:", dim).unwrap());
    let workers = spawn_all_workers(&db, recommended_worker_count());
    (db, workers)
}

#[allow(clippy::too_many_arguments)]
fn record_or_wait(
    db: &YantrikDB,
    text: &str,
    memory_type: &str,
    importance: f64,
    valence: f64,
    half_life: f64,
    metadata: &serde_json::Value,
    embedding: &[f32],
    namespace: &str,
    certainty: f64,
    domain: &str,
    source: &str,
    emotional_state: Option<&str>,
) -> String {
    loop {
        match db.record(
            text,
            memory_type,
            importance,
            valence,
            half_life,
            metadata,
            embedding,
            namespace,
            certainty,
            domain,
            source,
            emotional_state,
        ) {
            Ok(rid) => return rid,
            Err(YantrikDbError::Backpressure { retry_after_ms, .. }) => {
                std::thread::sleep(Duration::from_millis(retry_after_ms.max(1)));
            }
            Err(e) => panic!("bench record failed: {e}"),
        }
    }
}

/// Writes in parts of at most `delta_max` records, as a client must: one
/// batch reserves all its vector slots at once, so a larger one can never
/// fit and is refused with `WriteExceedsDeltaCapacity` (#415). The 500- and
/// 1,000-record benches therefore measure two or four calls.
fn record_batch_or_wait(db: &YantrikDB, inputs: &[RecordInput]) -> Vec<String> {
    let mut rids = Vec::with_capacity(inputs.len());
    for part in inputs.chunks(db.delta_max().max(1)) {
        loop {
            match db.record_batch(part) {
                Ok(r) => {
                    rids.extend(r);
                    break;
                }
                Err(YantrikDbError::Backpressure { retry_after_ms, .. }) => {
                    std::thread::sleep(Duration::from_millis(retry_after_ms.max(1)));
                }
                Err(e) => panic!("bench record_batch failed: {e}"),
            }
        }
    }
    rids
}

fn seed_db(db: &YantrikDB, n: usize, dim: usize) {
    let meta = serde_json::json!({});
    for i in 0..n {
        let emb = vec_seed(i as f32 * 0.37, dim);
        record_or_wait(
            db,
            &format!("Memory number {} about topic {}", i, i % 10),
            if i % 2 == 0 { "episodic" } else { "semantic" },
            0.3 + (i % 7) as f64 * 0.1,
            (i % 5) as f64 * 0.2 - 0.4,
            604800.0,
            &meta,
            &emb,
            "default",
            0.8,
            "general",
            "user",
            None,
        );
    }
}

fn bench_record(c: &mut Criterion) {
    let dim = 64;
    let (db, _workers) = open_db_with_workers(dim);
    let meta = serde_json::json!({});
    let mut i = 0u64;

    c.bench_function("record", |b| {
        b.iter(|| {
            let emb = vec_seed(i as f32 * 0.37 + 10000.0, dim);
            record_or_wait(
                &db,
                black_box(&format!("bench record {}", i)),
                "episodic",
                0.5,
                0.0,
                604800.0,
                &meta,
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            );
            i += 1;
        })
    });
}

fn bench_recall(c: &mut Criterion) {
    let dim = 64;
    let mut group = c.benchmark_group("recall");

    for &n in &[100, 500, 1000] {
        let (db, _workers) = open_db_with_workers(dim);
        seed_db(&db, n, dim);
        let query = vec_seed(999.0, dim);

        group.bench_with_input(BenchmarkId::new("top10", n), &n, |b, _| {
            b.iter(|| {
                db.recall(
                    black_box(&query),
                    10,
                    None,
                    None,
                    false,
                    false,
                    None,
                    false,
                    None,
                    None,
                    None,
                    None,
                    None,
                    false,
                    None, // event_after (#149)
                    None, // event_before (#149)
                )
                .unwrap()
            })
        });
    }
    group.finish();
}

fn bench_get(c: &mut Criterion) {
    let dim = 64;
    let (db, _workers) = open_db_with_workers(dim);
    let meta = serde_json::json!({});
    let rid = record_or_wait(
        &db,
        "lookup target",
        "episodic",
        0.5,
        0.0,
        604800.0,
        &meta,
        &vec_seed(1.0, dim),
        "default",
        0.8,
        "general",
        "user",
        None,
    );

    c.bench_function("get", |b| b.iter(|| db.get(black_box(&rid)).unwrap()));
}

fn bench_stats(c: &mut Criterion) {
    let dim = 64;
    let (db, _workers) = open_db_with_workers(dim);
    seed_db(&db, 100, dim);

    c.bench_function("stats_100", |b| b.iter(|| db.stats(None).unwrap()));
}

fn bench_relate(c: &mut Criterion) {
    let dim = 64;
    let (db, _workers) = open_db_with_workers(dim);
    seed_db(&db, 100, dim);
    let mut i = 0u64;

    c.bench_function("relate", |b| {
        b.iter(|| {
            db.relate(
                &format!("entity_{}", i),
                &format!("entity_{}", i + 1),
                "related_to",
                1.0,
            )
            .unwrap();
            i += 1;
        })
    });
}

fn bench_decay(c: &mut Criterion) {
    let dim = 64;
    let (db, _workers) = open_db_with_workers(dim);
    seed_db(&db, 100, dim);

    c.bench_function("decay_100", |b| {
        b.iter(|| db.decay(black_box(0.01)).unwrap())
    });
}

fn bench_bulk_insert(c: &mut Criterion) {
    let dim = 64;
    let meta = serde_json::json!({});

    c.bench_function("bulk_insert_500", |b| {
        b.iter(|| {
            let (db, _workers) = open_db_with_workers(dim);
            for i in 0..500 {
                let emb = vec_seed(i as f32 * 0.37, dim);
                record_or_wait(
                    &db,
                    &format!("bulk {}", i),
                    "episodic",
                    0.5,
                    0.0,
                    604800.0,
                    &meta,
                    &emb,
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                );
            }
        })
    });
}

fn bench_record_batch(c: &mut Criterion) {
    let dim = 64;

    c.bench_function("record_batch_500", |b| {
        b.iter(|| {
            let (db, _workers) = open_db_with_workers(dim);
            let inputs: Vec<RecordInput> = (0..500)
                .map(|i| RecordInput {
                    created_at: None,
                    idempotency_key: None,
                    text: format!("batch memory {i}"),
                    memory_type: "episodic".to_string(),
                    importance: 0.5,
                    valence: 0.0,
                    half_life: 604800.0,
                    metadata: serde_json::json!({}),
                    embedding: vec_seed(i as f32 * 0.37, dim),
                    namespace: "default".to_string(),
                    certainty: 0.8,
                    domain: "general".to_string(),
                    source: "user".to_string(),
                    emotional_state: None,
                })
                .collect();
            record_batch_or_wait(&db, black_box(&inputs));
        })
    });
}

fn bench_archive(c: &mut Criterion) {
    let dim = 64;

    c.bench_function("archive", |b| {
        b.iter_batched(
            || {
                // Setup: create a DB with workers + one hot memory
                let (db, workers) = open_db_with_workers(dim);
                let emb = vec_seed(42.0, dim);
                let rid = record_or_wait(
                    &db,
                    "archive target",
                    "episodic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &emb,
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                );
                (db, workers, rid)
            },
            |(db, _workers, rid)| {
                db.archive(black_box(&rid)).unwrap();
            },
            criterion::BatchSize::SmallInput,
        )
    });
}

fn bench_hydrate(c: &mut Criterion) {
    let dim = 64;

    c.bench_function("hydrate", |b| {
        b.iter_batched(
            || {
                // Setup: create a DB with workers + one archived memory
                let (db, workers) = open_db_with_workers(dim);
                let emb = vec_seed(42.0, dim);
                let rid = record_or_wait(
                    &db,
                    "hydrate target",
                    "episodic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &emb,
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                );
                db.archive(&rid).unwrap();
                (db, workers, rid)
            },
            |(db, _workers, rid)| {
                db.hydrate(black_box(&rid)).unwrap();
            },
            criterion::BatchSize::SmallInput,
        )
    });
}

fn bench_evict(c: &mut Criterion) {
    let dim = 64;

    c.bench_function("evict_500_to_200", |b| {
        b.iter(|| {
            let (db, _workers) = open_db_with_workers(dim);
            seed_db(&db, 500, dim);
            db.evict(black_box(200)).unwrap();
        })
    });
}

fn bench_recall_scaled(c: &mut Criterion) {
    let dim = 64;
    let mut group = c.benchmark_group("recall_scaled");

    for &n in &[100, 1000, 5000] {
        let (db, _workers) = open_db_with_workers(dim);
        seed_db(&db, n, dim);
        let query = vec_seed(999.0, dim);

        group.bench_with_input(BenchmarkId::new("top10", n), &n, |b, _| {
            b.iter(|| {
                db.recall(
                    black_box(&query),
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
                    None,
                    false,
                    None, // event_after (#149)
                    None, // event_before (#149)
                )
                .unwrap()
            })
        });
    }
    group.finish();
}

// ── Scaled benchmarks (dim=384, larger DB sizes) ──

fn bench_recall_dim_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("recall_dim_comparison");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));

    for &dim in &[64, 384] {
        for &n in &[1000, 10_000] {
            let (db, _workers) = open_db_with_workers(dim);
            seed_db_scaled(&db, n, dim, false);
            let query = query_embedding(dim);

            group.bench_with_input(
                BenchmarkId::new(format!("dim{}_top10", dim), n),
                &n,
                |b, _| {
                    b.iter(|| {
                        db.recall(
                            black_box(&query),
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
                            None,
                            false,
                            None, // event_after (#149)
                            None, // event_before (#149)
                        )
                        .unwrap()
                    })
                },
            );
        }
    }
    group.finish();
}

fn bench_recall_100k(c: &mut Criterion) {
    let dim = 384;
    let n = 100_000;
    let mut group = c.benchmark_group("recall_100k");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(60));
    group.warm_up_time(Duration::from_secs(5));

    eprintln!("Seeding 100K memories at dim=384 (this takes a while)...");
    let (db, _workers) = open_db_with_workers(dim);
    seed_db_scaled(&db, n, dim, false);
    let query = query_embedding(dim);
    eprintln!("Seeding complete.");

    for &top_k in &[10, 50] {
        group.bench_with_input(BenchmarkId::new("no_graph", top_k), &top_k, |b, &k| {
            b.iter(|| {
                db.recall(
                    black_box(&query),
                    k,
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
                    None,
                    false,
                    None, // event_after (#149)
                    None, // event_before (#149)
                )
                .unwrap()
            })
        });
    }
    group.finish();
}

fn bench_recall_with_graph(c: &mut Criterion) {
    let dim = 384;
    let mut group = c.benchmark_group("recall_with_graph");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for &n in &[1000, 10_000] {
        let (db, _workers) = open_db_with_workers(dim);
        seed_db_scaled(&db, n, dim, true);
        let query = query_embedding(dim);

        group.bench_with_input(BenchmarkId::new("graph_expand", n), &n, |b, _| {
            b.iter(|| {
                db.recall(
                    black_box(&query),
                    10,
                    None,
                    None,
                    false,
                    true,
                    Some("Memory about Entity_5 involving Entity_10"),
                    true,
                    None,
                    None,
                    None,
                    None,
                    None,
                    false,
                    None, // event_after (#149)
                    None, // event_before (#149)
                )
                .unwrap()
            })
        });

        group.bench_with_input(BenchmarkId::new("no_graph", n), &n, |b, _| {
            b.iter(|| {
                db.recall(
                    black_box(&query),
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
                    None,
                    false,
                    None, // event_after (#149)
                    None, // event_before (#149)
                )
                .unwrap()
            })
        });
    }
    group.finish();
}

fn bench_reinforce_overhead(c: &mut Criterion) {
    let dim = 384;
    let n = 10_000;
    let mut group = c.benchmark_group("reinforce_overhead");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));

    let (db_with, _workers_with) = open_db_with_workers(dim);
    let (db_without, _workers_without) = open_db_with_workers(dim);
    seed_db_scaled(&db_with, n, dim, false);
    seed_db_scaled(&db_without, n, dim, false);
    let query = query_embedding(dim);

    group.bench_function("with_reinforce", |b| {
        b.iter(|| {
            db_with
                .recall(
                    black_box(&query),
                    10,
                    None,
                    None,
                    false,
                    false,
                    None,
                    false,
                    None,
                    None,
                    None,
                    None,
                    None,
                    false,
                    None, // event_after (#149)
                    None, // event_before (#149)
                )
                .unwrap()
        })
    });

    group.bench_function("without_reinforce", |b| {
        b.iter(|| {
            db_without
                .recall(
                    black_box(&query),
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
                    None,
                    false,
                    None, // event_after (#149)
                    None, // event_before (#149)
                )
                .unwrap()
        })
    });

    group.finish();
}

fn bench_record_scaled(c: &mut Criterion) {
    let dim = 384;
    let mut group = c.benchmark_group("record_scaled");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(10));

    for &existing in &[0, 1000, 10_000] {
        let (db, _workers) = open_db_with_workers(dim);
        if existing > 0 {
            seed_db_scaled(&db, existing, dim, false);
        }
        let meta = serde_json::json!({});
        let mut i = 0u64;

        group.bench_with_input(
            BenchmarkId::new("single_dim384", existing),
            &existing,
            |b, _| {
                b.iter(|| {
                    let emb = vec_seed_dim(i as f32 * 0.37 + 100000.0, dim);
                    record_or_wait(
                        &db,
                        black_box(&format!("bench scaled record {}", i)),
                        "episodic",
                        0.5,
                        0.0,
                        604800.0,
                        &meta,
                        &emb,
                        "default",
                        0.8,
                        "general",
                        "user",
                        None,
                    );
                    i += 1;
                })
            },
        );
    }
    group.finish();
}

fn bench_record_batch_scaled(c: &mut Criterion) {
    let dim = 384;
    let mut group = c.benchmark_group("record_batch_scaled");
    group.sample_size(10);

    for &batch_size in &[100, 500, 1000] {
        group.bench_with_input(
            BenchmarkId::new("batch_dim384", batch_size),
            &batch_size,
            |b, &bs| {
                b.iter(|| {
                    let (db, _workers) = open_db_with_workers(dim);
                    let inputs: Vec<RecordInput> = (0..bs)
                        .map(|i| RecordInput {
                            created_at: None,
                            idempotency_key: None,
                            text: format!("batch memory {i}"),
                            memory_type: "episodic".to_string(),
                            importance: 0.5,
                            valence: 0.0,
                            half_life: 604800.0,
                            metadata: serde_json::json!({}),
                            embedding: vec_seed_dim(i as f32 * 0.37, dim),
                            namespace: "default".to_string(),
                            certainty: 0.8,
                            domain: "general".to_string(),
                            source: "user".to_string(),
                            emotional_state: None,
                        })
                        .collect();
                    record_batch_or_wait(&db, black_box(&inputs));
                })
            },
        );
    }
    group.finish();
}

fn bench_recall_as_of(c: &mut Criterion) {
    let dim = 64;
    let mut group = c.benchmark_group("recall_as_of");

    for &n in &[100, 500, 1000] {
        let (db, _workers) = open_db_with_workers(dim);
        seed_db(&db, n, dim);
        // As-of point sits between seeding and the corrections below, so
        // one hit in five must roll back — a realistic mixture.
        std::thread::sleep(Duration::from_millis(5));
        let as_of = crate_now_minus_epsilon() + 0.001;
        std::thread::sleep(Duration::from_millis(5));
        let rids: Vec<String> = db
            .list_records(None, None, None, None, None, None, n, "asc")
            .unwrap()
            .0
            .into_iter()
            .map(|m| m.rid)
            .collect();
        let generation = db.search_generation();
        for (i, rid) in rids.iter().enumerate() {
            if i % 5 == 0 {
                let emb = vec_seed(i as f32 * 0.37 + 0.01, dim);
                db.correct_with_embedding(
                    rid,
                    Some(&format!("Corrected memory number {i}")),
                    &emb,
                    generation,
                    None,
                    None,
                    None,
                    "bench correction",
                )
                .unwrap();
            }
        }
        let query = vec_seed(999.0, dim);

        group.bench_with_input(BenchmarkId::new("top10", n), &n, |b, _| {
            b.iter(|| {
                db.recall_as_of(black_box(&query), 10, black_box(as_of), None, None)
                    .unwrap()
            })
        });
        // Baseline on the same data for direct comparison in the report.
        group.bench_with_input(BenchmarkId::new("plain_recall_top10", n), &n, |b, _| {
            b.iter(|| {
                db.recall(
                    black_box(&query),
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
                    None,
                    false,
                    None, // event_after (#149)
                    None, // event_before (#149)
                )
                .unwrap()
            })
        });
    }
    group.finish();
}

/// A timestamp just before "now": every seeded record exists, every
/// correction applied after it must roll back.
fn crate_now_minus_epsilon() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
        - 0.001
}

criterion_group!(
    benches,
    bench_record,
    bench_get,
    bench_stats,
    bench_relate,
    bench_decay,
    bench_recall,
    bench_recall_as_of,
    bench_bulk_insert,
    bench_record_batch,
    bench_archive,
    bench_hydrate,
    bench_evict,
    bench_recall_scaled,
);

criterion_group! {
    name = scaled_benches;
    config = Criterion::default()
        .sample_size(10)
        .measurement_time(Duration::from_secs(30));
    targets =
        bench_recall_dim_comparison,
        bench_recall_100k,
        bench_recall_with_graph,
        bench_reinforce_overhead,
        bench_record_scaled,
        bench_record_batch_scaled
}

criterion_main!(benches, scaled_benches);
