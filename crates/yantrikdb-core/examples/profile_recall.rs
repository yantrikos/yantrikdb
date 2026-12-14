//! Profiling binary for recall() at 100K / 1M scale.
//!
//! Run: cargo run --example profile_recall --release
//!
//! Stage times come from the one recall pipeline's own timers (the
//! explain report's `stage_ms`), not from a profiled copy of it.
//!
//! Environment variables:
//!   PROFILE_N=100000       Number of memories (default: 100000)
//!   PROFILE_DIM=384        Embedding dimension (default: 384)
//!   PROFILE_ITERS=10       Recall iterations (default: 10)
//!   PROFILE_TOP_K=10       top_k for recall (default: 10)
//!   PROFILE_GRAPH=1        Enable graph expansion (default: 0)

fn main() {
    use std::collections::BTreeMap;
    use std::time::Instant;
    use yantrikdb::bench_utils::{query_embedding, seed_db_scaled};
    use yantrikdb::YantrikDB;

    let n: usize = std::env::var("PROFILE_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100_000);
    let dim: usize = std::env::var("PROFILE_DIM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(384);
    let iters: usize = std::env::var("PROFILE_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let top_k: usize = std::env::var("PROFILE_TOP_K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let with_graph: bool = std::env::var("PROFILE_GRAPH")
        .ok()
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(0)
        != 0;

    println!("=== YantrikDB Recall Profiling ===");
    println!("N={n}, dim={dim}, iters={iters}, top_k={top_k}, graph={with_graph}");
    println!();

    // Estimate memory usage
    let emb_bytes = n * dim * 4;
    println!(
        "Estimated embedding storage: {:.1} MB",
        emb_bytes as f64 / 1_048_576.0
    );
    println!();

    // Seed database
    println!("Seeding database...");
    let t_seed = Instant::now();
    let db = YantrikDB::new(":memory:", dim).unwrap();
    seed_db_scaled(&db, n, dim, with_graph);
    let seed_secs = t_seed.elapsed().as_secs_f64();
    println!(
        "  Seeded {n} memories in {seed_secs:.1}s ({:.0} records/sec)",
        n as f64 / seed_secs
    );
    println!();

    // Run recall iterations with explain on: each report carries the
    // per-stage wall time of that call.
    let query = query_embedding(dim);
    let query_text = if with_graph {
        Some("Memory about Entity_5 involving Entity_10")
    } else {
        None
    };

    let mut all_stages: Vec<BTreeMap<String, f64>> = Vec::with_capacity(iters);
    for i in 0..iters {
        let (results, explain) = db
            .recall_explained(
                &query, top_k, None, None, false, with_graph, query_text, false, None, None, None,
                None, None, false, None, None,
            )
            .unwrap();
        let s = &explain.stage_ms;
        println!(
            "  iter {:>2}: total={:>8.2}ms  vec={:>7.2}ms  fallback={:>7.2}ms  fts={:>7.2}ms  graph={:>7.2}ms  hydrate={:>6.2}ms  results={}",
            i,
            s["total"],
            s["vector_search"],
            s["importance_fallback"],
            s["fts"],
            s["graph"],
            s["hydrate"],
            results.len(),
        );
        all_stages.push(explain.stage_ms);
    }

    println!();
    println!("=== Stage Summary (ms) ===");
    println!(
        "{:<20} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "Stage", "Mean", "Median", "Min", "Max", "Share"
    );
    println!("{}", "-".repeat(64));
    let mean_total = all_stages.iter().map(|s| s["total"]).sum::<f64>() / iters as f64;
    let keys: Vec<String> = all_stages
        .first()
        .map(|s| s.keys().cloned().collect())
        .unwrap_or_default();
    for key in keys {
        let mut vals: Vec<f64> = all_stages.iter().map(|s| s[&key]).collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let share = if mean_total > 0.0 {
            mean / mean_total * 100.0
        } else {
            0.0
        };
        println!(
            "{:<20} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>6.1}%",
            key,
            mean,
            vals[vals.len() / 2],
            vals[0],
            vals[vals.len() - 1],
            share
        );
    }

    println!();
    let stats = db.stats(None).unwrap();
    println!("=== Database Stats ===");
    println!("  Active memories: {}", stats.active_memories);
    println!("  Entities: {}", stats.entities);
    println!("  Edges: {}", stats.edges);
    println!("  Operations: {}", stats.operations);
    println!("  Scoring cache entries: {}", stats.scoring_cache_entries);
    println!("  Vec index entries: {}", stats.vec_index_entries);
    println!(
        "  Recalls timed since boot: {}",
        stats.recall_stage_calls_since_boot
    );
}
