//! `stats()` (and so `think()`, which calls it twice) must not take the
//! graph-index read lock twice.
//!
//! `parking_lot::RwLock` is task-fair: once a writer is waiting, new readers
//! block, even when the waiting thread already holds a read guard. The
//! `Stats` struct literal used to read `graph_index.read().entity_count()`
//! and `graph_index.read().edge_count()` as two fields; a guard in a struct
//! literal lives until the end of the whole expression, so the first guard
//! was still held when the second read was requested. A materializer that
//! asked for the write lock between the two (`apply_materialize_record_post`
//! links entities under `graph_index.write()`) waited for the first guard
//! while the second read waited for it: both threads blocked forever. Seen as
//! permanent hangs inside `stats()` and `think()`. The literal also held its
//! `scoring_cache.read()` guard through the stuck read, so with `stats()` on
//! another thread the next `record()` hung as well, in `cache_insert`
//! waiting for `scoring_cache.write()` while it held the write connection.
//!
//! The writer below stands in for the materializer: it takes the write lock,
//! holds it briefly so the stats thread queues behind it, releases it and
//! asks for it again at once. Before the fix the stats thread deadlocked on
//! the first or second call; after it, every call returns.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

const CALLS: usize = 200;
const DEADLINE: Duration = Duration::from_secs(60);

/// Runs `call` CALLS times on one thread while another thread keeps
/// requesting `graph_index.write()`. Panics if the calls do not finish
/// within DEADLINE (the threads of a deadlocked run are leaked, blocked).
fn run_against_graph_writer(call: fn(&YantrikDB)) {
    let db = Arc::new(YantrikDB::new(":memory:", 8).unwrap());
    let stop = Arc::new(AtomicBool::new(false));

    let writer = {
        let db = Arc::clone(&db);
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                let _gi = db.graph_index.write();
                std::thread::sleep(Duration::from_micros(200));
            }
        })
    };

    let (tx, rx) = mpsc::channel();
    {
        let db = Arc::clone(&db);
        std::thread::spawn(move || {
            for _ in 0..CALLS {
                call(&db);
            }
            let _ = tx.send(());
        });
    }

    let finished = rx.recv_timeout(DEADLINE).is_ok();
    stop.store(true, Ordering::SeqCst);
    assert!(
        finished,
        "{CALLS} calls did not finish in {DEADLINE:?} against a graph_index writer: \
         a read guard is held while a second read of the same lock is requested"
    );
    writer.join().unwrap();
}

#[test]
fn stats_does_not_deadlock_against_a_graph_index_writer() {
    run_against_graph_writer(|db| {
        db.stats(None).unwrap();
    });
}

#[test]
fn think_does_not_deadlock_against_a_graph_index_writer() {
    run_against_graph_writer(|db| {
        db.think(&crate::types::ThinkConfig {
            run_pattern_mining: false,
            run_personality: false,
            ..Default::default()
        })
        .unwrap();
    });
}
