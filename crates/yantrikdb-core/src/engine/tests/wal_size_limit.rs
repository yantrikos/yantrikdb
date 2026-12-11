//! Regression test for issue #299: under steady operation the WAL
//! file must stay bounded instead of keeping its high-water mark
//! for the life of the process.
//!
//! Shaped exactly like the diagnosis reproduction: one pinned read
//! snapshot (the read-pool pattern) makes the WAL grow without
//! bound despite `wal_autocheckpoint=1000`. `journal_size_limit`
//! cannot discard frames a pinned reader still needs, so the file
//! grows while the snapshot is held; but once the reader releases
//! and a checkpoint completes, the next writes reset the WAL and
//! SQLite truncates the file back to the limit. Verified against
//! plain SQLite first (the maintainer's independent reproduction
//! and the desk's): growth to 12.6MB while pinned, then exactly
//! 4,194,304 bytes under continued writes after release.

use super::*;

use std::path::PathBuf;

/// The journal_size_limit applied in `open()` (the engine/mod.rs
/// pragma batch): 4 MiB, one autocheckpoint band.
const JOURNAL_SIZE_LIMIT: u64 = 4_194_304;
/// Slack for frames in flight at the moment of measurement: the
/// probe observed at most the limit plus a few pages mid-cycle.
const CYCLE_SLACK: u64 = 4096 * 8;

fn wal_len(wal_path: &PathBuf) -> u64 {
    std::fs::metadata(wal_path).map(|m| m.len()).unwrap_or(0)
}

#[test]
fn wal_file_stays_bounded_by_journal_size_limit_under_steady_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal_limit.db");
    let path_str = path.to_str().unwrap().to_string();
    let wal_path = dir.path().join("wal_limit.db-wal");

    let db = YantrikDB::with_default(&path_str).unwrap();

    // The write connection carries the limit from open().
    let limit: i64 = db
        .conn()
        .query_row("PRAGMA journal_size_limit", [], |r| r.get(0))
        .unwrap();
    assert_eq!(limit as u64, JOURNAL_SIZE_LIMIT);

    // Scratch table written through the engine's write connection,
    // one ~3.5KB row per transaction: the diagnosis workload shape.
    db.conn()
        .execute_batch("CREATE TABLE wal_probe (payload TEXT NOT NULL)")
        .unwrap();
    let payload = "x".repeat(3500);
    let write_rows = |n: usize| {
        for _ in 0..n {
            db.conn()
                .execute(
                    "INSERT INTO wal_probe (payload) VALUES (?1)",
                    [&payload],
                )
                .unwrap();
        }
    };

    // Pin a read snapshot on a second connection: an open read
    // transaction, the read-pool pattern from the issue.
    let reader = rusqlite::Connection::open(&path).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    let seen: i64 = reader
        .query_row("SELECT COUNT(*) FROM wal_probe", [], |r| r.get(0))
        .unwrap();
    assert_eq!(seen, 0);

    // Sustained writes while the snapshot is pinned: the WAL must
    // grow well past the limit (the growth half of the diagnosis;
    // the limit cannot reclaim frames a live reader still needs).
    let mut rows = 0usize;
    while wal_len(&wal_path) < JOURNAL_SIZE_LIMIT * 3 && rows < 20_000 {
        write_rows(250);
        rows += 250;
    }
    let grown = wal_len(&wal_path);
    assert!(
        grown > JOURNAL_SIZE_LIMIT * 2,
        "pinned reader should let the WAL grow past 2x the limit, \
         grew to {grown} after {rows} rows"
    );

    // Release the snapshot and checkpoint: every frame is copied
    // back. At this instant the file may still show its high-water
    // mark; the bound lands as writes resume past the reset.
    reader.execute_batch("ROLLBACK").unwrap();
    drop(reader);
    let (busy, log, checkpointed): (i64, i64, i64) = db
        .conn()
        .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .unwrap();
    assert_eq!(busy, 0, "checkpoint must complete once the reader releases");
    assert_eq!(log, checkpointed, "every frame must be checkpointed");

    // Steady writes resume: the WAL resets and is truncated to the
    // limit, then stays bounded instead of ratcheting back up.
    write_rows(500);
    let after = wal_len(&wal_path);
    assert!(
        after <= JOURNAL_SIZE_LIMIT + CYCLE_SLACK,
        "WAL file must return to journal_size_limit under steady \
         writes after the reader releases: was {grown} while \
         pinned, still {after} after release + checkpoint + 500 \
         more rows (limit {JOURNAL_SIZE_LIMIT})"
    );
}
