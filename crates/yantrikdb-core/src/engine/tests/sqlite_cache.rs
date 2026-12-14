//! Item 1 (2026-12 perf plan): the engine sizes SQLite's page cache and
//! memory-mapped window on the write connection AND every read-pool
//! connection, from `tuning().sqlite_cache_mb` / `sqlite_mmap_mb`. Before
//! this the engine set neither, so a 1 GB store ran on SQLite's 2 MB
//! default cache.

use super::*;

fn cache_kib(conn: &rusqlite::Connection) -> i64 {
    conn.query_row("PRAGMA cache_size", [], |r| r.get(0))
        .unwrap()
}

fn mmap_bytes(conn: &rusqlite::Connection) -> i64 {
    conn.query_row("PRAGMA mmap_size", [], |r| r.get(0))
        .unwrap()
}

#[test]
fn every_connection_carries_the_tuned_cache_and_mmap() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cache.db");
    let db = YantrikDB::new(path.to_str().unwrap(), 8).unwrap();
    let t = crate::base::tuning::tuning();

    let want_cache = if t.sqlite_cache_mb > 0 {
        -(t.sqlite_cache_mb as i64 * 1024)
    } else {
        cache_kib(&rusqlite::Connection::open_in_memory().unwrap())
    };
    let want_mmap = t.sqlite_mmap_mb as i64 * 1024 * 1024;

    {
        let w = db.conn();
        assert_eq!(cache_kib(&w), want_cache, "write connection cache");
        // SQLite clamps mmap_size to its compile-time maximum; never above.
        let got = mmap_bytes(&w);
        assert!(
            got <= want_mmap && (want_mmap == 0) == (got == 0),
            "mmap {got}"
        );
    }

    assert!(!db.read_conns.is_empty(), "file store has a read pool");
    for rc in &db.read_conns {
        let rc = rc.lock();
        assert_eq!(cache_kib(&rc), want_cache, "read-pool connection cache");
        let got = mmap_bytes(&rc);
        assert!(
            got <= want_mmap && (want_mmap == 0) == (got == 0),
            "mmap {got}"
        );
    }
}

#[test]
fn in_memory_databases_keep_sqlite_defaults() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let default_cache = cache_kib(&rusqlite::Connection::open_in_memory().unwrap());
    assert_eq!(cache_kib(&db.conn()), default_cache);
}
