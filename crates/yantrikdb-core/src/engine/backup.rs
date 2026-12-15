//! Native online backup (#439).
//!
//! The engine owns the WAL-safe snapshot contract; hosts should not copy
//! database/WAL files themselves. `backup(dest)` takes a consistent
//! `VACUUM INTO` snapshot while the engine is open (WAL included), validates
//! the resulting single-file store (`quick_check(1)` + required meta), converts
//! it to rollback-journal mode (no `-wal`/`-shm` sidecars), and installs it
//! atomically at a destination that must not already exist.
//!
//! Operational bounds (documented, not hidden):
//! - `VACUUM INTO` holds the engine's writer mutex for the whole snapshot, so
//!   writes block for a duration proportional to the database size; reads via
//!   the read pool can continue. There is no timeout or cancellation.
//! - A complete snapshot plus the destination needs roughly 2x the database
//!   size free on the destination filesystem; ENOSPC aborts and cleans the
//!   private temp directory, leaving `dest` absent.
//! - Requires SQLite >= 3.27 for `VACUUM INTO` (the bundled library version is
//!   recorded in `BackupReport.sqlite_version`).
//! - The destination filesystem must support hard links inside one directory
//!   (no rename fallback: an existing destination is never overwritten).
//! - The snapshot is flushed (`sync_all`) before installation and the parent
//!   directory is synced on Unix after the hard link; directory fsync is not
//!   available on Windows, so do not claim power-loss durability there.
//! - Unix snapshot files are created in a 0700 temp directory and installed
//!   with mode 0600 because they contain the full memory content.
//!
//! Restore is deliberately a separate, offline-only contribution. This module
//! never opens, replaces, or validates a live store for restore.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::engine::YantrikDB;
use crate::error::{Result, YantrikDbError};

/// Result of a successful native backup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupReport {
    /// Final path of the snapshot (not the temporary file).
    pub path: String,
    /// Size of the final single-file snapshot in bytes.
    pub bytes: u64,
    /// SQLite library version used to read/validate the snapshot.
    pub sqlite_version: String,
    /// Schema version recorded in the snapshot's `meta` table.
    pub schema_version: i64,
    /// Embedder dimension recorded in the snapshot's `meta` table.
    pub embedder_dim: usize,
    /// Embedder name recorded in the snapshot, if any.
    pub embedder_name: Option<String>,
    /// Embedder digest recorded in the snapshot, if any.
    pub embedder_digest: Option<String>,
    /// Result of `PRAGMA quick_check(1)` on the snapshot (`"ok"`).
    pub integrity: String,
}

impl YantrikDB {
    /// Create an online, WAL-safe single-file backup at `dest_path`.
    ///
    /// Contract:
    /// - the engine may stay open; the snapshot includes committed writes that
    ///   currently live only in the WAL (`VACUUM INTO` on the engine connection);
    /// - `dest_path` must not exist — an existing file is never overwritten and
    ///   returns `BackupDestinationExists`;
    /// - the snapshot is written to a sibling temp file, validated (`quick_check`
    ///   == `"ok"`, required meta readable, journal_mode switched to DELETE, no
    ///   sidecars), then installed at `dest_path`; failures clean the temp file;
    /// - the returned report describes the installed snapshot, not the live
    ///   connection state;
    /// - restore is a separate offline API and is not triggered or implied here.
    pub fn backup(&self, dest_path: &str) -> Result<BackupReport> {
        if dest_path.trim().is_empty() {
            return Err(YantrikDbError::InvalidInput(
                "backup destination path is empty".to_string(),
            ));
        }
        let dest = PathBuf::from(dest_path);
        if dest.exists() {
            return Err(YantrikDbError::BackupDestinationExists {
                path: dest_path.to_string(),
            });
        }
        let file_name = dest
            .file_name()
            .ok_or_else(|| {
                YantrikDbError::InvalidInput(format!(
                    "backup destination has no file name: {dest_path}"
                ))
            })?
            .to_string_lossy()
            .to_string();
        let parent = dest.parent().unwrap_or_else(|| Path::new("."));
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| YantrikDbError::BackupFailed {
                path: dest_path.to_string(),
                reason: format!("cannot create parent directory: {e}"),
            })?;
        }
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_dir = parent.join(format!(".{file_name}.tmp-{}-{nonce}", std::process::id()));
        let tmp_db = tmp_dir.join("snapshot.db");
        let cleanup = || {
            let _ = fs::remove_dir_all(&tmp_dir);
            let _ = fs::remove_file(&tmp_db);
        };

        let result = (|| -> Result<BackupReport> {
            // A private directory (0700) keeps SQLite's initially umask-wide
            // output unreadable to other users until we chmod it to 0600.
            let mut dir_builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                dir_builder.mode(0o700);
            }
            dir_builder
                .create(&tmp_dir)
                .map_err(|e| YantrikDbError::BackupFailed {
                    path: dest_path.to_string(),
                    reason: format!("cannot create private temp directory: {e}"),
                })?;

            {
                let conn = self.conn();
                conn.execute(
                    "VACUUM INTO ?1",
                    params![tmp_db.to_string_lossy().to_string()],
                )
                .map_err(|e| {
                    if e.to_string().contains("output file already exists") {
                        YantrikDbError::BackupDestinationExists {
                            path: dest_path.to_string(),
                        }
                    } else {
                        YantrikDbError::Database(e)
                    }
                })?;
            }

            let snap = Connection::open(&tmp_db)?;
            snap.pragma_update(None, "synchronous", "FULL")?;
            snap.pragma_update(None, "journal_mode", "DELETE")?;
            let integrity: String = snap.query_row("PRAGMA quick_check(1)", [], |r| r.get(0))?;
            if integrity != "ok" {
                return Err(YantrikDbError::BackupFailed {
                    path: dest_path.to_string(),
                    reason: format!("snapshot quick_check returned {integrity:?}"),
                });
            }
            let sqlite_version: String =
                snap.query_row("SELECT sqlite_version()", [], |r| r.get(0))?;
            let meta = |key: &str| -> Result<Option<String>> {
                Ok(snap
                    .query_row("SELECT value FROM meta WHERE key = ?1", params![key], |r| {
                        r.get::<_, String>(0)
                    })
                    .optional()?)
            };
            let schema_version = match meta("schema_version")? {
                Some(v) => v.parse::<i64>().map_err(|e| YantrikDbError::BackupFailed {
                    path: dest_path.to_string(),
                    reason: format!("snapshot schema_version is not an integer: {e}"),
                })?,
                None => {
                    return Err(YantrikDbError::BackupFailed {
                        path: dest_path.to_string(),
                        reason: "snapshot has no meta.schema_version".to_string(),
                    })
                }
            };
            let embedder_dim = match meta("embedder_dim")? {
                Some(v) => v
                    .parse::<usize>()
                    .map_err(|e| YantrikDbError::BackupFailed {
                        path: dest_path.to_string(),
                        reason: format!("snapshot embedder_dim is not an integer: {e}"),
                    })?,
                None => self.embedding_dim,
            };
            let embedder_name = meta("embedder_name")?;
            let embedder_digest = meta("embedder_digest")?;
            drop(snap);
            for suffix in ["-wal", "-shm"] {
                let _ = fs::remove_file(format!("{}{suffix}", tmp_db.display()));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&tmp_db, fs::Permissions::from_mode(0o600)).map_err(|e| {
                    YantrikDbError::BackupFailed {
                        path: dest_path.to_string(),
                        reason: format!("cannot restrict snapshot permissions: {e}"),
                    }
                })?;
            }
            // Flush the snapshot bytes before it can become visible at dest.
            fs::File::open(&tmp_db)
                .and_then(|f| f.sync_all())
                .map_err(|e| YantrikDbError::BackupFailed {
                    path: dest_path.to_string(),
                    reason: format!("cannot sync snapshot file: {e}"),
                })?;
            let bytes = fs::metadata(&tmp_db)
                .map_err(|e| YantrikDbError::BackupFailed {
                    path: dest_path.to_string(),
                    reason: format!("cannot read temporary snapshot size: {e}"),
                })?
                .len();
            if dest.exists() {
                return Err(YantrikDbError::BackupDestinationExists {
                    path: dest_path.to_string(),
                });
            }
            // hard_link is an atomic no-overwrite install on one filesystem;
            // there is deliberately no rename fallback (rename overwrites).
            match Self::install_snapshot_no_replace(&tmp_db, &dest) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    return Err(YantrikDbError::BackupDestinationExists {
                        path: dest_path.to_string(),
                    });
                }
                Err(e) => {
                    return Err(YantrikDbError::BackupFailed {
                        path: dest_path.to_string(),
                        reason: format!("cannot install snapshot (no-overwrite hard link): {e}"),
                    });
                }
            }
            if let Err(e) = Self::sync_directory(parent) {
                let _ = fs::remove_file(&dest);
                return Err(YantrikDbError::BackupFailed {
                    path: dest_path.to_string(),
                    reason: format!("cannot sync destination directory: {e}"),
                });
            }
            let _ = fs::remove_dir_all(&tmp_dir);
            Ok(BackupReport {
                path: dest_path.to_string(),
                bytes,
                sqlite_version,
                schema_version,
                embedder_dim,
                embedder_name,
                embedder_digest,
                integrity,
            })
        })();

        if result.is_err() {
            cleanup();
        }
        result
    }

    /// Install the validated snapshot without ever replacing an existing
    /// destination. A hard link in the same directory is atomic and fails with
    /// `AlreadyExists`; there is deliberately no rename fallback.
    fn install_snapshot_no_replace(src: &Path, dest: &Path) -> std::io::Result<()> {
        fs::hard_link(src, dest)
    }

    /// Sync a directory entry on Unix; on platforms without dir-fsync this is
    /// a documented no-op (callers must not claim power-loss durability there).
    fn sync_directory(dir: &Path) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            fs::File::open(dir)?.sync_all()
        }
        #[cfg(not(unix))]
        {
            let _ = dir;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::YantrikDB;

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ydb-backup-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn backup_includes_wal_rows_and_installs_single_file() {
        let dir = tmp_dir("wal");
        let live = dir.join("live.db");
        let dest = dir.join("snap.db");
        let db = YantrikDB::new(live.to_str().unwrap(), 8).unwrap();
        let rid = db
            .record(
                "wal fact that lives only in the WAL",
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec![0.1f32; 8],
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let report = db.backup(dest.to_str().unwrap()).unwrap();
        assert_eq!(report.integrity, "ok");
        assert_eq!(report.schema_version, 56);
        assert_eq!(report.embedder_dim, 8);
        assert_eq!(report.path, dest.to_str().unwrap());
        assert!(report.bytes > 0);
        assert!(!Path::new(&format!("{}-wal", dest.display())).exists());
        assert!(!Path::new(&format!("{}-shm", dest.display())).exists());
        drop(db);
        let snap = YantrikDB::new(dest.to_str().unwrap(), 8).unwrap();
        assert_eq!(snap.get_memory(&rid).unwrap().is_some(), true);
        assert_eq!(snap.integrity_check().unwrap(), "ok");
    }

    #[test]
    fn backup_refuses_existing_destination_and_leaves_it_untouched() {
        let dir = tmp_dir("exists");
        let live = dir.join("live.db");
        let dest = dir.join("snap.db");
        fs::write(&dest, b"do not overwrite").unwrap();
        let db = YantrikDB::new(live.to_str().unwrap(), 8).unwrap();
        let err = db.backup(dest.to_str().unwrap()).unwrap_err();
        assert!(matches!(
            err,
            YantrikDbError::BackupDestinationExists { .. }
        ));
        assert_eq!(fs::read(&dest).unwrap(), b"do not overwrite");
    }

    #[test]
    fn backup_is_usable_while_production_keeps_writing() {
        let dir = tmp_dir("online");
        let live = dir.join("live.db");
        let dest = dir.join("snap.db");
        let db = std::sync::Arc::new(YantrikDB::new(live.to_str().unwrap(), 8).unwrap());
        db.record(
            "initial fact before concurrent backup",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec![0.1f32; 8],
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        let writer = {
            let db = std::sync::Arc::clone(&db);
            std::thread::spawn(move || {
                for i in 0..20 {
                    db.record(
                        &format!("online write {i}"),
                        "semantic",
                        0.5,
                        0.0,
                        604800.0,
                        &serde_json::json!({}),
                        &vec![0.1f32; 8],
                        "default",
                        0.8,
                        "general",
                        "user",
                        None,
                    )
                    .unwrap();
                }
            })
        };
        let report = db.backup(dest.to_str().unwrap()).unwrap();
        writer.join().unwrap();
        assert_eq!(report.integrity, "ok");
        let snap = YantrikDB::new(dest.to_str().unwrap(), 8).unwrap();
        assert_eq!(snap.integrity_check().unwrap(), "ok");
        let snap_rows = snap
            .list_memories(100, 0, None, None, None, "created_at")
            .unwrap()
            .0
            .len();
        assert!(
            (1..=21).contains(&snap_rows),
            "snapshot count {snap_rows} must be consistent"
        );
        let live_rows = db
            .list_memories(100, 0, None, None, None, "created_at")
            .unwrap()
            .0
            .len();
        assert_eq!(live_rows, 21, "source continues normally after backup");
    }

    #[test]
    fn backup_refuses_empty_destination_path() {
        let dir = tmp_dir("empty");
        let db = YantrikDB::new(dir.join("live.db").to_str().unwrap(), 8).unwrap();
        let err = db.backup("   ").unwrap_err();
        assert!(matches!(err, YantrikDbError::InvalidInput(_)));
    }

    #[test]
    fn concurrent_backups_same_destination_have_one_winner_and_clean_temps() {
        let dir = tmp_dir("concurrent");
        let live = dir.join("live.db");
        let dest = dir.join("snap.db");
        let db = std::sync::Arc::new(YantrikDB::new(live.to_str().unwrap(), 8).unwrap());
        db.record(
            "concurrent backup fact",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec![0.1f32; 8],
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        let mut handles = Vec::new();
        for _ in 0..2 {
            let db = std::sync::Arc::clone(&db);
            let dest = dest.clone();
            handles.push(std::thread::spawn(move || {
                db.backup(dest.to_str().unwrap())
            }));
        }
        let mut ok = 0;
        let mut exists = 0;
        for h in handles {
            match h.join().unwrap() {
                Ok(_) => ok += 1,
                Err(YantrikDbError::BackupDestinationExists { .. }) => exists += 1,
                Err(e) => panic!("unexpected backup error: {e:?}"),
            }
        }
        assert_eq!((ok, exists), (1, 1), "exactly one concurrent backup wins");
        assert!(dest.exists());
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".snap.db.tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "temp dirs cleaned: {leftovers:?}");
        let snap = YantrikDB::new(dest.to_str().unwrap(), 8).unwrap();
        assert_eq!(snap.integrity_check().unwrap(), "ok");
    }

    #[cfg(unix)]
    #[test]
    fn backup_file_is_private_0600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tmp_dir("perms");
        let live = dir.join("live.db");
        let dest = dir.join("snap.db");
        let db = YantrikDB::new(live.to_str().unwrap(), 8).unwrap();
        db.record(
            "private backup fact",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec![0.1f32; 8],
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        db.backup(dest.to_str().unwrap()).unwrap();
        let mode = fs::metadata(&dest).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "backup contains full memory: must be 0600");
    }

    #[test]
    fn install_no_replace_refuses_existing_and_never_overwrites() {
        let dir = tmp_dir("install");
        let src = dir.join("new.db");
        let dest = dir.join("dest.db");
        fs::write(&src, b"new snapshot bytes").unwrap();
        fs::write(&dest, b"existing destination").unwrap();
        let err = YantrikDB::install_snapshot_no_replace(&src, &dest).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&dest).unwrap(), b"existing destination");
    }
}
