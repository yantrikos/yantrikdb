//! Chunked embeddings, engine side — the fix half of the silent-
//! truncation defect (`embedder_window.rs` is the detection half).
//!
//! When a record's text exceeds the embedder's known window, the write
//! path embeds overlapping windows of it (geometry in
//! `crate::vector::chunk`) and indexes each under `{rid}#c{idx}`; the
//! index's search collapses those keys back to the parent. Measured on
//! the corpus that surfaced the defect: MRR 0.057 → 0.395 (7×). See
//! docs/chunked_embeddings_design.md.
//!
//! This module owns:
//! - window persistence: the probed window survives restarts in `meta`,
//!   keyed to the embedder digest it was probed under (a different
//!   embedder has a different window);
//! - the chunk plan + chunk-embed helpers the write paths share;
//! - `rechunk_long_records`, the backfill that makes EXISTING corpora
//!   (the 73%-over-window production case) findable without rewriting
//!   every record.

use std::sync::atomic::Ordering;

use rusqlite::params;

use crate::error::Result;
use crate::vector::chunk;

use super::embedder_window::NO_TRUNCATION;
use super::YantrikDB;

/// meta key: the probed window, in chars (`"none"` = probed, no
/// truncation found). Only meaningful while [`META_WINDOW_DIGEST`]
/// matches the runtime embedder.
pub(crate) const META_WINDOW_CHARS: &str = "embedder_window_chars";
/// meta key: the embedder digest the window was probed under.
pub(crate) const META_WINDOW_DIGEST: &str = "embedder_window_digest";

/// meta key: the chunk GEOMETRY the store's `memory_chunks` rows were
/// minted under. Absent on a store chunked before the key existed, which
/// is geometry 1.
pub(crate) const META_CHUNK_GEOMETRY: &str = "chunk_geometry_version";

/// The window the stored chunk rows were minted at, when a caller chose it.
///
/// `snippet.rs` recomputes window ranges from the text and indexes them by the
/// stored ordinal, so the ranges must be built with the SAME window the chunks
/// were embedded with. The embedder's truncation window is the default, but a
/// caller-chosen geometry is smaller — without this key a chunk minted at 200
/// would be located with a 7,473-character window and its snippet would point at
/// the wrong region, silently.
pub(crate) const META_CHUNK_WINDOW: &str = "chunk_window_chars";

/// The geometry `chunk::chunk_ranges` mints today.
///
/// - 1: a record that needs more than `MAX_CHUNKS` windows keeps the
///   FIRST 16 consecutive windows (head-clustered; its tail is in no
///   vector).
/// - 2 (#277): such a record's 16 windows are spread over the whole
///   text, the last one ending at the end of the text.
///
/// Records that fit within the cap have the same windows in both.
/// Chunk rows store no offsets: `snippet.rs` recomputes the ranges from
/// the text and indexes them by the stored ordinal, so a row minted
/// under another geometry points its snippet at the wrong region. Bump
/// this whenever `chunk_ranges` changes the windows it returns for any
/// text, and widen [`purge_stale_geometry`]'s set to every record whose
/// windows changed.
pub(crate) const CHUNK_GEOMETRY_VERSION: u32 = 2;

/// Bring a store's chunk rows up to [`CHUNK_GEOMETRY_VERSION`], once, at
/// open (before the vector index is built from `memory_chunks`, so no
/// index entry has to be tombstoned).
///
/// Geometry 1 -> 2 changed exactly the records that needed more than
/// `MAX_CHUNKS` windows, and every such record has exactly `MAX_CHUNKS`
/// rows. The purge deletes the rows of every record with `MAX_CHUNKS`
/// rows. That is a superset by one shape: a record that needed exactly
/// 16 windows, whose windows are the same in both geometries; deleting
/// them is harmless, since the backfill mints the same windows again.
/// Records with fewer rows are under the cap and are not touched. The
/// rule needs neither the text (which may be encrypted) nor the window
/// the rows were minted under.
///
/// The purged records are head-only until `rechunk_long_records*` runs;
/// their snippets fall back to the query-term scan, which is correct,
/// instead of a stored ordinal that is not.
///
/// One IMMEDIATE transaction: the version is read under the write lock,
/// the rows are deleted, the new version is written. A crash leaves
/// either the old version and every row, or the new version and none of
/// the stale rows; a second open, or a second process opening at the same
/// time, finds the current version and does nothing. A fresh store has no
/// chunk rows, so it is simply stamped current. A version NEWER than this
/// engine's is left alone.
///
/// Chunk rows are derived on each node (replication never carries them;
/// it only purges a forgotten record's windows), so every node runs this
/// for its own rows when it opens.
pub(crate) fn purge_stale_geometry(conn: &rusqlite::Connection) -> Result<usize> {
    let tx = conn.unchecked_transaction()?;
    let stored: Option<String> = YantrikDB::get_meta(&tx, META_CHUNK_GEOMETRY)?;
    // Absent or unreadable: the rows (if any) predate the key, geometry 1.
    let version = stored
        .as_deref()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1);
    if version >= CHUNK_GEOMETRY_VERSION {
        return Ok(0);
    }
    let purged = tx.execute(
        "DELETE FROM memory_chunks WHERE rid IN \
         (SELECT rid FROM memory_chunks GROUP BY rid HAVING COUNT(*) >= ?1)",
        params![chunk::MAX_CHUNKS as i64],
    )?;
    tx.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
        params![META_CHUNK_GEOMETRY, CHUNK_GEOMETRY_VERSION.to_string()],
    )?;
    tx.commit()?;
    if purged > 0 {
        tracing::info!(
            purged_rows = purged,
            from = version,
            to = CHUNK_GEOMETRY_VERSION,
            "chunk geometry changed: dropped the window vectors of capped records; \
             rechunk_long_records() mints them under the new geometry"
        );
    }
    Ok(purged)
}

/// A record's chunk vectors, ready for the reserve/insert/publish
/// protocol: `(chunk_idx, embedding)`, idx 1-based.
pub(crate) type ChunkVectors = Vec<(usize, Vec<f32>)>;

/// A record's window byte ranges, as `chunk::chunk_ranges` returns them.
type ChunkRanges = Vec<(usize, usize)>;

/// The chunk plan for `text` under a known `window`: byte ranges for
/// windows 1.., or `None` when the text fits in one window or the
/// geometry yields nothing. The one geometry every write path shares:
/// the engine's own (`chunk_plan`) and a caller that embeds outside the
/// engine (`YantrikDB::chunk_ranges_for_window`).
pub(crate) fn plan_ranges(text: &str, window: usize) -> Option<ChunkRanges> {
    if text.len() <= window {
        return None;
    }
    let ranges = chunk::chunk_ranges(text, window);
    if ranges.is_empty() {
        None
    } else {
        Some(ranges)
    }
}

impl YantrikDB {
    /// Persist the probed window so a restart does not silently
    /// deactivate chunking. Best-effort: the window is an optimization
    /// fact, never a reason to fail the probe that found it.
    pub(crate) fn persist_embedder_window(&self, window: usize) {
        let state = self.search_state.load();
        let Some(digest) = state.runtime_embedder_digest.clone() else {
            // An embedder without identity cannot key a persisted
            // window — the next attach could be a different model.
            return;
        };
        let value = if window == NO_TRUNCATION {
            "none".to_string()
        } else {
            window.to_string()
        };
        let conn = self.conn.lock();
        let _ = conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            params![META_WINDOW_CHARS, value],
        );
        let _ = conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            params![META_WINDOW_DIGEST, digest],
        );
    }

    /// Sync the in-memory window with the CURRENT embedder: reset it
    /// to unprobed, then adopt the persisted window if (and only if)
    /// it was probed under this embedder's digest. Called after every
    /// embedder attach/swap — the reset half matters as much as the
    /// adopt half, because a window probed under the PREVIOUS embedder
    /// must never govern chunk geometry for the next one.
    pub(crate) fn adopt_persisted_window(&self) {
        // Reset first: from here the window is unknown until proven.
        self.embedder_window_chars.store(0, Ordering::Relaxed);
        // The chunk geometry is independent of the embedder: it is a caller's
        // choice, read by the write path and by the snippet locator. Restored
        // BEFORE the fingerprint check, because a Python embedder without a
        // declared identity has no digest and used to return here -- leaving the
        // geometry unloaded while the rows stayed (silent misalignment).
        {
            let conn = self.conn.lock();
            if let Some(w) = Self::get_meta(&conn, META_CHUNK_WINDOW)
                .ok()
                .flatten()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|w| *w > 0)
            {
                self.chunk_window_chars.store(w, Ordering::Relaxed);
            }
        }
        let state = self.search_state.load();
        let Some(current) = state.runtime_embedder_digest.clone() else {
            return;
        };
        drop(state);
        let (stored_digest, stored_window) = {
            let conn = self.conn.lock();
            (
                Self::get_meta(&conn, META_WINDOW_DIGEST).ok().flatten(),
                Self::get_meta(&conn, META_WINDOW_CHARS).ok().flatten(),
            )
        };
        if stored_digest.as_deref() != Some(current.as_str()) {
            return;
        }
        let Some(w) = stored_window else { return };
        let value = if w == "none" {
            NO_TRUNCATION
        } else {
            match w.parse::<usize>() {
                Ok(n) if n > 0 => n,
                _ => return,
            }
        };
        self.embedder_window_chars.store(value, Ordering::Relaxed);
    }

    /// The chunk plan for `text`: byte ranges for windows 1.. when the
    /// embedder's window is known and the text overflows it; `None`
    /// when chunking does not apply (no window known, text fits, or
    /// geometry yields nothing).
    pub(crate) fn chunk_plan(&self, text: &str) -> Option<Vec<(usize, usize)>> {
        // The geometry the stored rows were minted at, not the embedder's window:
        // a record written after a geometry switch must land in the same windows
        // the snippet path will later recompute.
        plan_ranges(text, self.chunk_geometry_window()?)
    }

    /// The window used for snippet-span geometry (engine/snippet.rs):
    /// the probed embedder window when one is known, else the measured
    /// default. Snippets only need "a screenful of the right region",
    /// so an unprobed install still gets useful spans.
    pub(crate) fn snippet_window(&self) -> usize {
        // A stored chunk geometry wins: `snippet.rs` indexes into the ranges
        // built with this window, so it must match what the chunks were minted
        // with, not what the embedder could have taken.
        if let Some(w) = self.chunk_geometry_window() {
            return w;
        }
        // Atom still 0: this process never attached an embedder, so
        // `adopt_persisted_window` never ran -- but the rows may exist from a
        // previous process that DID chunk at a chosen geometry. The read path
        // holds no connection lock here (verified at both call sites), so the
        // stored key is safe to read; without this fallback the ordinals would
        // be located with DEFAULT_SNIPPET_WINDOW and point at other text.
        if let Some(w) = self.chunk_geometry_window_from_meta() {
            return w;
        }
        match self.embedder_window_chars.load(Ordering::Relaxed) {
            0 | NO_TRUNCATION => super::snippet::DEFAULT_SNIPPET_WINDOW,
            n => n,
        }
    }

    /// Which of `rids` have chunk vectors — the set for which the
    /// vector layer's winning-window ordinal is meaningful. Infallible
    /// by design: an old database without the `memory_chunks` table
    /// (or any read error) yields the empty set, and span stamping
    /// falls back to the query-term scan.
    pub(crate) fn rids_with_chunks(&self, rids: &[&str]) -> std::collections::HashSet<String> {
        if rids.is_empty() {
            return Default::default();
        }
        let conn = self.read_conn();
        let placeholders = vec!["?"; rids.len()].join(",");
        let sql = format!("SELECT DISTINCT rid FROM memory_chunks WHERE rid IN ({placeholders})");
        let Ok(mut stmt) = conn.prepare_cached(&sql) else {
            return Default::default();
        };
        stmt.query_map(rusqlite::params_from_iter(rids.iter()), |row| {
            row.get::<_, String>(0)
        })
        .map(|rows| rows.filter_map(|r| r.ok()).collect())
        .unwrap_or_default()
    }

    /// Count a write that overflowed the window and was CHUNKED — the
    /// overflow is handled, not lost, so it must not inflate the
    /// truncation warning. Surfaced in `stats()`.
    pub(crate) fn note_chunked_write(&self) {
        self.embedder_chunked_writes.fetch_add(1, Ordering::Relaxed);
    }

    /// Writes since boot whose overflow was covered by chunk vectors.
    pub fn embedder_chunked_write_count(&self) -> u64 {
        self.embedder_chunked_writes.load(Ordering::Relaxed)
    }

    /// Remove a record's window vectors from index and table: tombstone
    /// every `{rid}#c{idx}` key at `seq` (the index matches keys by
    /// exact string — a parent tombstone does not cover its windows),
    /// then drop the rows so no rebuild re-derives them. The shared
    /// fan-out for forget, replicated forget, and conflict-loser
    /// suppression. Idempotent: no rows ⇒ no-op.
    pub(crate) fn purge_chunks(&self, rid: &str, seq: u64) -> Result<()> {
        let idxs: Vec<i64> = {
            let conn = self.conn.lock();
            let mut stmt = conn.prepare("SELECT chunk_idx FROM memory_chunks WHERE rid = ?1")?;
            let rows = stmt.query_map(params![rid], |r| r.get(0))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        if idxs.is_empty() {
            return Ok(());
        }
        for idx in &idxs {
            let key = chunk::chunk_key(rid, *idx as usize);
            self.search_state.load().vec_index.tombstone(&key, seq);
        }
        let conn = self.conn.lock();
        conn.execute("DELETE FROM memory_chunks WHERE rid = ?1", params![rid])?;
        Ok(())
    }

    /// Backfill chunk vectors for records written BEFORE chunking was
    /// active (or before the window was probed) — the deployment story
    /// for an existing corpus: probe the window, then call this once.
    ///
    /// For every active hot record with a vector whose (decrypted) text
    /// overflows the window and which has no chunk rows yet: embed its
    /// windows and insert the rows, guarded on the text being unchanged
    /// inside each row's transaction (the reembed staging-write
    /// pattern). The vectors reach the LIVE index via one
    /// `rebuild_vec_index` at the end rather than N delta appends — a
    /// bulk backfill through the delta would just churn backpressure.
    ///
    /// Idempotent: records that already have chunk rows are skipped, so
    /// an interrupted run continues where it stopped. Returns
    /// `(records_chunked, chunk_vectors_written)`.
    /// Backfill chunks at a caller-chosen geometry instead of the detected window.
    ///
    /// The native path only chunks text longer than the embedder's truncation
    /// window (`plan_ranges` returns `None` below it), which on a corpus of short
    /// records means almost nothing is chunked — 413 of 112,983 rows in a
    /// measured store. A smaller geometry lets those records carry window
    /// vectors too, using the *same* chunk infrastructure (chunk_key, the
    /// reservation table) rather than a second index.
    ///
    /// `chunk_window` is clamped to the detected window: a chunk longer than
    /// what the embedder can see would be truncated, and its tail would be
    /// exactly as unreachable as before — the bug this geometry is meant to
    /// address, reintroduced through the back door.
    pub fn rechunk_long_records_at(&self, chunk_window: usize) -> Result<(usize, usize)> {
        if chunk_window == 0 {
            return Err(crate::error::YantrikDbError::InvalidInput(
                "rechunk_long_records_at: chunk_window must be >= 1".to_string(),
            ));
        }
        // No window means no probe ran and no identity was declared: a caller
        // asking for a geometry would get "success, nothing done", with no key and
        // no rows. Refuse instead of reporting an outcome that did not happen.
        let Some(window) = self.known_window() else {
            return Err(crate::error::YantrikDbError::InvalidInput(
                "rechunk at a chosen geometry needs the embedder's window first: \
                 run detect_embedder_window() (or declare an embedder identity)"
                    .to_string(),
            ));
        };
        let effective = chunk_window.min(window);
        let state = self.search_state.load_full();
        let embedder = state
            .embedder
            .as_ref()
            .ok_or(crate::error::YantrikDbError::NoEmbedder)?
            .clone();
        let generation = state.generation;
        let dim = state.dim();
        drop(state);
        self.rechunk_with(effective, dim, generation, |texts: &[&str]| {
            texts
                .iter()
                .map(|text| {
                    embedder
                        .embed(text)
                        .map_err(|e| crate::error::YantrikDbError::Inference(e.to_string()))
                })
                .collect()
        })
    }

    pub fn rechunk_long_records(&self) -> Result<(usize, usize)> {
        // The stored geometry, not the embedder's window: after a caller chose a
        // smaller one, the default path must keep it rather than mint a second
        // geometry into the same table.
        let Some(window) = self.chunk_geometry_window() else {
            return Ok((0, 0));
        };
        let state = self.search_state.load_full();
        let embedder = state
            .embedder
            .as_ref()
            .ok_or(crate::error::YantrikDbError::NoEmbedder)?
            .clone();
        let generation = state.generation;
        let dim = state.dim();
        drop(state);
        self.rechunk_with(window, dim, generation, |texts: &[&str]| {
            texts
                .iter()
                .map(|text| {
                    embedder
                        .embed(text)
                        .map_err(|e| crate::error::YantrikDbError::Inference(e.to_string()))
                })
                .collect()
        })
    }

    /// Same backfill, with the embedding supplied by the caller.
    ///
    /// Exists for the Python-side embedder: the pyo3 wrapper holds it, not
    /// this struct, so `rechunk_long_records()` could never use it and raised
    /// `NoEmbedder` even after the window was known (issue #273).
    pub fn rechunk_long_records_with<F>(&self, embed: F) -> Result<(usize, usize)>
    where
        F: Fn(&str) -> Result<Vec<f32>>,
    {
        self.rechunk_long_records_with_batch(|texts: &[&str]| {
            texts.iter().map(|text| embed(text)).collect()
        })
    }

    /// Same backfill, embedding each record's windows in ONE call: `embed`
    /// gets them all and returns one vector per window, in order. For an
    /// embedder that is costly to reach per call: the Python binding takes
    /// the GIL back once per record instead of once per window (#271).
    pub fn rechunk_long_records_with_batch<F>(&self, embed: F) -> Result<(usize, usize)>
    where
        F: Fn(&[&str]) -> Result<Vec<Vec<f32>>>,
    {
        let Some(window) = self.chunk_geometry_window() else {
            return Ok((0, 0));
        };
        let state = self.search_state.load_full();
        let generation = state.generation;
        let dim = state.dim();
        drop(state);
        self.rechunk_with(window, dim, generation, embed)
    }

    /// Record the geometry chunks are minted at, purging rows minted under a
    /// different one.
    ///
    /// Ordinals stay in range across a window change while pointing at other
    /// text, so a mixed-geometry store cannot be detected per row — the whole
    /// set goes. Returns `true` if the geometry changed and rows were dropped.
    fn commit_chunk_window(&self, window: usize) -> Result<bool> {
        let stored = {
            let conn = self.conn.lock();
            Self::get_meta(&conn, META_CHUNK_WINDOW).ok().flatten()
        };
        // A store chunked before this key existed has rows minted at the
        // embedder's truncation window — that is the geometry `stored = None`
        // stands for. Treating it as "no geometry yet" would stamp the new
        // window onto legacy rows and locate their ordinals with the wrong one.
        let previous = stored
            .as_deref()
            .and_then(|v| v.parse::<usize>().ok())
            .or_else(|| self.known_window());
        let changed = match previous {
            Some(prev) if prev == window => {
                {
                    let conn = self.conn.lock();
                    // Not best-effort, unlike the window probe: a geometry that
                    // is used but not recorded is exactly the silent misalignment
                    // this function exists to prevent.
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                        params![META_CHUNK_WINDOW, window.to_string()],
                    )?;
                }
                self.chunk_window_chars.store(window, Ordering::Relaxed);
                false
            }
            Some(_) => {
                // Tombstone every chunk key BEFORE the rows go. `rebuild_vec_index`
                // can fail (IndexRebuildDeferredDuringReembed); by then the delete
                // and the new key are durable, so without tombstones the live index
                // would serve orphan `{rid}#c{idx}` keys until the next restart.
                // Ordering mirrors `purge_chunks`.
                {
                    let seq = self
                        .vec_seq
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        + 1;
                    let keys: Vec<(String, i64)> = {
                        let conn = self.conn.lock();
                        let mut stmt = conn.prepare("SELECT rid, chunk_idx FROM memory_chunks")?;
                        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
                        rows.collect::<std::result::Result<_, _>>()?
                    };
                    let index = self.search_state.load();
                    for (rid, idx) in &keys {
                        index
                            .vec_index
                            .tombstone(&crate::vector::chunk::chunk_key(rid, *idx as usize), seq);
                    }
                }
                // One transaction: either the rows are gone and the new geometry
                // is stamped, or neither happened. A half-applied switch would
                // leave rows whose ordinals get located with the wrong window.
                //
                // The guard is scoped: `rebuild_vec_index` takes the same
                // connection lock, and holding it across the call deadlocks the
                // engine against itself (measured 13.12.: the chunking test hung
                // at 0 % CPU for over a minute).
                {
                    let conn = self.conn.lock();
                    let tx = conn.unchecked_transaction()?;
                    tx.execute("DELETE FROM memory_chunks", [])?;
                    tx.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                        params![META_CHUNK_WINDOW, window.to_string()],
                    )?;
                    tx.commit()?;
                }
                self.chunk_window_chars.store(window, Ordering::Relaxed);
                // The live vector index still holds the deleted `{rid}#c{idx}`
                // keys; a rebuild is the one operation that makes index and table
                // agree again. Without it a search returns orphans until the next
                // process restart.
                self.rebuild_vec_index()?;
                true
            }
            None => {
                // No window known at all: no chunk rows can exist, so this only
                // records the choice.
                {
                    let conn = self.conn.lock();
                    // Not best-effort, unlike the window probe: a geometry that
                    // is used but not recorded is exactly the silent misalignment
                    // this function exists to prevent.
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                        params![META_CHUNK_WINDOW, window.to_string()],
                    )?;
                }
                self.chunk_window_chars.store(window, Ordering::Relaxed);
                false
            }
        };
        Ok(changed)
    }

    /// The recorded geometry, read from `meta`. Takes the connection lock, so it
    /// is for read-path callers only (never the write path, which already holds it).
    fn chunk_geometry_window_from_meta(&self) -> Option<usize> {
        let stored = {
            let conn = self.conn.lock();
            Self::get_meta(&conn, META_CHUNK_WINDOW).ok().flatten()
        };
        stored
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|w| *w > 0)
    }

    /// The window the stored chunks were minted at: the caller-chosen geometry
    /// when one is recorded, else the embedder's truncation window.
    pub(crate) fn chunk_geometry_window(&self) -> Option<usize> {
        // Never the connection lock: the write path calls this while holding it.
        match self.chunk_window_chars.load(Ordering::Relaxed) {
            0 => self.known_window(),
            n => Some(n),
        }
    }

    /// The probed window, when chunking applies at all.
    pub(crate) fn known_window(&self) -> Option<usize> {
        match self.embedder_window_chars.load(Ordering::Relaxed) {
            0 | NO_TRUNCATION => None,
            n => Some(n),
        }
    }

    /// [`Self::rechunk_long_records_with_batch`] at a caller-chosen geometry,
    /// clamped to the detected window (see [`Self::rechunk_long_records_at`]).
    /// The Python binding needs this form because a Python-side embedder embeds
    /// the windows itself (#273).
    pub fn rechunk_long_records_with_batch_at<F>(
        &self,
        chunk_window: usize,
        embed: F,
    ) -> Result<(usize, usize)>
    where
        F: Fn(&[&str]) -> Result<Vec<Vec<f32>>>,
    {
        if chunk_window == 0 {
            return Err(crate::error::YantrikDbError::InvalidInput(
                "rechunk_long_records_with_batch_at: chunk_window must be >= 1".to_string(),
            ));
        }
        // No window means no probe ran and no identity was declared: a caller
        // asking for a geometry would get "success, nothing done", with no key and
        // no rows. Refuse instead of reporting an outcome that did not happen.
        let Some(window) = self.known_window() else {
            return Err(crate::error::YantrikDbError::InvalidInput(
                "rechunk at a chosen geometry needs the embedder's window first: \
                 run detect_embedder_window() (or declare an embedder identity)"
                    .to_string(),
            ));
        };
        let effective = chunk_window.min(window);
        let state = self.search_state.load_full();
        let generation = state.generation;
        let dim = state.dim();
        drop(state);
        self.rechunk_with(effective, dim, generation, embed)
    }

    fn rechunk_with<F>(
        &self,
        window: usize,
        dim: usize,
        generation: u64,
        embed: F,
    ) -> Result<(usize, usize)>
    where
        F: Fn(&[&str]) -> Result<Vec<Vec<f32>>>,
    {
        // One backfill at a time (see `rechunk_lock`): a second caller waits,
        // then finds the records the first one chunked already done.
        let _serial = self.rechunk_lock.lock();
        // The geometry is committed UNDER the same lock that serialises minting.
        // Two callers switching geometry concurrently would otherwise interleave
        // (A stamps 200, B stamps 300 and purges, A mints at 200) and leave rows
        // whose ordinals belong to a window the store no longer records.
        self.commit_chunk_window(window)?;
        // Candidates: active + hot + vectored, no chunk rows yet. Text
        // length cannot be filtered in SQL (it may be encrypted), so
        // every candidate is read and measured client-side.
        let candidates: Vec<(String, String)> = {
            let conn = self.conn.lock();
            let mut stmt = conn.prepare(
                "SELECT m.rid, m.text FROM memories m \
                 WHERE m.consolidation_status = 'active' \
                 AND m.storage_tier = 'hot' \
                 AND m.embedding IS NOT NULL \
                 AND NOT EXISTS (SELECT 1 FROM memory_chunks c WHERE c.rid = m.rid) \
                 ORDER BY m.rid",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            rows.collect::<std::result::Result<_, _>>()?
        };

        // Records are embedded in groups of up to BATCH_WINDOWS windows, one
        // `embed` call per group: an embedder that is costly to reach per
        // call (the Python binding re-takes the GIL for each one, #271) pays
        // that cost per group, not per window or per record.
        const BATCH_WINDOWS: usize = 256;
        let mut records = 0usize;
        let mut vectors = 0usize;
        // (rid, plaintext, window byte ranges) of the records in this group.
        let mut group: Vec<(String, String, ChunkRanges)> = Vec::new();
        let mut group_windows = 0usize;
        let mut candidates = candidates.into_iter().peekable();
        while let Some((rid, stored_text)) = candidates.next() {
            let text = self.decrypt_text(&stored_text)?;
            let ranges = chunk::chunk_ranges(&text, window);
            if !ranges.is_empty() {
                group_windows += ranges.len();
                group.push((rid, text, ranges));
            }
            if group.is_empty() || (group_windows < BATCH_WINDOWS && candidates.peek().is_some()) {
                continue;
            }
            // Embed OUTSIDE the conn lock — the slow step. If a reembed
            // swap lands mid-run the generation check stops the backfill:
            // the new embedder has a different (unprobed) window and these
            // vectors belong to the old space.
            if self.search_state.load().generation != generation {
                break;
            }
            let windows: Vec<&str> = group
                .iter()
                .flat_map(|(_, text, ranges)| ranges.iter().map(move |(a, b)| &text[*a..*b]))
                .collect();
            let embedded = embed(&windows)
                .map_err(|e| crate::error::YantrikDbError::Inference(e.to_string()))?;
            if embedded.len() != windows.len() {
                return Err(crate::error::YantrikDbError::Inference(format!(
                    "rechunk: the embedder returned {} vectors for {} windows",
                    embedded.len(),
                    windows.len()
                )));
            }
            drop(windows);
            let mut embedded = embedded.into_iter();
            for (rid, text, ranges) in std::mem::take(&mut group) {
                let mut chunk_vecs: ChunkVectors = Vec::with_capacity(ranges.len());
                for i in 0..ranges.len() {
                    let v = embedded
                        .next()
                        .expect("one vector per window, checked above");
                    crate::validate::validate_embedding("rechunk", &v, dim)?;
                    chunk_vecs.push((i + 1, v));
                }
                // Commit this record's rows, guarded on the text we embedded
                // still being the text on disk (a concurrent correction wins).
                let conn = self.conn.lock();
                let tx = conn.unchecked_transaction()?;
                let current: Option<String> = tx
                    .query_row(
                        "SELECT text FROM memories WHERE rid = ?1 \
                         AND consolidation_status = 'active' AND storage_tier = 'hot'",
                        params![rid],
                        |row| row.get(0),
                    )
                    .ok();
                let unchanged = match current {
                    Some(ref stored) => self.decrypt_text(stored)? == text,
                    None => false,
                };
                if unchanged {
                    for (idx, v) in &chunk_vecs {
                        let blob =
                            self.encrypt_embedding(&crate::serde_helpers::serialize_f32(v))?;
                        tx.execute(
                            "INSERT OR REPLACE INTO memory_chunks (rid, chunk_idx, embedding) \
                             VALUES (?1, ?2, ?3)",
                            params![rid, *idx as i64, blob],
                        )?;
                        vectors += 1;
                    }
                    tx.commit()?;
                    records += 1;
                }
            }
            group_windows = 0;
        }

        if records > 0 {
            // One rebuild carries every backfilled vector into the live
            // index (the rebuild loop reads memory_chunks).
            self.rebuild_vec_index()?;
        }
        Ok((records, vectors))
    }
}
