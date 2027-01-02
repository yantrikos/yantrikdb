use super::*;

// ── embedder window detection: silent truncation must not stay silent ──

/// Embeds a bag-of-chars signature of the text, but only of the first
/// `window` characters — a faithful miniature of what a transformer
/// does when its input window is exceeded.
struct TruncatingEmbedder {
    window: usize,
    dim: usize,
}

impl crate::types::Embedder for TruncatingEmbedder {
    fn embed(
        &self,
        text: &str,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        let seen = &text[..self.window.min(text.len())];
        let mut v = vec![0.0_f32; self.dim];
        for (i, b) in seen.bytes().enumerate() {
            v[(b as usize + i % 3) % self.dim] += 1.0;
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
        self.dim
    }
}

#[test]
fn detects_a_truncating_embedder_and_counts_the_writes_it_silently_clips() {
    let mut db = YantrikDB::new(":memory:", 32).unwrap();
    db.set_embedder(Box::new(TruncatingEmbedder {
        window: 1000,
        dim: 32,
    }))
    .unwrap();

    let found = db.detect_embedder_window().unwrap().expect("truncation");
    // Binary search resolves to within its 64-char step of the truth.
    assert!(
        (900..=1064).contains(&found),
        "detected window {found} should be near the real 1000"
    );
    assert_eq!(db.embedder_window(), Some(found));

    // A record inside the window is silent; one past it is counted.
    assert_eq!(db.embedder_truncated_write_count(), 0);
    db.embed(&"x".repeat(500)).unwrap();
    assert_eq!(db.embedder_truncated_write_count(), 0, "fits, no warning");
    db.embed(&"y".repeat(5000)).unwrap();
    assert_eq!(
        db.embedder_truncated_write_count(),
        1,
        "a write whose tail is never embedded must be counted, not swallowed"
    );
    let s = db.stats(None).unwrap();
    assert_eq!(s.embedder_truncated_writes, 1);
    assert_eq!(s.embedder_window_chars, Some(found));
}

// ── chunked embeddings: the tail of a long record must be findable ──

/// A [`TruncatingEmbedder`] with an identity, so the probed window can
/// persist to `meta` (keyed to the digest) and be adopted on reopen —
/// the restart half of the chunking contract.
struct FingerprintedTruncatingEmbedder {
    inner: TruncatingEmbedder,
    fp: &'static str,
}

impl crate::types::Embedder for FingerprintedTruncatingEmbedder {
    fn embed(
        &self,
        text: &str,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        self.inner.embed(text)
    }
    fn dim(&self) -> usize {
        self.inner.dim
    }
    fn fingerprint(&self) -> Option<String> {
        Some(self.fp.to_string())
    }
    fn name(&self) -> Option<String> {
        Some("truncating-test".to_string())
    }
}

/// Text whose HEAD is filler and whose TAIL carries the distinctive
/// content — the exact shape the production defect lost (end-cue
/// retrieval measured at 8% vs 28% for start cues).
fn long_text_with_tail(tail: &str) -> String {
    format!("{}{}", "the quick brown fox sits idle. ".repeat(60), tail)
}

const TAIL: &str = "ZURICH-QUANTUM-9 pairing keys rotate through vault XKCD-221 \
     every equinox; the fallback passphrase lives with the harbormaster.";

fn record_defaults(db: &YantrikDB, text: &str) -> String {
    db.record_text(
        text,
        "episodic",
        0.5,
        0.0,
        604800.0,
        &serde_json::json!({}),
        "default",
        0.8,
        "general",
        "user",
        None,
    )
    .unwrap()
}

#[test]
fn chunked_write_makes_the_tail_findable_and_counts_as_handled() {
    // dim 256, not 32: at dim 32 the hash-trick buckets collide so
    // heavily that a pure-filler window can sit closer to the tail
    // query than the tail window itself (same collision class as the
    // 'Z'/'z' mod-32 case in the distance-margin tests). The span
    // assertion below needs the geometry to be meaningful.
    let mut db = YantrikDB::new(":memory:", 256).unwrap();
    db.set_embedder(Box::new(TruncatingEmbedder {
        window: 400,
        dim: 256,
    }))
    .unwrap();
    db.detect_embedder_window().unwrap().expect("truncation");

    // Decoys that look exactly like the long record's HEAD, so a
    // head-only vector cannot win a tail query on similarity.
    for i in 0..5 {
        record_defaults(
            &db,
            &format!("{}{i}", "the quick brown fox sits idle. ".repeat(11)),
        );
    }
    let rid = record_defaults(&db, &long_text_with_tail(TAIL));

    let s = db.stats(None).unwrap();
    assert_eq!(
        s.embedder_chunked_writes, 1,
        "one write overflowed and was chunked"
    );
    assert!(
        s.chunk_vectors >= 1,
        "durable window vectors must exist (got {})",
        s.chunk_vectors
    );
    assert_eq!(
        s.embedder_truncated_writes, 0,
        "a chunked overflow is handled, not truncation loss"
    );

    // THE defect scenario: query by content that lives only in the tail.
    let hits = db.recall_text(TAIL, 3).unwrap();
    assert_eq!(
        hits.first().map(|r| r.rid.as_str()),
        Some(rid.as_str()),
        "tail cue must find its parent at rank 1 (head-only vectors lose it)"
    );
    // The collapse contract: chunk keys never leak into results.
    for r in &hits {
        assert!(
            !r.rid.contains("#c"),
            "RecallResult.rid must be a real memories rid, got {}",
            r.rid
        );
    }

    // Snippet projection: the span must point INTO the tail — the
    // window that actually matched — not the filler head, so a
    // consumer trimming by best_span ships the matching region.
    let hit = &hits[0];
    let (a, b) = hit
        .best_span
        .expect("a record longer than the window must carry a span");
    assert!(
        hit.text[a..b].contains("ZURICH-QUANTUM-9"),
        "span [{a}, {b}) must cover the matched tail, got: {:?}",
        &hit.text[a..b.min(a + 80)]
    );
    assert!(a > 0, "the head window does not contain the tail cue");
}

#[test]
fn chunk_vectors_survive_reopen_and_the_window_survives_via_meta() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunks.db");
    let path = path.to_str().unwrap();

    let found = {
        let mut db = YantrikDB::new(path, 32).unwrap();
        db.set_embedder(Box::new(FingerprintedTruncatingEmbedder {
            inner: TruncatingEmbedder {
                window: 400,
                dim: 32,
            },
            fp: "sha256:trunc-test-1",
        }))
        .unwrap();
        let found = db.detect_embedder_window().unwrap().expect("truncation");
        record_defaults(&db, &long_text_with_tail(TAIL));
        for i in 0..5 {
            record_defaults(
                &db,
                &format!("{}{i}", "the quick brown fox sits idle. ".repeat(11)),
            );
        }
        found
    };

    // Reopen: NO probe this time. The rebuild must re-index the chunk
    // rows (or recall quality silently differs across restarts), and
    // the persisted window must be adopted for the same digest.
    let mut db = YantrikDB::new(path, 32).unwrap();
    db.set_embedder(Box::new(FingerprintedTruncatingEmbedder {
        inner: TruncatingEmbedder {
            window: 400,
            dim: 32,
        },
        fp: "sha256:trunc-test-1",
    }))
    .unwrap();
    assert_eq!(
        db.embedder_window(),
        Some(found),
        "probed window must survive restart via meta (same digest)"
    );

    let hits = db.recall_text(TAIL, 3).unwrap();
    assert!(
        hits.first().is_some_and(|r| r.text.contains("ZURICH")),
        "tail cue must still find its parent after reopen — the rebuild \
         must carry chunk vectors"
    );

    // A DIFFERENT embedder digest must NOT adopt this window.
    let mut db2 = YantrikDB::new(":memory:", 32).unwrap();
    db2.set_embedder(Box::new(FingerprintedTruncatingEmbedder {
        inner: TruncatingEmbedder {
            window: 400,
            dim: 32,
        },
        fp: "sha256:other-model",
    }))
    .unwrap();
    assert_eq!(db2.embedder_window(), None, "fresh DB, never probed");
}

#[test]
fn forget_takes_the_windows_with_it() {
    let mut db = YantrikDB::new(":memory:", 32).unwrap();
    db.set_embedder(Box::new(TruncatingEmbedder {
        window: 400,
        dim: 32,
    }))
    .unwrap();
    db.detect_embedder_window().unwrap().expect("truncation");

    let rid = record_defaults(&db, &long_text_with_tail(TAIL));
    let keeper = record_defaults(&db, "an unrelated small note about harbors");
    assert_eq!(
        db.recall_text(TAIL, 1)
            .unwrap()
            .first()
            .map(|r| r.rid.clone()),
        Some(rid.clone())
    );

    assert!(db.forget(&rid).unwrap());
    let hits = db.recall_text(TAIL, 5).unwrap();
    assert!(
        hits.iter().all(|r| r.rid != rid),
        "a forgotten record must not resurface through its window keys"
    );
    assert!(hits.iter().all(|r| !r.rid.contains("#c")));
    let _ = keeper;
    assert_eq!(
        db.stats(None).unwrap().chunk_vectors,
        0,
        "forget drops the chunk rows too"
    );
}

#[test]
fn correction_that_shrinks_the_text_tombstones_surplus_windows() {
    // dim 256, not 32: at dim 32 the bag-of-chars buckets collide mod 32
    // ('Z' and 'z' share a bucket), which blurs the head/window distance
    // margin this test decides on. At 256 every byte value keeps its own
    // bucket.
    let mut db = YantrikDB::new(":memory:", 256).unwrap();
    db.set_embedder(Box::new(TruncatingEmbedder {
        window: 400,
        dim: 256,
    }))
    .unwrap();
    db.detect_embedder_window().unwrap().expect("truncation");

    // Tail bytes are DISJOINT from the lowercase filler (uppercase +
    // digits + dashes), so under the bag-of-chars mock the final window
    // is near-identical to the tail cue and the head is near-orthogonal
    // — the distances tell window hits and head hits apart decisively.
    let tail = "ZURICH-QUANTUM-9-VAULT-XKCD-221-EQUINOX-77-DELTA-4-HARBORMASTER-".repeat(6);
    let rid = record_defaults(&db, &long_text_with_tail(&tail));
    assert!(db.stats(None).unwrap().chunk_vectors >= 1);

    let cue = db.embed(&tail).unwrap();
    let pre = db.search_state.load().vec_index.search(&cue, 3).unwrap();
    let pre_dist = pre
        .iter()
        .find(|(k, _)| k == &rid)
        .map(|(_, d)| *d)
        .expect("window vector must serve the tail cue before correction");
    assert!(
        pre_dist < 0.3,
        "pre-correction the tail cue hits a near-verbatim window (dist {pre_dist})"
    );

    // Correct to a SHORT text: every old window is surplus.
    db.correct(
        &rid,
        Some("short corrected note, fits the window"),
        None,
        None,
        None,
        "test shrink",
    )
    .unwrap();

    assert_eq!(
        db.stats(None).unwrap().chunk_vectors,
        0,
        "corrected-away windows must not survive in the table"
    );
    let post = db.search_state.load().vec_index.search(&cue, 3).unwrap();
    let post_dist = post.iter().find(|(k, _)| k == &rid).map(|(_, d)| *d);
    assert!(
        post_dist.is_none_or(|d| d > 0.6),
        "after correction the old-tail cue may at most hit the corrected \
         HEAD vector (far), never a stale window (near) — got {post_dist:?}, \
         which means a surplus window survived and is serving vanished text"
    );
}

#[test]
fn rechunk_backfills_records_written_before_the_probe() {
    let mut db = YantrikDB::new(":memory:", 32).unwrap();
    db.set_embedder(Box::new(TruncatingEmbedder {
        window: 400,
        dim: 32,
    }))
    .unwrap();

    // Written BEFORE any window is known: stored head-only, counted as
    // truncated — the state every pre-chunking corpus is in.
    let rid = record_defaults(&db, &long_text_with_tail(TAIL));
    for i in 0..5 {
        record_defaults(
            &db,
            &format!("{}{i}", "the quick brown fox sits idle. ".repeat(11)),
        );
    }
    assert_eq!(db.stats(None).unwrap().chunk_vectors, 0);

    db.detect_embedder_window().unwrap().expect("truncation");
    let (records, vectors) = db.rechunk_long_records().unwrap();
    assert_eq!(records, 1, "exactly the one overflowing record backfills");
    assert!(vectors >= 1);

    let hits = db.recall_text(TAIL, 3).unwrap();
    assert_eq!(
        hits.first().map(|r| r.rid.as_str()),
        Some(rid.as_str()),
        "after backfill the tail must find its parent"
    );

    // Idempotent: a second run has nothing to do.
    assert_eq!(db.rechunk_long_records().unwrap(), (0, 0));
}

#[test]
fn an_embedder_with_no_window_reports_no_truncation() {
    let mut db = YantrikDB::new(":memory:", 32).unwrap();
    db.set_embedder(Box::new(TruncatingEmbedder {
        // Larger than the probe's ceiling: nothing is ever clipped.
        window: 10_000_000,
        dim: 32,
    }))
    .unwrap();
    assert_eq!(db.detect_embedder_window().unwrap(), None);
    assert_eq!(db.embedder_window(), None);
    db.embed(&"z".repeat(200_000)).unwrap();
    assert_eq!(
        db.embedder_truncated_write_count(),
        0,
        "no window, no warning"
    );
    assert_eq!(db.stats(None).unwrap().embedder_window_chars, None);
}

// ── #273: an embedder the engine cannot reach (a Python callable) ─────

/// The shape of a store whose only embedder lives in the pyo3 wrapper: the
/// engine has none, so `detect_embedder_window()` cannot answer, and the
/// caller supplies the embedding instead. Before the fix this raised
/// "No embedder configured" while `has_embedder()` reported true.
#[test]
fn probe_accepts_an_embedder_the_engine_cannot_reach() {
    let db = YantrikDB::new(":memory:", 32).unwrap();
    let probe = TruncatingEmbedder {
        window: 1000,
        dim: 32,
    };
    assert!(!db.has_embedder(), "nothing attached on the engine side");

    let found = db
        .detect_embedder_window_with(|text| {
            probe
                .embed(text)
                .map_err(|e| crate::YantrikDbError::Inference(e.to_string()))
        })
        .unwrap()
        .expect("truncation must be detectable through the supplied embedder");

    assert!(
        (900..=1064).contains(&found),
        "detected window {found} should be near the real 1000"
    );
    assert_eq!(db.embedder_window(), Some(found));
    assert_eq!(
        db.stats(None).unwrap().embedder_window_chars,
        Some(found),
        "stats() must report the window the probe found"
    );
}

/// The backfill must embed the windows with the caller's embedder. Without
/// it the engine raised NoEmbedder on a store whose only embedder is
/// Python-side — a known window still produced no chunks.
#[test]
fn rechunk_embeds_windows_with_the_callers_embedder() {
    let db = YantrikDB::new(":memory:", 32).unwrap();
    let probe = TruncatingEmbedder {
        window: 400,
        dim: 32,
    };
    let embed = |text: &str| {
        probe
            .embed(text)
            .map_err(|e| crate::YantrikDbError::Inference(e.to_string()))
    };

    // Written the way the wrapper writes it: the vector is computed outside
    // the engine and passed in.
    let text = long_text_with_tail(TAIL);
    let vector = probe.embed(&text).unwrap();
    let rid = db
        .record(
            &text,
            "episodic",
            0.5,
            0.0,
            604_800.0,
            &serde_json::json!({}),
            &vector,
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    assert!(!rid.is_empty());
    assert_eq!(db.stats(None).unwrap().chunk_vectors, 0);

    db.detect_embedder_window_with(embed)
        .unwrap()
        .expect("truncation");

    let (records, vectors) = db.rechunk_long_records_with(embed).unwrap();
    assert_eq!(records, 1, "the one overflowing record backfills");
    assert!(vectors >= 1);
    assert_eq!(
        db.stats(None).unwrap().chunk_vectors as usize,
        vectors,
        "every written chunk vector must be visible in stats"
    );

    // Idempotent: nothing left to do.
    assert_eq!(db.rechunk_long_records_with(embed).unwrap(), (0, 0));
}

/// Concurrent backfills do the work of one: the Python binding runs
/// rechunk with the GIL released (#271), and two overlapping runs used to
/// both embed and write every window (ending consistent, at twice the
/// cost). The second now waits for the first and finds nothing left.
#[test]
fn concurrent_rechunks_do_the_work_once() {
    let db = YantrikDB::new(":memory:", 32).unwrap();
    let probe = TruncatingEmbedder {
        window: 400,
        dim: 32,
    };
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let embed = |text: &str| {
        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        probe
            .embed(text)
            .map_err(|e| crate::YantrikDbError::Inference(e.to_string()))
    };
    for i in 0..8 {
        let text = format!("{i} {}", long_text_with_tail(TAIL));
        let vector = probe.embed(&text).unwrap();
        db.record(
            &text,
            "episodic",
            0.5,
            0.0,
            604_800.0,
            &serde_json::json!({}),
            &vector,
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }
    db.detect_embedder_window_with(embed)
        .unwrap()
        .expect("truncation");

    calls.store(0, std::sync::atomic::Ordering::Relaxed);
    let barrier = std::sync::Barrier::new(3);
    let results: Vec<(usize, usize)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..3)
            .map(|_| {
                s.spawn(|| {
                    barrier.wait();
                    db.rechunk_long_records_with(embed).unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let records: usize = results.iter().map(|r| r.0).sum();
    let vectors: usize = results.iter().map(|r| r.1).sum();
    assert_eq!(records, 8, "{results:?}");
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::Relaxed),
        vectors,
        "one embed per written window, none repeated: {results:?}"
    );
    assert_eq!(db.stats(None).unwrap().chunk_vectors as usize, vectors);
}

/// The batch backfill hands many records' windows to one `embed` call:
/// the Python binding re-takes the GIL once per call, so per-record calls
/// cost one GIL handoff per record beside a busy Python thread (#271).
#[test]
fn batch_rechunk_embeds_many_records_per_call() {
    let db = YantrikDB::new(":memory:", 32).unwrap();
    let probe = TruncatingEmbedder {
        window: 400,
        dim: 32,
    };
    let one = |text: &str| {
        probe
            .embed(text)
            .map_err(|e| crate::YantrikDbError::Inference(e.to_string()))
    };
    for i in 0..8 {
        let text = format!("{i} {}", long_text_with_tail(TAIL));
        db.record(
            &text,
            "episodic",
            0.5,
            0.0,
            604_800.0,
            &serde_json::json!({}),
            &probe.embed(&text).unwrap(),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }
    db.detect_embedder_window_with(one)
        .unwrap()
        .expect("truncation");

    let calls = std::sync::atomic::AtomicUsize::new(0);
    let (records, vectors) = db
        .rechunk_long_records_with_batch(|texts: &[&str]| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            texts.iter().map(|t| one(t)).collect()
        })
        .unwrap();
    assert_eq!(records, 8);
    assert!(vectors < 256, "the fixture must fit one group: {vectors}");
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "{vectors} windows of 8 records fit one call"
    );
    assert_eq!(db.stats(None).unwrap().chunk_vectors as usize, vectors);
}

// ── caller-supplied windows (#276): a caller that embeds outside the
// engine hands the window vectors over at write time ──

/// A store whose window was probed through a caller-side embedder (the
/// engine has none of its own, like a Python `set_embedder` store), plus
/// that embedder.
fn caller_embedder_store(dim: usize) -> (YantrikDB, TruncatingEmbedder) {
    let db = YantrikDB::new(":memory:", dim).unwrap();
    let probe = TruncatingEmbedder { window: 400, dim };
    db.detect_embedder_window_with(|text: &str| {
        probe
            .embed(text)
            .map_err(|e| crate::YantrikDbError::Inference(e.to_string()))
    })
    .unwrap()
    .expect("truncation");
    (db, probe)
}

/// `(head vector, windows)` for `text`, laid out under `window` the way
/// a caller embedding outside the engine does it.
fn caller_windows(
    probe: &TruncatingEmbedder,
    text: &str,
    window: usize,
) -> (Vec<f32>, Vec<(usize, Vec<f32>)>) {
    let head = probe.embed(text).unwrap();
    let chunks = YantrikDB::chunk_ranges_for_window(text, window)
        .into_iter()
        .enumerate()
        .map(|(i, (a, b))| (i + 1, probe.embed(&text[a..b]).unwrap()))
        .collect();
    (head, chunks)
}

fn record_with_windows(
    db: &YantrikDB,
    text: &str,
    head: &[f32],
    chunks: &[(usize, Vec<f32>)],
    window: usize,
) -> crate::error::Result<String> {
    db.record_with_idempotency_and_chunks(
        text,
        "episodic",
        0.5,
        0.0,
        604_800.0,
        &serde_json::json!({}),
        head,
        "default",
        0.8,
        "general",
        "user",
        None,
        None,
        None,
        chunks,
        window,
    )
}

fn record_vector(db: &YantrikDB, text: &str, v: &[f32]) -> String {
    db.record(
        text,
        "episodic",
        0.5,
        0.0,
        604_800.0,
        &serde_json::json!({}),
        v,
        "default",
        0.8,
        "general",
        "user",
        None,
    )
    .unwrap()
}

fn vector_recall(db: &YantrikDB, q: &[f32], k: usize) -> Vec<crate::types::RecallResult> {
    db.recall(
        q, k, None, None, false, false, None, true, None, None, None, None, None, false, None, None,
    )
    .unwrap()
}

fn stored_chunk_rows(db: &YantrikDB) -> i64 {
    db.conn()
        .query_row("SELECT COUNT(*) FROM memory_chunks", [], |r| r.get(0))
        .unwrap()
}

#[test]
fn caller_supplied_windows_make_the_tail_findable_at_write_time() {
    // dim 256 for the same collision reason as the record_text test above.
    let (db, probe) = caller_embedder_store(256);
    let window = db.chunk_window().expect("probed");
    // Decoys shaped like the long record's head, so its head vector alone
    // cannot win a query made from its tail.
    for i in 0..5 {
        let decoy = format!("{}{i}", "the quick brown fox sits idle. ".repeat(11));
        record_vector(&db, &decoy, &probe.embed(&decoy).unwrap());
    }
    let text = long_text_with_tail(TAIL);
    let (head, chunks) = caller_windows(&probe, &text, window);
    assert!(chunks.len() > 1 && chunks.len() < crate::vector::chunk::MAX_CHUNKS);
    let rid = record_with_windows(&db, &text, &head, &chunks, window).unwrap();

    // Windows exist straight after the write, no backfill.
    assert_eq!(stored_chunk_rows(&db), chunks.len() as i64);
    assert_eq!(db.stats(None).unwrap().embedder_chunked_writes, 1);

    // Vector lane only: no query text, so the keyword lane cannot answer.
    let hits = vector_recall(&db, &probe.embed(TAIL).unwrap(), 3);
    assert_eq!(
        hits.first().map(|r| r.rid.as_str()),
        Some(rid.as_str()),
        "a tail-only query must find the record at rank 1"
    );
    let (a, b) = hits[0].best_span.expect("long record carries a span");
    assert!(
        hits[0].text[a..b].contains("ZURICH-QUANTUM-9"),
        "the span must land on the window that matched, got {a}..{b}"
    );
    // A backfill finds nothing left to do: write and backfill share geometry.
    assert_eq!(
        db.rechunk_long_records_with(|t: &str| probe
            .embed(t)
            .map_err(|e| crate::YantrikDbError::Inference(e.to_string())))
            .unwrap(),
        (0, 0)
    );
}

#[test]
fn malformed_caller_windows_are_refused_before_any_write() {
    let (db, probe) = caller_embedder_store(32);
    let window = db.chunk_window().unwrap();
    let text = long_text_with_tail(TAIL);
    let (head, chunks) = caller_windows(&probe, &text, window);

    // Indices must be exactly 1..=n.
    let mut zero_based = chunks.clone();
    for (i, c) in zero_based.iter_mut().enumerate() {
        c.0 = i;
    }
    assert!(matches!(
        record_with_windows(&db, &text, &head, &zero_based, window).unwrap_err(),
        crate::YantrikDbError::InvalidEmbedding {
            path: "record#chunk",
            ..
        }
    ));
    // Every window vector meets the embedding contract.
    let mut wrong_dim = chunks.clone();
    wrong_dim[0].1.push(0.0);
    assert!(matches!(
        record_with_windows(&db, &text, &head, &wrong_dim, window).unwrap_err(),
        crate::YantrikDbError::InvalidEmbedding {
            path: "record#chunk",
            ..
        }
    ));
    let mut non_finite = chunks;
    non_finite[0].1[0] = f32::NAN;
    assert!(record_with_windows(&db, &text, &head, &non_finite, window).is_err());

    assert_eq!(
        db.stats(None).unwrap().active_memories,
        0,
        "nothing written"
    );
    assert_eq!(stored_chunk_rows(&db), 0);
}

#[test]
fn windows_that_do_not_match_the_stored_geometry_are_dropped_for_the_backfill() {
    let (db, probe) = caller_embedder_store(32);
    let window = db.chunk_window().unwrap();
    let embed = |t: &str| {
        probe
            .embed(t)
            .map_err(|e| crate::YantrikDbError::Inference(e.to_string()))
    };

    // Laid out under a window the engine no longer chunks under.
    let text = long_text_with_tail(TAIL);
    let stale = window + 64;
    let (head, chunks) = caller_windows(&probe, &text, stale);
    record_with_windows(&db, &text, &head, &chunks, stale).unwrap();
    // The right window, but not the engine's window count for this text.
    let text2 = format!("2 {text}");
    let (head2, mut chunks2) = caller_windows(&probe, &text2, window);
    chunks2.pop();
    record_with_windows(&db, &text2, &head2, &chunks2, window).unwrap();
    // The engine's ingest sanitizer cuts a leaked tool-call tail, so the
    // stored text is not the text the windows were laid out over.
    let text3 = format!("3 {text}</text>\n<parameter name=\"memory_type\">episodic");
    let (head3, chunks3) = caller_windows(&probe, &text3, window);
    record_with_windows(&db, &text3, &head3, &chunks3, window).unwrap();

    assert_eq!(db.stats(None).unwrap().active_memories, 3);
    assert_eq!(
        stored_chunk_rows(&db),
        0,
        "a window set laid out for other geometry must not be stored"
    );
    assert_eq!(db.stats(None).unwrap().embedder_chunked_writes, 0);
    // All three are head-only, so the backfill mints them under the
    // engine's own geometry.
    let (records, _) = db.rechunk_long_records_with(embed).unwrap();
    assert_eq!(records, 3);
}

#[test]
fn queued_route_drops_caller_windows_without_failing_the_write() {
    // During a reembed cutover the record goes to the oplog and is
    // materialized under the NEW embedder; old-space windows have no place
    // there (the cutover deletes every chunk row in the same unit).
    let (db, probe) = caller_embedder_store(32);
    let window = db.chunk_window().unwrap();
    let text = long_text_with_tail(TAIL);
    let (head, chunks) = caller_windows(&probe, &text, window);
    db.write_router.switch_to_queueing();
    let rid = record_with_windows(&db, &text, &head, &chunks, window).unwrap();
    assert!(!rid.is_empty());
    assert_eq!(stored_chunk_rows(&db), 0);
    assert_eq!(db.stats(None).unwrap().embedder_chunked_writes, 0);
}

// ── #277: chunk rows minted under the old (head-clustered) capped
// geometry are dropped at open and rebuilt by the backfill ──

/// The windows `chunk_ranges` returned before #277 for a text that needs
/// more than MAX_CHUNKS windows: the first 16 consecutive ones.
fn head_clustered_ranges(text: &str, window: usize) -> Vec<(usize, usize)> {
    let overlap = (window / 5).max(1);
    let stride = window - overlap;
    (1..=crate::vector::chunk::MAX_CHUNKS)
        .map(|k| (k * stride, (k * stride + window).min(text.len())))
        .collect()
}

const MID: &str = "OBSIDIAN-LANTERN-44 keeps the ferry ledger";

/// A capped record: ~12.6k chars under a ~400-char window needs ~40
/// windows. MID is written into new window 3, so the term scan (which
/// only reads the record's head and chunk windows) can find it, and an
/// old-geometry ordinal points its snippet somewhere else.
fn capped_text(window: usize) -> String {
    let filler = "the quick brown fox sits idle. ";
    let mut text = format!("{}{TAIL}", filler.repeat(402));
    let (a, b) = crate::vector::chunk::chunk_ranges(&text, window)[2];
    let at = a + (b - a - MID.len()) / 2;
    text.replace_range(at..at + MID.len(), MID);
    text
}

fn geometry_embedder() -> Box<FingerprintedTruncatingEmbedder> {
    Box::new(FingerprintedTruncatingEmbedder {
        inner: TruncatingEmbedder {
            window: 400,
            dim: 256,
        },
        fp: "sha256:geometry-test",
    })
}

fn chunk_rows(db: &YantrikDB, rid: &str) -> Vec<(i64, Vec<f32>)> {
    let conn = db.conn();
    let mut stmt = conn
        .prepare("SELECT chunk_idx, embedding FROM memory_chunks WHERE rid = ?1 ORDER BY chunk_idx")
        .unwrap();
    stmt.query_map([rid], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            crate::serde_helpers::deserialize_f32(&r.get::<_, Vec<u8>>(1)?),
        ))
    })
    .unwrap()
    .map(|r| r.unwrap())
    .collect()
}

fn geometry_meta(db: &YantrikDB) -> Option<String> {
    db.conn()
        .query_row(
            "SELECT value FROM meta WHERE key = 'chunk_geometry_version'",
            [],
            |r| r.get(0),
        )
        .ok()
}

#[test]
fn a_fresh_store_is_stamped_with_the_current_geometry() {
    let db = YantrikDB::new(":memory:", 32).unwrap();
    assert_eq!(geometry_meta(&db).as_deref(), Some("2"));
}

#[test]
fn upgrade_drops_old_geometry_windows_and_rechunk_rebuilds_them() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("geometry.db");
    let path = path.to_str().unwrap();
    let probe = TruncatingEmbedder {
        window: 400,
        dim: 256,
    };
    let small = format!(
        "{}a short tail",
        "the quick brown fox sits idle. ".repeat(20)
    );

    // A store as an engine before #277 left it: the capped record carries
    // the 16 head-clustered windows, and there is no geometry key.
    let (window, text, capped, under_cap, under_cap_rows) = {
        let mut db = YantrikDB::new(path, 256).unwrap();
        db.set_embedder(geometry_embedder()).unwrap();
        let window = db.detect_embedder_window().unwrap().expect("truncation");
        let text = capped_text(window);
        let capped = record_defaults(&db, &text);
        let under_cap = record_defaults(&db, &small);
        let old = head_clustered_ranges(&text, window);
        assert_ne!(
            old,
            crate::vector::chunk::chunk_ranges(&text, window),
            "the fixture must be a record whose windows #277 changed"
        );
        let mid = text.find(MID).unwrap();
        for (a, b) in [(0, window), old[2]] {
            assert!(
                !(a <= mid && mid + MID.len() <= b),
                "MID must not sit in the head or in old window 3"
            );
        }
        {
            let conn = db.conn();
            conn.execute("DELETE FROM memory_chunks WHERE rid = ?1", [&capped])
                .unwrap();
            for (i, (a, b)) in old.iter().enumerate() {
                let v = probe.embed(&text[*a..*b]).unwrap();
                conn.execute(
                    "INSERT INTO memory_chunks (rid, chunk_idx, embedding) VALUES (?1, ?2, ?3)",
                    rusqlite::params![
                        capped,
                        (i + 1) as i64,
                        crate::serde_helpers::serialize_f32(&v)
                    ],
                )
                .unwrap();
            }
            conn.execute("DELETE FROM meta WHERE key = 'chunk_geometry_version'", [])
                .unwrap();
        }
        let under_cap_rows = chunk_rows(&db, &under_cap);
        assert!(!under_cap_rows.is_empty() && under_cap_rows.len() < 16);
        (window, text, capped, under_cap, under_cap_rows)
    };

    // Open with this engine.
    let mut db = YantrikDB::new(path, 256).unwrap();
    db.set_embedder(geometry_embedder()).unwrap();
    assert_eq!(db.embedder_window(), Some(window));

    // Right after the upgrade, the snippet lands on the text that matched.
    let hits = db.recall_text(MID, 5).unwrap();
    let hit = hits
        .iter()
        .find(|r| r.rid == capped)
        .expect("the capped record is found");
    let (a, b) = hit.best_span.expect("a long record carries a span");
    assert!(
        hit.text[a..b].contains("OBSIDIAN"),
        "snippet {a}..{b} must cover the matched phrase"
    );
    assert!(
        chunk_rows(&db, &capped).is_empty(),
        "old-geometry rows dropped"
    );
    assert_eq!(
        chunk_rows(&db, &under_cap),
        under_cap_rows,
        "a record under the cap keeps its windows"
    );
    assert_eq!(geometry_meta(&db).as_deref(), Some("2"));

    // The backfill rebuilds the record under the new geometry.
    let (records, _) = db.rechunk_long_records().unwrap();
    assert_eq!(records, 1, "only the purged record needed windows");
    let rebuilt = chunk_rows(&db, &capped);
    let expected: Vec<(i64, Vec<f32>)> = crate::vector::chunk::chunk_ranges(&text, window)
        .iter()
        .enumerate()
        .map(|(i, (a, b))| ((i + 1) as i64, probe.embed(&text[*a..*b]).unwrap()))
        .collect();
    assert_eq!(rebuilt, expected, "rows minted under the spread geometry");
    let hits = db.recall_text(TAIL, 3).unwrap();
    assert_eq!(hits.first().map(|r| r.rid.as_str()), Some(capped.as_str()));
    let (a, b) = hits[0].best_span.unwrap();
    assert!(hits[0].text[a..b].contains("ZURICH-QUANTUM-9"));
    drop(db);

    // Idempotent: the next open finds the current version and purges nothing.
    let db = YantrikDB::new(path, 256).unwrap();
    assert_eq!(chunk_rows(&db, &capped), expected);
    assert_eq!(chunk_rows(&db, &under_cap), under_cap_rows);
}

#[test]
fn a_store_from_a_newer_geometry_is_left_alone() {
    // An older binary opening a store a newer one stamped must neither
    // purge its rows nor rewind the key.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("newer.db");
    let path = path.to_str().unwrap();
    let (capped, rows) = {
        let mut db = YantrikDB::new(path, 256).unwrap();
        db.set_embedder(geometry_embedder()).unwrap();
        let window = db.detect_embedder_window().unwrap().expect("truncation");
        let capped = record_defaults(&db, &capped_text(window));
        let rows = chunk_rows(&db, &capped);
        assert_eq!(rows.len(), crate::vector::chunk::MAX_CHUNKS);
        db.conn()
            .execute(
                "UPDATE meta SET value = '3' WHERE key = 'chunk_geometry_version'",
                [],
            )
            .unwrap();
        (capped, rows)
    };
    let db = YantrikDB::new(path, 256).unwrap();
    assert_eq!(chunk_rows(&db, &capped), rows);
    assert_eq!(geometry_meta(&db).as_deref(), Some("3"));
}

// ── #317/#406: caller-declared (Python-side) embedder identity ────────

fn window_meta(db: &YantrikDB) -> (Option<String>, Option<String>) {
    let conn = db.conn();
    let digest = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'embedder_window_digest'",
            [],
            |r| r.get(0),
        )
        .ok();
    let chars = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'embedder_window_chars'",
            [],
            |r| r.get(0),
        )
        .ok();
    (digest, chars)
}

fn attach_plain_truncating(db: &mut YantrikDB) {
    db.set_embedder(Box::new(TruncatingEmbedder {
        window: 1000,
        dim: 32,
    }))
    .unwrap();
}

fn attach_fingerprinted_engine_embedder(db: &mut YantrikDB) {
    db.set_embedder(Box::new(FingerprintedTruncatingEmbedder {
        inner: TruncatingEmbedder {
            window: 1000,
            dim: 32,
        },
        fp: "blake3:bundled-model",
    }))
    .unwrap();
}

#[test]
fn a_declared_runtime_identity_persists_the_window_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("declared.db");
    let p = path.to_str().unwrap().to_string();

    let found;
    {
        let mut db = YantrikDB::new(&p, 32).unwrap();
        attach_plain_truncating(&mut db);
        db.set_runtime_embedder_identity(Some("test/truncating-v1"));
        found = db.detect_embedder_window().unwrap().expect("truncation");
        assert!(db.embedder_window_persisted(), "declared identity persists");
        assert_eq!(db.window_identity().as_deref(), Some("test/truncating-v1"));
        assert_eq!(window_meta(&db).0.as_deref(), Some("test/truncating-v1"));
        let s = db.stats(None).unwrap();
        assert!(s.embedder_window_persisted);
        assert_eq!(s.embedder_window_chars, Some(found));
    }
    {
        // Reopen with no override: the engine digest is None → nothing adopted.
        let mut db = YantrikDB::new(&p, 32).unwrap();
        attach_plain_truncating(&mut db);
        assert_eq!(db.embedder_window(), None, "no identity, no adoption");
        db.set_runtime_embedder_identity(Some("test/truncating-v1"));
        assert_eq!(
            db.embedder_window(),
            Some(found),
            "same declared identity adopts without a re-probe"
        );
        // Review on #410: the case the feature exists for — a reopened store
        // whose window came from the file — must report it as persisted.
        let s = db.stats(None).unwrap();
        assert!(
            s.embedder_window_persisted,
            "an adopted window is reported as persisted in stats()"
        );
        assert_eq!(s.embedder_window_chars, Some(found));
    }
    {
        // A different declared model must not inherit the window.
        let mut db = YantrikDB::new(&p, 32).unwrap();
        attach_plain_truncating(&mut db);
        db.set_runtime_embedder_identity(Some("other/model-v2"));
        assert_eq!(db.embedder_window(), None, "a different identity resets");
        assert_eq!(db.window_identity().as_deref(), Some("other/model-v2"));
        assert!(
            !db.embedder_window_persisted(),
            "a reset window is not reported as persisted"
        );
    }
}

#[test]
fn a_caller_attached_identity_outranks_the_engines_own_digest() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bundled.db");
    let p = path.to_str().unwrap().to_string();

    let found;
    {
        let mut db = YantrikDB::new(&p, 32).unwrap();
        // with_default() shape: the engine already has its own digest.
        attach_fingerprinted_engine_embedder(&mut db);
        assert_eq!(
            db.window_identity().as_deref(),
            Some("blake3:bundled-model")
        );
        // A Python embedder is attached and declares a different identity.
        db.set_runtime_embedder_identity(Some("py/model-a"));
        assert_eq!(db.window_identity().as_deref(), Some("py/model-a"));
        found = db.detect_embedder_window().unwrap().expect("truncation");
        assert!(db.embedder_window_persisted());
        // Saved under the declared identity, NOT under the engine's digest.
        assert_eq!(window_meta(&db).0.as_deref(), Some("py/model-a"));
        assert_eq!(window_meta(&db).1, Some(found.to_string()));
    }
    {
        // Reopen with the engine embedder only: the window must not be adopted.
        let mut db = YantrikDB::new(&p, 32).unwrap();
        attach_fingerprinted_engine_embedder(&mut db);
        assert_eq!(
            db.embedder_window(),
            None,
            "the engine digest must not adopt the Python embedder's window"
        );
    }
    {
        // Reopen and declare the same identity: adopted without re-probing.
        let mut db = YantrikDB::new(&p, 32).unwrap();
        attach_fingerprinted_engine_embedder(&mut db);
        db.set_runtime_embedder_identity(Some("py/model-a"));
        assert_eq!(db.embedder_window(), Some(found));
    }
}

/// An embedder of the engine takes over from a caller's: its own digest is the
/// key again, and the caller's window is not its window.
#[test]
fn an_engine_embedder_replaces_the_declared_identity() {
    let mut db = YantrikDB::new(":memory:", 32).unwrap();
    attach_plain_truncating(&mut db);
    db.set_runtime_embedder_identity(Some("py/model-a"));
    db.detect_embedder_window().unwrap().expect("truncation");

    attach_fingerprinted_engine_embedder(&mut db);
    assert_eq!(
        db.window_identity().as_deref(),
        Some("blake3:bundled-model")
    );
    assert_eq!(db.embedder_window(), None);
    assert!(!db.embedder_window_persisted());
}

#[test]
fn replacing_the_caller_attached_embedder_resets_the_window() {
    let mut db = YantrikDB::new(":memory:", 32).unwrap();
    attach_plain_truncating(&mut db);
    db.set_runtime_embedder_identity(Some("py/model-a"));
    let found = db.detect_embedder_window().unwrap().expect("truncation");
    assert_eq!(db.embedder_window(), Some(found));
    assert!(db.embedder_window_persisted());

    // Replace with another model: reset, and nothing is adopted for B.
    db.set_runtime_embedder_identity(Some("py/model-b"));
    assert_eq!(
        db.embedder_window(),
        None,
        "a replacement embedder resets the window"
    );
    assert!(
        !db.embedder_window_persisted(),
        "the flag clears with the window (review on #410)"
    );
    // Back to A: the persisted A window is adopted again.
    db.set_runtime_embedder_identity(Some("py/model-a"));
    assert_eq!(db.embedder_window(), Some(found));
    assert!(db.embedder_window_persisted());
    // An embedder that declares nothing: reset and no persistence.
    db.set_runtime_embedder_identity(None);
    assert_eq!(db.embedder_window(), None);
    assert!(!db.embedder_window_persisted());
}

#[test]
fn an_undeclared_caller_embedder_stays_in_process_only_and_stats_says_so() {
    let mut db = YantrikDB::new(":memory:", 32).unwrap();
    attach_fingerprinted_engine_embedder(&mut db);
    // The caller attaches an embedder that declares no fingerprint/digest.
    db.set_runtime_embedder_identity(None);
    let found = db.detect_embedder_window().unwrap().expect("truncation");
    assert!(found >= 900);
    assert!(
        !db.embedder_window_persisted(),
        "no identity -> nothing persisted"
    );
    let s = db.stats(None).unwrap();
    assert_eq!(
        s.embedder_window_chars,
        Some(found),
        "the window is known in-process"
    );
    assert!(
        !s.embedder_window_persisted,
        "stats() says it will not survive a reopen"
    );
    // Nothing was filed under the engine's digest either.
    assert_ne!(
        window_meta(&db).0.as_deref(),
        Some("blake3:bundled-model"),
        "an undeclared caller embedder must never persist under the engine digest"
    );
}

#[test]
fn blank_or_whitespace_identity_is_not_declared_and_inherits_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blank-identity.db");
    let p = path.to_str().unwrap().to_string();
    let found;
    {
        // A real model persists a window under its declared identity.
        let mut db = YantrikDB::new(&p, 32).unwrap();
        attach_plain_truncating(&mut db);
        db.set_runtime_embedder_identity(Some("py/model-a"));
        found = db.detect_embedder_window().unwrap().expect("truncation");
        assert!(db.embedder_window_persisted());
    }
    // Review on #410: two models that both carry `fingerprint = ""` (or
    // whitespace) must not count as one identity and share/inherit a window.
    for blank in [Some(""), Some("   \t"), Some("  py/model-a  ")] {
        let mut db = YantrikDB::new(&p, 32).unwrap();
        attach_plain_truncating(&mut db);
        db.set_runtime_embedder_identity(blank);
        if blank == Some("  py/model-a  ") {
            // Trimming means the padded value is the same identity.
            assert_eq!(db.window_identity().as_deref(), Some("py/model-a"));
            assert_eq!(db.embedder_window(), Some(found));
            assert!(db.embedder_window_persisted());
            continue;
        }
        assert_eq!(db.window_identity(), None, "blank is not declared");
        assert_eq!(
            db.embedder_window(),
            None,
            "a blank identity must not inherit the stored window"
        );
        assert!(!db.embedder_window_persisted());
        let probe = db.detect_embedder_window().unwrap().expect("truncation");
        assert!(probe >= 900);
        assert!(
            !db.embedder_window_persisted(),
            "a blank identity never persists"
        );
        assert!(!db.stats(None).unwrap().embedder_window_persisted);
    }
}
