//! Chunked embeddings — one record, N vectors.
//!
//! A truncating embedder (all-MiniLM-L6-v2: 256 tokens) silently drops
//! every token past its window; measured on a production install, 73%
//! of records exceeded it and a fragment from a record's END retrieved
//! its parent 8% of the time. Chunking is the fix half of that defect
//! (detection shipped as `detect_embedder_window`): when a record's
//! text exceeds the embedder's known window, the engine embeds
//! overlapping windows of it and indexes each under a synthetic key.
//! Retrieval collapses those keys back to the parent rid, so the
//! record is findable from any part of its text. Measured on the
//! corpus that surfaced the defect: MRR 0.057 → 0.395 (7×), beating an
//! embedder swap on every metric. See docs/chunked_embeddings_design.md.
//!
//! This module owns the two pure pieces both layers share: the chunk
//! KEY encoding (vector layer collapses keys; engine layer mints and
//! tombstones them) and the window GEOMETRY (engine layer slices text;
//! tests reason about coverage).

/// Separator between a parent rid and a chunk ordinal. Rids are UUIDv7
/// strings — `#` cannot appear in one, so `parent_of` is unambiguous.
/// Index keys are opaque strings at every layer (HNSW, delta, cold),
/// which is what makes a synthetic key legal in the first place.
const CHUNK_SEP: &str = "#c";

/// Hard ceiling on chunks per record. Bounds delta-index slot
/// consumption (a chunked write reserves 1+N slots against delta_max)
/// and pathological inputs. The production corpus that motivated this
/// maxes out at ~5 windows.
pub const MAX_CHUNKS: usize = 16;

/// The index key for chunk `idx` (1-based) of `rid`. Chunk 0 is the
/// record's own embedding under the plain rid — it never gets a
/// synthetic key.
pub fn chunk_key(rid: &str, idx: usize) -> String {
    debug_assert!(idx >= 1, "chunk 0 lives under the plain rid");
    format!("{rid}{CHUNK_SEP}{idx}")
}

/// The parent rid of an index key: strips a `#c<digits>` suffix, and
/// returns the key untouched when it is a plain rid.
///
/// Strict about the suffix (`#c` followed by ONLY digits) so a
/// hypothetical user key containing `#c` mid-string is not mangled —
/// collapse must never merge two records that are actually distinct.
pub fn parent_of(key: &str) -> &str {
    parent_and_idx(key).0
}

/// The parent rid AND chunk ordinal of an index key: `("rid", 3)` for
/// `rid#c3`, `("rid", 0)` for a plain rid (chunk 0 is the head window,
/// stored under the plain rid). Same strictness as [`parent_of`].
pub fn parent_and_idx(key: &str) -> (&str, u32) {
    if let Some(pos) = key.rfind(CHUNK_SEP) {
        let suffix = &key[pos + CHUNK_SEP.len()..];
        if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(idx) = suffix.parse::<u32>() {
                return (&key[..pos], idx);
            }
        }
    }
    (key, 0)
}

/// Collapse `(key, distance)` search results to at most one entry per
/// PARENT rid, keeping the lowest distance, preserving ascending-
/// distance order of the survivors. Input must be sorted ascending by
/// distance (both HNSW and the delta merge already guarantee it), so
/// the first occurrence of a parent is its best window and later ones
/// drop — one pass, no re-sort.
pub fn collapse_to_parents(results: Vec<(String, f64)>) -> Vec<(String, f64)> {
    collapse_to_parents_indexed(results)
        .into_iter()
        .map(|(rid, dist, _)| (rid, dist))
        .collect()
}

/// [`collapse_to_parents`] that also reports WHICH window won: the
/// third element is the winning chunk ordinal (0 = the head window /
/// plain rid). This is what lets recall surface the matched window of
/// a long record as a snippet instead of shipping the whole text.
pub fn collapse_to_parents_indexed(results: Vec<(String, f64)>) -> Vec<(String, f64, u32)> {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut out: Vec<(String, f64, u32)> = Vec::with_capacity(results.len());
    for (key, dist) in results {
        let (parent, idx) = parent_and_idx(&key);
        if seen.insert(parent.to_string()) {
            out.push((parent.to_string(), dist, idx));
        }
    }
    out
}

/// The character windows to embed for a text of `len` chars under an
/// embedder window of `window` chars: chunk 0 is `[0, window)` (the
/// existing head embedding — NOT returned here), and this returns the
/// ranges for chunks 1.. — each `window` wide with `window / 5`
/// overlap (20%, mirroring the 200/40-token prototype the 7× result
/// was measured with), until the text is covered or [`MAX_CHUNKS`] is
/// reached.
///
/// Returns an empty vec when the text fits the window. A tail window is
/// emitted whenever ANY chars remain uncovered, however few. (An earlier
/// version dropped a tail adding fewer than `overlap` new chars, with a
/// comment claiming the previous window already covered it — it did not:
/// the previous window ended exactly where the sliver began, so the last
/// up-to-`overlap-1` chars of a record just over the window were embedded
/// in NO chunk. A one-char-over record lost its final char from the
/// vector space entirely — the bounded version of stored-but-unfindable.)
///
/// Ranges are BYTE offsets aligned down to `char` boundaries, so
/// slicing `&text[a..b]` is always valid UTF-8. Alignment can shift a
/// boundary by at most 3 bytes, which the 20% overlap absorbs.
///
/// When the text needs more than [`MAX_CHUNKS`] windows, full coverage
/// is arithmetically impossible (16 × window < text). The first
/// implementation kept the first 16 consecutive windows, which left
/// everything past them in NO vector: a 272,000-char record under a
/// 7,473-char window covered 97,158 chars (36%) and a query matching
/// only its tail returned nothing, while the module promise above says
/// the record is findable from any part of its text. Under the cap the
/// windows are therefore SPREAD over the whole text instead — first
/// window still overlapping chunk 0, last window ending exactly at
/// `len` — so every region is sampled and the tail is always embedded.
pub fn chunk_ranges(text: &str, window: usize) -> Vec<(usize, usize)> {
    let len = text.len();
    if window == 0 || len <= window {
        return Vec::new();
    }
    let overlap = (window / 5).max(1);
    let stride = window - overlap;
    let mut out = Vec::new();
    let mut start = stride;
    // Chunk 0 covered [0, window); each next window must add new text.
    let mut covered_to = window;
    while start < len && out.len() < MAX_CHUNKS {
        let end = (start + window).min(len);
        if end <= covered_to + overlap.min(len.saturating_sub(covered_to)) && end < len {
            // Defensive: cannot happen with stride > 0, but never loop.
            break;
        }
        let a = floor_char_boundary(text, start);
        let b = floor_char_boundary(text, end).max(a);
        if b > a {
            out.push((a, b));
        }
        covered_to = end;
        if end == len {
            break;
        }
        start += stride;
    }

    // Hit the cap with text still uncovered: re-space the windows so the
    // sample spans the whole record instead of clustering at its head.
    if out.len() == MAX_CHUNKS && covered_to < len {
        out.clear();
        let last_start = len - window; // ends exactly at len
        let span = last_start.saturating_sub(stride);
        for i in 0..MAX_CHUNKS {
            // u64: `span * i` overflows a 32-bit usize (wasm32) once the
            // text passes about 286 MB.
            let s = stride + (span as u64 * i as u64 / (MAX_CHUNKS as u64 - 1)) as usize;
            let e = (s + window).min(len);
            let a = floor_char_boundary(text, s);
            let b = floor_char_boundary(text, e).max(a);
            if b > a {
                out.push((a, b));
            }
        }
    }
    out
}

/// Largest byte index `<= i` that is a char boundary. (Stable-Rust
/// stand-in for `str::floor_char_boundary`.)
fn floor_char_boundary(s: &str, i: usize) -> usize {
    if i >= s.len() {
        return s.len();
    }
    let mut j = i;
    while j > 0 && !s.is_char_boundary(j) {
        j -= 1;
    }
    j
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_char_of_a_barely_oversized_text_is_in_some_chunk() {
        // The tail-sliver gap: a record just over the window used to get
        // NO second chunk, so its final chars were embedded nowhere.
        // Coverage is the invariant — head window [0, window) plus the
        // returned ranges must reach len — for every sliver size from one
        // char up to a full extra window.
        let window = 100;
        for extra in [1usize, 5, 19, 20, 21, 99, 100] {
            let text = "a".repeat(window + extra);
            let ranges = chunk_ranges(&text, window);
            let covered = ranges.iter().map(|&(_, b)| b).max().unwrap_or(window);
            assert_eq!(
                covered,
                text.len(),
                "text of window+{extra} chars must be fully covered; got ranges {ranges:?}"
            );
        }
    }

    #[test]
    fn chunk_key_roundtrips_through_parent_of() {
        let rid = "019fcea7-f941-7d9d-bc96-9882a8704026";
        for idx in [1, 2, 9, 16] {
            assert_eq!(parent_of(&chunk_key(rid, idx)), rid);
        }
    }

    #[test]
    fn plain_rid_is_its_own_parent() {
        let rid = "019fcea7-f941-7d9d-bc96-9882a8704026";
        assert_eq!(parent_of(rid), rid);
    }

    #[test]
    fn non_numeric_suffix_is_not_a_chunk_key() {
        // A user-supplied key containing '#c' mid-string must not be
        // mangled — collapse must never merge distinct records.
        assert_eq!(parent_of("note#cool"), "note#cool");
        assert_eq!(parent_of("x#c"), "x#c");
        assert_eq!(parent_of("x#c1a"), "x#c1a");
    }

    #[test]
    fn collapse_keeps_best_window_per_parent_in_order() {
        let results = vec![
            ("a#c2".to_string(), 0.10),
            ("b".to_string(), 0.20),
            ("a".to_string(), 0.30),
            ("b#c1".to_string(), 0.40),
            ("c#c3".to_string(), 0.50),
        ];
        let collapsed = collapse_to_parents(results);
        assert_eq!(
            collapsed,
            vec![
                ("a".to_string(), 0.10),
                ("b".to_string(), 0.20),
                ("c".to_string(), 0.50),
            ]
        );
    }

    #[test]
    fn short_text_needs_no_chunks() {
        assert!(chunk_ranges("hello", 100).is_empty());
        let exactly = "x".repeat(100);
        assert!(chunk_ranges(&exactly, 100).is_empty());
    }

    #[test]
    fn ranges_cover_the_tail() {
        let text = "y".repeat(1000);
        let ranges = chunk_ranges(&text, 300);
        assert!(!ranges.is_empty());
        // The final range must reach the end of the text — the whole
        // point is that the tail becomes findable.
        assert_eq!(ranges.last().unwrap().1, 1000);
        // Every range is at most one window wide and non-empty.
        for (a, b) in &ranges {
            assert!(b > a && b - a <= 300);
        }
        // Consecutive windows overlap (no gaps).
        let mut covered = 300; // chunk 0
        for (a, b) in &ranges {
            assert!(*a <= covered, "gap before {a} (covered to {covered})");
            covered = covered.max(*b);
        }
        assert_eq!(covered, 1000);
    }

    #[test]
    fn tiny_tail_sliver_gets_its_own_window() {
        // window 300, overlap 60, stride 240. len 310: this test used to
        // assert the 10-char tail was DROPPED, pinning the very defect —
        // its comment claimed the sliver was "already covered", but chunk
        // 0 ends at 300 and nothing else existed, so chars 300..310 were
        // embedded nowhere. The tail window [240, 310) carries the sliver
        // with a stride's worth of preceding context.
        let text = "z".repeat(310);
        let ranges = chunk_ranges(&text, 300);
        assert_eq!(ranges, vec![(240, 310)]);
    }

    #[test]
    fn chunk_count_is_capped() {
        let text = "w".repeat(1_000_000);
        assert!(chunk_ranges(&text, 300).len() <= MAX_CHUNKS);
    }

    #[test]
    fn capped_record_embeds_its_tail_not_just_its_head() {
        // 272k chars under a 7.4k window needs 46 windows; 16 are allowed.
        // Keeping the FIRST 16 left everything past char ~97k in no vector,
        // so a query matching only the tail could not reach the record at
        // all — while the module promises any-part findability. Under the
        // cap the windows must span the whole text, tail included.
        let window = 7_473;
        let len = 272_000;
        let text = "a".repeat(len);
        let ranges = chunk_ranges(&text, window);
        assert_eq!(ranges.len(), MAX_CHUNKS);
        assert_eq!(
            ranges.last().unwrap().1,
            len,
            "the last window must end at the end of the text"
        );
        assert!(
            ranges.last().unwrap().0 > len / 2,
            "the sample must reach the second half (last window starts at {})",
            ranges.last().unwrap().0
        );
        // Spread, not a head cluster: consecutive starts are more than one
        // window apart, which is the whole point of sampling a capped text.
        for pair in ranges.windows(2) {
            assert!(
                pair[1].0 > pair[0].1,
                "capped windows are a sample, not a contiguous run"
            );
        }
        // Every window stays within bounds and is at most one window wide.
        for (a, b) in &ranges {
            assert!(b > a && b - a <= window && *b <= len);
        }
    }

    #[test]
    fn under_the_cap_every_char_is_still_covered() {
        // The cap must not change the geometry of records that fit within
        // it: contiguous, overlapping windows that reach the end.
        let window = 300;
        let text = "q".repeat(window * 10); // 10 windows needed, cap is 16
        let ranges = chunk_ranges(&text, window);
        assert!(ranges.len() < MAX_CHUNKS);
        let mut covered = window;
        for (a, b) in &ranges {
            assert!(*a <= covered, "gap before {a} (covered to {covered})");
            covered = covered.max(*b);
        }
        assert_eq!(covered, text.len());
    }

    #[test]
    fn ranges_respect_utf8_boundaries() {
        // Multi-byte chars straddling window edges must not panic.
        let text = "é".repeat(500); // 2 bytes each, 1000 bytes
        for (a, b) in chunk_ranges(&text, 300) {
            let _ = &text[a..b]; // would panic on a non-boundary
        }
    }
}
