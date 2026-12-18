//! The #447 keyword-lane shortcuts skip only work whose result is already
//! known, so a recall returns the same thing with and without them:
//!
//! 1. no FTS statement runs when the namespace has no active row;
//! 2. phase 2.5 runs each distinct anchor query once (repeats and ASCII case
//!    variants share one) and replays its rows for every occurrence;
//! 3. phase 2.5 is skipped when no row in scope is above its importance
//!    floor.
//!
//! Each test compares one recall with the shortcuts on against the same
//! recall with them off (results, scores to the bit, `why_retrieved`, and the
//! explain report minus wall times), and pins which FTS statements ran.

use super::*;
use crate::engine::recall::{
    FtsShortcuts, FTS_SHORTCUTS_IN_THIS_THREAD, FTS_STATEMENTS, RECALL_NOW_IN_THIS_THREAD,
};
use rand::{rngs::SmallRng, Rng, SeedableRng};

const DIM: usize = 16;
const ANCHOR_FLOOR: f64 = 0.5;
const QUERY: &str = "walrus pelican marmot";

fn unit_with_cos(rng: &mut SmallRng, c: f32) -> Vec<f32> {
    let mut tail: Vec<f32> = (1..DIM).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let n = tail.iter().map(|x| x * x).sum::<f32>().sqrt();
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut v = Vec::with_capacity(DIM);
    v.push(c);
    v.extend(tail.iter_mut().map(|x| *x / n * s));
    v
}

fn input(
    text: String,
    namespace: &str,
    memory_type: &str,
    importance: f64,
    embedding: Vec<f32>,
) -> RecordInput {
    RecordInput {
        idempotency_key: None,
        created_at: Some(1_790_000_000.0),
        text,
        memory_type: memory_type.to_string(),
        importance,
        valence: 0.0,
        half_life: 604800.0,
        metadata: serde_json::json!({}),
        embedding,
        namespace: namespace.to_string(),
        certainty: 0.8,
        domain: "general".to_string(),
        source: "user".to_string(),
        emotional_state: None,
    }
}

struct Fixture {
    db: YantrikDB,
    /// In `busy`: matches two of the three query words, has the only
    /// importance above the floor there (0.55), and sits far from the query
    /// vector, so only the phase 2.5 anchor scan puts it in `fts_rids`.
    anchor_target: String,
    /// In `quiet`: the one record holding the rare word `narwhal`, far from
    /// the query vector, so its keyword boost comes from the FTS lane alone.
    quiet_fts_only: String,
}

/// Namespaces:
/// - `busy`: 40 fillers near the query vector, 12 records with all three
///   words (phases 1 and 2 stay on the AND result), and the anchor target;
///   every other row at the 0.5 write default.
/// - `quiet`: keyword matches, none above the floor (0.5 and 0.3).
/// - `typed`: rows above the floor only of type `procedural`.
/// - `tiny`: one row at the floor (fewer rows than the store has above it).
/// - `ghost`: rows that exist but are all tombstoned.
/// - `empty`: never written.
fn fixture() -> Fixture {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let mut rng = SmallRng::seed_from_u64(447);
    let mut inputs = Vec::new();
    for i in 0..40 {
        inputs.push(input(
            format!("filler entry {i} on routine logistics"),
            "busy",
            "semantic",
            0.5,
            unit_with_cos(&mut rng, 0.9),
        ));
    }
    for i in 0..12 {
        inputs.push(input(
            format!("walrus pelican marmot entry {i} shared note"),
            "busy",
            "semantic",
            0.5,
            unit_with_cos(&mut rng, 0.5),
        ));
    }
    inputs.push(input(
        "walrus pelican target record without the third word".to_string(),
        "busy",
        "semantic",
        0.55,
        unit_with_cos(&mut rng, 0.2),
    ));
    for i in 0..10 {
        inputs.push(input(
            format!("walrus pelican marmot quiet entry {i}"),
            "quiet",
            "semantic",
            if i % 2 == 0 { 0.5 } else { 0.3 },
            unit_with_cos(&mut rng, 0.6),
        ));
    }
    inputs.push(input(
        "a single narwhal sighting logged in the quiet log".to_string(),
        "quiet",
        "semantic",
        0.5,
        unit_with_cos(&mut rng, 0.1),
    ));
    for i in 0..6 {
        let (ty, imp) = if i % 2 == 0 {
            ("procedural", 0.9)
        } else {
            ("semantic", 0.5)
        };
        inputs.push(input(
            format!("walrus pelican marmot typed entry {i}"),
            "typed",
            ty,
            imp,
            unit_with_cos(&mut rng, 0.6),
        ));
    }
    inputs.push(input(
        "walrus pelican marmot tiny entry".to_string(),
        "tiny",
        "semantic",
        0.5,
        unit_with_cos(&mut rng, 0.6),
    ));
    for i in 0..3 {
        inputs.push(input(
            format!("walrus pelican marmot ghost entry {i}"),
            "ghost",
            "semantic",
            0.9,
            unit_with_cos(&mut rng, 0.6),
        ));
    }
    let rids = db.record_batch(&inputs).unwrap();
    for rid in &rids[rids.len() - 3..] {
        assert!(db.forget(rid).unwrap());
    }
    db.search_state.load().vec_index.compact().unwrap();
    Fixture {
        db,
        anchor_target: rids[52].clone(),
        quiet_fts_only: rids[63].clone(),
    }
}

struct Recalled {
    results: serde_json::Value,
    explain: serde_json::Value,
    statements: Vec<(&'static str, String)>,
}

impl Recalled {
    fn count(&self, phase: &str) -> usize {
        self.statements.iter().filter(|(p, _)| *p == phase).count()
    }

    fn result(&self, rid: &str) -> Option<&serde_json::Value> {
        self.results
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["rid"] == rid)
    }

    fn pool_rows(&self, rid: &str) -> Vec<&serde_json::Value> {
        self.explain["pool"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["rid"] == rid)
            .collect()
    }
}

fn recall(
    db: &YantrikDB,
    top_k: usize,
    shortcuts: FtsShortcuts,
    query: &str,
    namespace: Option<&str>,
    memory_type: Option<&str>,
) -> Recalled {
    FTS_SHORTCUTS_IN_THIS_THREAD.with(|c| c.set(shortcuts));
    FTS_STATEMENTS.with(|s| s.borrow_mut().clear());
    // Scores are compared to the bit, so every recall scores at one time.
    RECALL_NOW_IN_THIS_THREAD.with(|c| c.set(Some(1_790_100_000.0)));
    let mut q = vec![0.0f32; DIM];
    q[0] = 1.0;
    let (results, explain) = db
        .recall_explained(
            &q,
            top_k,
            None,
            memory_type,
            false,
            true,
            Some(query),
            true,
            namespace,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();
    FTS_SHORTCUTS_IN_THIS_THREAD.with(|c| c.set(FtsShortcuts::ALL_ON));
    RECALL_NOW_IN_THIS_THREAD.with(|c| c.set(None));
    let mut explain = serde_json::to_value(&explain).unwrap();
    // Wall times are the one part of a report that differs between runs.
    explain.as_object_mut().unwrap().remove("stage_ms");
    Recalled {
        results: serde_json::to_value(&results).unwrap(),
        explain,
        statements: FTS_STATEMENTS.with(|s| s.borrow_mut().split_off(0)),
    }
}

const OFF: FtsShortcuts = FtsShortcuts {
    empty_scope: false,
    anchor_dedup: false,
    anchor_gate: false,
};

/// One shortcut on, the other two off.
fn only(which: &str) -> FtsShortcuts {
    FtsShortcuts {
        empty_scope: which == "empty_scope",
        anchor_dedup: which == "anchor_dedup",
        anchor_gate: which == "anchor_gate",
    }
}

/// Recall with the shortcuts off, then with `on`, then off again (so state
/// carried between calls would show), and require all three to agree.
fn same_with_and_without(
    db: &YantrikDB,
    on: FtsShortcuts,
    query: &str,
    namespace: Option<&str>,
    memory_type: Option<&str>,
) -> (Recalled, Recalled) {
    same_with_and_without_at(db, 5, on, query, namespace, memory_type)
}

fn same_with_and_without_at(
    db: &YantrikDB,
    top_k: usize,
    on: FtsShortcuts,
    query: &str,
    namespace: Option<&str>,
    memory_type: Option<&str>,
) -> (Recalled, Recalled) {
    let off = recall(db, top_k, OFF, query, namespace, memory_type);
    let with = recall(db, top_k, on, query, namespace, memory_type);
    let off_again = recall(db, top_k, OFF, query, namespace, memory_type);
    let ctx = format!(
        "query={query:?} namespace={namespace:?} type={memory_type:?} top_k={top_k} on={on:?}"
    );
    assert_eq!(
        off.results, off_again.results,
        "no drift between calls: {ctx}"
    );
    assert_eq!(
        with.results, off.results,
        "results, scores and why_retrieved: {ctx}"
    );
    assert_eq!(with.explain, off.explain, "explain report: {ctx}");
    (off, with)
}

struct PhaseDedupGuard;
impl PhaseDedupGuard {
    fn set(on: bool) -> Self {
        crate::engine::recall::PHASE25_DEDUP_IN_THIS_THREAD.with(|c| c.set(Some(on)));
        PhaseDedupGuard
    }
}
impl Drop for PhaseDedupGuard {
    fn drop(&mut self) {
        crate::engine::recall::PHASE25_DEDUP_IN_THIS_THREAD.with(|c| c.set(None));
    }
}

// ── 1. empty scope ──────────────────────────────────────────────────────

#[test]
fn a_namespace_without_active_rows_runs_no_fts_statement() {
    let f = fixture();
    // A long query with repeats, so the lexical rescue and phase 2.5 would
    // both have had work to do.
    let long = "walrus pelican marmot Walrus logistics narwhal pelican routine entry note";
    for ns in ["empty", "ghost"] {
        for q in [QUERY, long] {
            let (off, on) = same_with_and_without(&f.db, only("empty_scope"), q, Some(ns), None);
            assert!(
                off.count("phase1") > 0,
                "{ns}: without the shortcut FTS runs"
            );
            assert!(
                on.statements.is_empty(),
                "{ns}: no FTS statement ran, got {:?}",
                on.statements
            );
            assert_eq!(
                on.explain["lanes"]["fts"]["status"], "ran_empty",
                "{ns}: the report still says the lane ran and matched nothing"
            );
        }
    }
}

#[test]
fn a_namespace_with_active_rows_still_runs_the_keyword_lane() {
    let f = fixture();
    let (_, on) = same_with_and_without(
        &f.db,
        only("empty_scope"),
        "narwhal sighting",
        Some("quiet"),
        None,
    );
    assert!(on.count("phase1") > 0, "the keyword lane ran");
    let hit = on
        .result(&f.quiet_fts_only)
        .expect("the keyword-only record is returned");
    assert!(
        hit["why_retrieved"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w == "keyword_match"),
        "its keyword boost is what this test guards: {hit}"
    );
    // The store-wide recall is never short-circuited.
    let (_, all) = same_with_and_without(&f.db, only("empty_scope"), QUERY, None, None);
    assert!(all.count("phase1") > 0);
}

// ── 2. distinct anchor queries ──────────────────────────────────────────

#[test]
fn repeated_and_case_variant_words_run_one_anchor_query_each() {
    let f = fixture();
    let q = "walrus Walrus WALRUS pelican pelican marmot walrus";
    for phase25_dedup in [true, false] {
        let _g = PhaseDedupGuard::set(phase25_dedup);
        let (off, on) = same_with_and_without(&f.db, only("anchor_dedup"), q, Some("busy"), None);
        assert_eq!(off.count("anchor"), 7, "one query per occurrence before");
        assert_eq!(on.count("anchor"), 3, "one query per distinct word after");
        let target = on
            .result(&f.anchor_target)
            .map(|r| r["why_retrieved"].clone());
        assert!(
            on.explain["pool"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p["rid"] == f.anchor_target.as_str()),
            "the anchor target reached the pool through phase 2.5 ({target:?})"
        );
    }
}

#[test]
fn repeats_replay_into_the_pool_like_separate_queries() {
    // With YANTRIKDB_PHASE25_DEDUP=off a rid found by two occurrences enters
    // the pool twice. Replaying the shared result per occurrence keeps that.
    let f = fixture();
    let _g = PhaseDedupGuard::set(false);
    // top_k = 1 keeps the vector pool to the fillers, so the target arrives
    // through phase 2.5 only (as in phase25_dedup.rs).
    let (off, on) = same_with_and_without_at(
        &f.db,
        1,
        only("anchor_dedup"),
        "walrus walrus pelican marmot",
        None,
        None,
    );
    assert_eq!(off.count("anchor"), 4);
    assert_eq!(on.count("anchor"), 3);
    let copies = on.pool_rows(&f.anchor_target).len();
    assert!(copies >= 2, "the old duplicate is kept, got {copies}");
}

#[test]
fn non_ascii_case_variants_keep_their_own_query() {
    // Rust's lowercasing and the tokenizer's folding are not shown to agree
    // outside ASCII, so only exact repeats of such a word share a query.
    let f = fixture();
    let q = "café café Café walrus Walrus";
    let (off, on) = same_with_and_without(&f.db, only("anchor_dedup"), q, Some("busy"), None);
    assert_eq!(off.count("anchor"), 5);
    let mut ran: Vec<&str> = on
        .statements
        .iter()
        .filter(|(p, _)| *p == "anchor")
        .map(|(_, m)| m.as_str())
        .collect();
    ran.sort_unstable();
    assert_eq!(ran.len(), 3, "café, Café and walrus: {ran:?}");
}

// ── 3. the importance gate ──────────────────────────────────────────────

#[test]
fn phase_2_5_runs_when_a_row_in_scope_is_above_the_floor() {
    let f = fixture();
    // `busy` has one row at 0.55; it reaches `fts_rids` only through
    // phase 2.5, so skipping the scan here would change its result.
    let (off, on) = same_with_and_without(&f.db, only("anchor_gate"), QUERY, Some("busy"), None);
    assert_eq!(on.count("anchor"), 3);
    assert_eq!(off.count("anchor"), 3);
    let target = on.pool_rows(&f.anchor_target);
    assert!(
        target.len() == 1 && !target[0]["lex"].is_null(),
        "its lexical strength comes from phase 2.5: {target:?}"
    );
    // `procedural` rows above the floor in `typed`, recalled as that type,
    // and the store-wide recall.
    let (_, typed) = same_with_and_without(
        &f.db,
        only("anchor_gate"),
        QUERY,
        Some("typed"),
        Some("procedural"),
    );
    assert_eq!(typed.count("anchor"), 3);
    let (_, all) = same_with_and_without(&f.db, only("anchor_gate"), QUERY, None, None);
    assert_eq!(all.count("anchor"), 3);
}

#[test]
fn phase_2_5_is_skipped_when_nothing_in_scope_is_above_the_floor() {
    let f = fixture();
    // `quiet`: rows at exactly the floor (0.5) and below; the gate is strict.
    // `typed` as `semantic`: the rows above the floor are another type.
    // `ghost`'s tombstoned rows at 0.9 are not in any scope.
    for (ns, ty) in [("quiet", None), ("typed", Some("semantic"))] {
        let (off, on) = same_with_and_without(&f.db, only("anchor_gate"), QUERY, Some(ns), ty);
        assert_eq!(off.count("anchor"), 3, "{ns}: the scan ran before");
        assert_eq!(on.count("anchor"), 0, "{ns}: and is skipped now");
        assert!(on.count("phase1") > 0, "{ns}: the rest of the lane ran");
    }
}

#[test]
fn the_cache_settles_yes_and_sql_settles_no() {
    let f = fixture();
    let gates = |r: &Recalled| r.count("gate_by_namespace") + r.count("gate_by_importance");
    // `busy`: the cache shows the 0.55 row, so no SQL runs.
    let (_, busy) = same_with_and_without(&f.db, only("anchor_gate"), QUERY, Some("busy"), None);
    assert_eq!((gates(&busy), busy.count("anchor")), (0, 3));
    // `quiet` (11 rows; 4 active rows above the floor in the store) walks
    // the importance index, `tiny` (1 row) its namespace.
    let (_, quiet) = same_with_and_without(&f.db, only("anchor_gate"), QUERY, Some("quiet"), None);
    assert_eq!(quiet.count("gate_by_importance"), 1);
    assert_eq!(quiet.count("anchor"), 0);
    let (_, tiny) = same_with_and_without(&f.db, only("anchor_gate"), QUERY, Some("tiny"), None);
    assert_eq!(tiny.count("gate_by_namespace"), 1);
    assert_eq!(tiny.count("anchor"), 0);
}

#[test]
fn a_stale_cache_cannot_skip_the_scan() {
    // The cache says the anchor target sits at the floor; the table says
    // 0.55. The scan filters on the table, so the SQL must overrule the
    // cache and the scan must run.
    let f = fixture();
    f.db.scoring_cache
        .write()
        .get_mut(&f.anchor_target)
        .unwrap()
        .importance = ANCHOR_FLOOR;
    let (off, on) = same_with_and_without(&f.db, only("anchor_gate"), QUERY, Some("busy"), None);
    assert_eq!(on.count("gate_by_importance"), 1, "the SQL decided");
    assert_eq!((off.count("anchor"), on.count("anchor")), (3, 3));
    let target = on.pool_rows(&f.anchor_target);
    assert!(
        target.len() == 1 && !target[0]["lex"].is_null(),
        "the scan still found the target: {target:?}"
    );
}

#[test]
fn all_three_shortcuts_together_change_nothing() {
    let f = fixture();
    let queries = [
        QUERY,
        "walrus Walrus pelican pelican marmot narwhal",
        "narwhal sighting",
        "café café Café walrus",
        "routine logistics entry",
    ];
    let scopes: [(Option<&str>, Option<&str>); 10] = [
        (None, None),
        (None, Some("semantic")),
        (Some("busy"), None),
        (Some("quiet"), None),
        (Some("typed"), None),
        (Some("typed"), Some("procedural")),
        (Some("typed"), Some("semantic")),
        (Some("tiny"), None),
        (Some("ghost"), None),
        (Some("empty"), None),
    ];
    for phase25_dedup in [true, false] {
        let _g = PhaseDedupGuard::set(phase25_dedup);
        for q in queries {
            for (ns, ty) in scopes {
                same_with_and_without(&f.db, FtsShortcuts::ALL_ON, q, ns, ty);
            }
        }
    }
}
