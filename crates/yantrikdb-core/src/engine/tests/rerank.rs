//! The opt-in rerank stage (`recall_reranked`), driven by fake rerankers.

use super::*;
use crate::types::{LinkType, RecallResult, RecordLink, Reranker};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const DIM: usize = 16;
const QUERY: &str = "which record is the answer";

/// Basis vector `i`.
fn basis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[i] = 1.0;
    v
}

/// The query direction plus `0.3 * i` along basis `i` (i in 1..DIM): cosine
/// to the query falls with `i`, and no two records are near-duplicates
/// (pairwise cosine stays below 0.96).
fn emb(i: usize) -> Vec<f32> {
    let mut v = basis(0);
    v[i] = 0.3 * i as f32;
    unit(v)
}

fn unit(v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

/// Every attribute a recall filter reads, so one helper can write any row.
#[derive(Clone)]
struct Row {
    text: String,
    emb: Vec<f32>,
    memory_type: &'static str,
    namespace: &'static str,
    domain: &'static str,
    source: &'static str,
    certainty: f64,
    created_at: Option<f64>,
    meta: serde_json::Value,
}

impl Row {
    fn new(text: impl Into<String>, emb: Vec<f32>) -> Self {
        Row {
            text: text.into(),
            emb,
            memory_type: "semantic",
            namespace: "default",
            domain: "general",
            source: "user",
            certainty: 0.8,
            created_at: None,
            meta: empty_meta(),
        }
    }
}

fn write(db: &YantrikDB, r: &Row) -> String {
    db.record_with_idempotency(
        &r.text,
        r.memory_type,
        0.5,
        0.0,
        604800.0,
        &r.meta,
        &r.emb,
        r.namespace,
        r.certainty,
        r.domain,
        r.source,
        None,
        None,
        r.created_at,
    )
    .unwrap()
}

fn put(db: &YantrikDB, text: &str, e: &[f32], namespace: &'static str) -> String {
    let mut row = Row::new(text, e.to_vec());
    row.namespace = namespace;
    write(db, &row)
}

/// Eight records, engine order roughly 1..=8 by cosine. Record 6 says TARGET.
fn seeded() -> (YantrikDB, Vec<String>) {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let rids = (1..=8)
        .map(|i| {
            let text = if i == 6 {
                format!("record {i} TARGET the answer")
            } else {
                format!("record {i} filler text")
            };
            put(&db, &text, &emb(i), "default")
        })
        .collect();
    (db, rids)
}

/// Scores TARGET documents high, everything else by reverse position, and
/// records what it was sent.
#[derive(Default)]
struct Fake {
    calls: AtomicUsize,
    docs: Mutex<Vec<String>>,
}

impl Reranker for Fake {
    fn score(
        &self,
        _query: &str,
        docs: &[&str],
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.docs.lock().unwrap() = docs.iter().map(|d| d.to_string()).collect();
        Ok(docs
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if d.contains("TARGET") {
                    9.0
                } else {
                    -(i as f32)
                }
            })
            .collect())
    }
    fn name(&self) -> String {
        "fake".to_string()
    }
    fn fingerprint(&self) -> Option<String> {
        Some("fake-v1".to_string())
    }
}

/// Keeps the engine's order: score falls with position.
struct Identity;

impl Reranker for Identity {
    fn score(
        &self,
        _query: &str,
        docs: &[&str],
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok((0..docs.len()).map(|i| -(i as f32) * 0.1).collect())
    }
}

/// Promotes the record the engine ranked last.
struct Inverse;

impl Reranker for Inverse {
    fn score(
        &self,
        _query: &str,
        docs: &[&str],
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok((0..docs.len()).map(|i| i as f32).collect())
    }
}

enum Broken {
    Error,
    WrongLength,
    NonFinite,
    Panic,
}

impl Reranker for Broken {
    fn score(
        &self,
        _query: &str,
        docs: &[&str],
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        match self {
            Broken::Error => Err("model unavailable".into()),
            Broken::WrongLength => Ok(vec![1.0; docs.len() + 1]),
            Broken::NonFinite => {
                let mut v = vec![1.0; docs.len()];
                v[0] = f32::NAN;
                Ok(v)
            }
            Broken::Panic => panic!("reranker bug"),
        }
    }
}

/// Every filter recall takes, so plain and reranked calls get identical ones.
#[derive(Clone, Default)]
struct Filters {
    time_window: Option<(f64, f64)>,
    memory_type: Option<&'static str>,
    namespace: Option<&'static str>,
    domain: Option<&'static str>,
    source: Option<&'static str>,
    certainty_min: Option<f64>,
    order: Option<&'static str>,
    include_superseded: bool,
    event_after: Option<f64>,
    event_before: Option<f64>,
}

fn reranked_f(
    db: &YantrikDB,
    top_k: usize,
    skip_reinforce: bool,
    f: &Filters,
    reranker: Option<&dyn Reranker>,
) -> crate::error::Result<(Vec<RecallResult>, crate::types::RerankReport)> {
    db.recall_reranked(
        &basis(0),
        top_k,
        f.time_window,
        f.memory_type,
        false,
        false,
        QUERY,
        skip_reinforce,
        f.namespace,
        f.domain,
        f.source,
        f.certainty_min,
        f.order,
        f.include_superseded,
        f.event_after,
        f.event_before,
        reranker,
    )
}

fn plain_f(db: &YantrikDB, top_k: usize, skip_reinforce: bool, f: &Filters) -> Vec<RecallResult> {
    db.recall(
        &basis(0),
        top_k,
        f.time_window,
        f.memory_type,
        false,
        false,
        Some(QUERY),
        skip_reinforce,
        f.namespace,
        f.domain,
        f.source,
        f.certainty_min,
        f.order,
        f.include_superseded,
        f.event_after,
        f.event_before,
    )
    .unwrap()
}

fn reranked(
    db: &YantrikDB,
    top_k: usize,
    skip_reinforce: bool,
    namespace: Option<&'static str>,
    order: Option<&'static str>,
    reranker: Option<&dyn Reranker>,
) -> crate::error::Result<(Vec<RecallResult>, crate::types::RerankReport)> {
    let f = Filters {
        namespace,
        order,
        ..Filters::default()
    };
    reranked_f(db, top_k, skip_reinforce, &f, reranker)
}

fn plain(db: &YantrikDB, top_k: usize) -> Vec<RecallResult> {
    plain_f(db, top_k, true, &Filters::default())
}

fn rids(results: &[RecallResult]) -> Vec<String> {
    results.iter().map(|r| r.rid.clone()).collect()
}

fn access_counts(db: &YantrikDB, ids: &[String]) -> Vec<u32> {
    ids.iter()
        .map(|r| db.get(r).unwrap().unwrap().access_count)
        .collect()
}

fn impressions(db: &YantrikDB) -> i64 {
    db.conn()
        .query_row("SELECT COUNT(*) FROM recall_impressions", [], |r| r.get(0))
        .unwrap()
}

/// Turns the selective-match rule off for this thread; restores on drop.
/// The seeded TARGET record is the only one holding every query word, so
/// under the shipped default (floor) the rule moves it to the top of plain
/// recall, and a test that needs the engine to rank TARGET lower must run
/// without it.
struct SelectiveOff;
impl SelectiveOff {
    fn set() -> Self {
        crate::engine::selective::SELECTIVE_IN_THIS_THREAD.with(|c| {
            c.set(Some((
                crate::base::tuning::SelectiveMode::Off,
                crate::base::tuning::SelectiveMode::Off.default_rho(),
            )))
        });
        SelectiveOff
    }
}
impl Drop for SelectiveOff {
    fn drop(&mut self) {
        crate::engine::selective::SELECTIVE_IN_THIS_THREAD.with(|c| c.set(None));
    }
}

/// Under the shipped default the seeded TARGET (`ids[5]`) is the only row
/// the selective-match rule raises. Pins that it is the one tagged row of
/// `results`, that every returned row wrote one impression, and that only
/// TARGET's carries the marker generation the learner excludes.
fn assert_one_marked_impression(db: &YantrikDB, ids: &[String], results: &[RecallResult]) {
    let tagged: Vec<&str> = results
        .iter()
        .filter(|r| crate::engine::selective::is_tagged(r))
        .map(|r| r.rid.as_str())
        .collect();
    assert_eq!(tagged, vec![ids[5].as_str()], "only TARGET is raised");
    assert_eq!(
        impressions(db),
        results.len() as i64,
        "one impression per returned record"
    );
    let marked: Vec<String> = {
        let conn = db.conn();
        let mut stmt = conn
            .prepare("SELECT rid FROM recall_impressions WHERE weight_generation = ?1")
            .unwrap();
        let rows = stmt
            .query_map(
                [crate::engine::impressions::SELECTIVE_MATCH_GENERATION],
                |r| r.get(0),
            )
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        rows
    };
    assert_eq!(marked, vec![ids[5].clone()], "only TARGET's is marked");
}

#[test]
fn the_selective_rule_leads_plain_recall_with_the_seeded_target() {
    // The shipped default: TARGET holds every query word, so the rule
    // floors it and it leads plain recall, tagged.
    let (db, ids) = seeded();
    let engine = plain(&db, 8);
    assert_eq!(engine[0].rid, ids[5]);
    assert!(crate::engine::selective::is_tagged(&engine[0]));
    assert!(engine[1..]
        .iter()
        .all(|r| !crate::engine::selective::is_tagged(r)));
}

/// The shipped default through the reranked path: the reranker still
/// decides the order, the engine rank it reports is the floored one, and the
/// raised row keeps its tag.
#[test]
fn reranked_recall_under_the_default_keeps_the_tag() {
    let (db, ids) = seeded();
    let fake = Fake::default();
    let (results, report) = reranked(&db, 3, true, None, None, Some(&fake)).unwrap();
    assert!(report.applied);
    assert_eq!(results[0].rid, ids[5], "the reranker's order");
    assert_eq!(report.hits[0].pre_rerank_rank, 0, "the floor put it first");
    assert!(crate::engine::selective::is_tagged(&results[0]));
    assert!(results[1..]
        .iter()
        .all(|r| !crate::engine::selective::is_tagged(r)));
}

#[test]
fn reranker_order_decides_and_is_reported() {
    let _off = SelectiveOff::set();
    let (db, ids) = seeded();
    let fake = Fake::default();
    let (results, report) = reranked(&db, 3, true, None, None, Some(&fake)).unwrap();

    assert_eq!(results.len(), 3);
    assert_eq!(results[0].rid, ids[5], "the TARGET record leads");
    assert!(report.applied);
    assert_eq!(report.fallback, None);
    assert_eq!(report.model, "fake");
    assert_eq!(report.model_fingerprint.as_deref(), Some("fake-v1"));
    assert_eq!(report.scored, 8, "the whole eligible pool is scored");
    assert!(report.pool_ms >= 0.0 && report.ms >= 0.0);
    assert_eq!(fake.calls.load(Ordering::SeqCst), 1, "one call, no retries");
    assert_eq!(report.hits.len(), 3);
    assert_eq!(report.hits[0].rid, results[0].rid);
    assert_eq!(report.hits[0].rerank_score, Some(9.0));
    // The engine's own order (keyword lane included) put TARGET lower.
    let engine = plain(&db, 8);
    let engine_rank = engine.iter().position(|r| r.rid == ids[5]).unwrap();
    assert!(engine_rank > 0, "the fixture must make the reranker matter");
    assert_eq!(report.hits[0].pre_rerank_rank, engine_rank);
    let stamp = format!("reranked by fake (engine rank {}", engine_rank + 1);
    assert!(results[0]
        .why_retrieved
        .iter()
        .any(|w| w.starts_with(&stamp)));
    // `score` stays the engine's composite (equal up to time decay between
    // the two calls), untouched by the reranker.
    assert!((results[0].score - engine[engine_rank].score).abs() < 1e-6);
}

#[test]
fn the_reranker_reads_each_record_head_only() {
    let (db, _) = seeded();
    let long = format!("TARGET {}", "x".repeat(5000));
    put(&db, &long, &emb(9), "default");
    let fake = Fake::default();
    reranked(&db, 3, true, None, None, Some(&fake)).unwrap();
    let docs = fake.docs.lock().unwrap();
    let limit = crate::base::tuning::tuning().rerank_doc_chars;
    assert!(docs.iter().all(|d| d.chars().count() <= limit));
    assert!(
        docs.iter()
            .any(|d| d.starts_with("TARGET x") && d.chars().count() == limit),
        "the long record must arrive cut to exactly {limit} chars"
    );
}

/// Every filter reaches the candidate pool: with an order-keeping
/// reranker and top_k = pool, the reranked result equals plain recall's
/// for the same filter, and each filter visibly narrows the result.
#[test]
fn every_filter_decides_eligibility() {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let now = crate::time::now_secs();
    let old = now - 40.0 * 86_400.0;
    let base = |i: usize| Row::new(format!("record {i} about the answer"), emb(i));
    let mut rows = Vec::new();
    for i in 1..=4 {
        rows.push(base(i));
    }
    let mut r = base(5);
    r.memory_type = "episodic";
    rows.push(r);
    let mut r = base(6);
    r.domain = "work";
    rows.push(r);
    let mut r = base(7);
    r.source = "inference";
    rows.push(r);
    let mut r = base(8);
    r.certainty = 0.2;
    rows.push(r);
    let mut r = base(9);
    r.created_at = Some(old);
    rows.push(r);
    let mut r = base(10);
    r.namespace = "elsewhere";
    rows.push(r);
    let mut r = base(11);
    r.meta = serde_json::json!({
        "event_dates": ["2024-03-15"],
        "event_time_min": 1_710_460_800.0,
        "event_time_max": 1_710_547_200.0,
    });
    rows.push(r);
    let older = write(&db, &base(12));
    let newer = write(&db, &base(13));
    db.link(
        &newer,
        &RecordLink {
            target_rid: older.clone(),
            link_type: LinkType::Supersedes,
        },
    )
    .unwrap();
    for r in &rows {
        write(&db, r);
    }

    let pool = crate::base::tuning::tuning().rerank_pool;
    let cases: Vec<(&str, Filters)> = vec![
        ("none", Filters::default()),
        (
            "time_window",
            Filters {
                time_window: Some((now - 86_400.0, now + 60.0)),
                ..Filters::default()
            },
        ),
        (
            "memory_type",
            Filters {
                memory_type: Some("episodic"),
                ..Filters::default()
            },
        ),
        (
            "namespace",
            Filters {
                namespace: Some("elsewhere"),
                ..Filters::default()
            },
        ),
        (
            "domain",
            Filters {
                domain: Some("work"),
                ..Filters::default()
            },
        ),
        (
            "source",
            Filters {
                source: Some("inference"),
                ..Filters::default()
            },
        ),
        (
            "certainty_min",
            Filters {
                certainty_min: Some(0.5),
                ..Filters::default()
            },
        ),
        (
            "include_superseded",
            Filters {
                include_superseded: true,
                ..Filters::default()
            },
        ),
        (
            "event_window",
            Filters {
                event_after: Some(1_710_000_000.0),
                event_before: Some(1_711_000_000.0),
                ..Filters::default()
            },
        ),
    ];
    let unfiltered = rids(&plain_f(&db, pool, true, &Filters::default()));
    for (name, f) in cases {
        let expected = rids(&plain_f(&db, pool, true, &f));
        let (got, _) = reranked_f(&db, pool, true, &f, Some(&Identity)).unwrap();
        assert_eq!(rids(&got), expected, "{name}: reranked != plain");
        if name != "none" {
            assert_ne!(expected, unfiltered, "{name}: the filter must narrow");
        }
    }
    // And the superseded row is out by default, in by request.
    let (default, _) = reranked_f(&db, pool, true, &Filters::default(), Some(&Identity)).unwrap();
    assert!(!rids(&default).contains(&older));
    let with = Filters {
        include_superseded: true,
        ..Filters::default()
    };
    let (history, _) = reranked_f(&db, pool, true, &with, Some(&Identity)).unwrap();
    assert!(rids(&history).contains(&older));
}

#[test]
fn side_effects_land_on_returned_records_only() {
    let (db, ids) = seeded();
    let before = access_counts(&db, &ids);
    let fake = Fake::default();
    let (results, _) = reranked(&db, 2, false, None, None, Some(&fake)).unwrap();
    let returned = rids(&results);
    for (rid, (was, now)) in ids.iter().zip(before.iter().zip(access_counts(&db, &ids))) {
        if returned.contains(rid) {
            assert_eq!(now, was + 1, "returned record {rid} is reinforced once");
        } else {
            assert_eq!(now, *was, "pool-only record {rid} is untouched");
        }
    }
    assert_eq!(results.len(), 2);
    assert_one_marked_impression(&db, &ids, &results);
}

#[test]
fn skip_reinforce_leaves_no_trace() {
    let (db, ids) = seeded();
    let before = access_counts(&db, &ids);
    let fake = Fake::default();
    reranked(&db, 3, true, None, None, Some(&fake)).unwrap();
    assert_eq!(before, access_counts(&db, &ids));
    assert_eq!(impressions(&db), 0);
}

#[test]
fn a_broken_reranker_falls_back_to_plain_recall() {
    let (db, ids) = seeded();
    for (broken, needle) in [
        (Broken::Error, "reranker error: model unavailable"),
        (Broken::WrongLength, "returned 9 scores for 8 documents"),
        (Broken::NonFinite, "non-finite score at index 0"),
        (Broken::Panic, "reranker panicked"),
    ] {
        let (results, report) = reranked(&db, 3, true, None, None, Some(&broken)).unwrap();
        assert!(!report.applied);
        let reason = report.fallback.clone().unwrap();
        assert!(reason.contains(needle), "{reason}");
        // Exactly plain recall at the caller's top_k.
        assert_eq!(rids(&results), rids(&plain(&db, 3)));
        assert!(report.hits.iter().all(|h| h.rerank_score.is_none()));
        assert!(results.iter().all(|r| r
            .why_retrieved
            .iter()
            .any(|w| w.starts_with("rerank fallback"))));
    }
    // A fallback with side effects behaves like plain recall's too.
    let before = access_counts(&db, &ids);
    let (results, _) = reranked(&db, 2, false, None, None, Some(&Broken::Error)).unwrap();
    let returned = rids(&results);
    for (rid, (was, now)) in ids.iter().zip(before.iter().zip(access_counts(&db, &ids))) {
        assert_eq!(now, was + u32::from(returned.contains(rid)), "{rid}");
    }
    assert_eq!(results.len(), 2);
    assert_one_marked_impression(&db, &ids, &results);
}

#[test]
fn top_k_zero_returns_nothing_and_skips_the_reranker() {
    let (db, _) = seeded();
    let fake = Fake::default();
    let (results, report) = reranked(&db, 0, true, None, None, Some(&fake)).unwrap();
    assert!(results.is_empty());
    assert_eq!(fake.calls.load(Ordering::SeqCst), 0);
    assert_eq!(report.scored, 0);
    assert!(!report.applied);
    assert_eq!(report.fallback, None);
}

#[test]
fn scoring_is_capped_and_the_tail_keeps_engine_order() {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let n = crate::RERANK_MAX_SCORED + 10;
    for i in 0..n {
        // Distinct directions, all leaning toward the query.
        let mut v = basis(0);
        v[1 + i % (DIM - 1)] = 0.2 + (i as f32) * 0.004;
        v[1 + (i * 7 + 3) % (DIM - 1)] += 0.15 * ((i % 13) as f32);
        put(&db, &format!("record {i} filler"), &unit(v), "default");
    }
    let fake = Fake::default();
    let (results, report) = reranked(&db, n, true, None, None, Some(&fake)).unwrap();
    assert_eq!(report.scored, crate::RERANK_MAX_SCORED);
    assert_eq!(fake.docs.lock().unwrap().len(), crate::RERANK_MAX_SCORED);
    let tail: Vec<_> = report
        .hits
        .iter()
        .filter(|h| h.rerank_score.is_none())
        .collect();
    assert_eq!(tail.len(), results.len() - crate::RERANK_MAX_SCORED);
    assert!(tail
        .windows(2)
        .all(|w| w[0].pre_rerank_rank < w[1].pre_rerank_rank));
    assert!(tail
        .iter()
        .all(|h| h.pre_rerank_rank >= crate::RERANK_MAX_SCORED));
}

#[test]
fn no_reranker_is_an_error_not_a_silent_plain_recall() {
    let (db, _) = seeded();
    let err = reranked(&db, 3, true, None, None, None).unwrap_err();
    assert!(err.to_string().contains("no reranker is attached"), "{err}");
}

#[test]
fn attached_reranker_is_used_and_a_per_call_one_wins() {
    let (db, ids) = seeded();
    let attached = Arc::new(Fake::default());
    db.set_reranker(Some(attached.clone()));
    assert!(db.has_reranker());
    let (results, _) = reranked(&db, 3, true, None, None, None).unwrap();
    assert_eq!(results[0].rid, ids[5]);
    assert_eq!(attached.calls.load(Ordering::SeqCst), 1);

    let per_call = Fake::default();
    reranked(&db, 3, true, None, None, Some(&per_call)).unwrap();
    assert_eq!(per_call.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        attached.calls.load(Ordering::SeqCst),
        1,
        "override bypasses the attached one"
    );

    db.set_reranker(None);
    assert!(!db.has_reranker());
}

#[test]
fn plain_recall_is_unchanged_by_an_attached_reranker() {
    let (db, _) = seeded();
    let before = plain(&db, 5);
    let fake = Arc::new(Fake::default());
    db.set_reranker(Some(fake.clone()));
    let after = plain(&db, 5);
    assert_eq!(rids(&before), rids(&after));
    // Equal up to the time decay between the two calls.
    for (a, b) in before.iter().zip(&after) {
        assert!((a.score - b.score).abs() < 1e-6);
    }
    assert_eq!(
        fake.calls.load(Ordering::SeqCst),
        0,
        "plain recall never calls it"
    );
}

#[test]
fn near_duplicates_do_not_fill_top_k() {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let a = put(&db, "TARGET copy one", &emb(2), "default");
    let b = put(&db, "TARGET copy two", &emb(2), "default");
    put(&db, "record filler", &emb(3), "default");
    let fake = Fake::default();
    let (results, _) = reranked(&db, 2, true, None, None, Some(&fake)).unwrap();
    let got = rids(&results);
    assert_eq!(got.len(), 2);
    assert!(
        !(got.contains(&a) && got.contains(&b)),
        "two copies of one embedding were both returned"
    );
}

#[test]
fn the_duplicate_guard_never_underfills() {
    // Pool no larger than top_k: nothing is skipped, as in plain recall.
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    put(&db, "TARGET copy one", &emb(2), "default");
    put(&db, "TARGET copy two", &emb(2), "default");
    put(&db, "record filler", &emb(3), "default");
    let fake = Fake::default();
    let (results, _) = reranked(&db, 5, true, None, None, Some(&fake)).unwrap();
    assert_eq!(results.len(), plain(&db, 5).len());

    // Pool larger than top_k but too few distinct rows: skipped copies
    // backfill rather than shrinking the result.
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    for t in ["TARGET a", "TARGET b", "TARGET c"] {
        put(&db, t, &emb(2), "default");
    }
    put(&db, "record filler", &emb(3), "default");
    let (results, _) = reranked(&db, 3, true, None, None, Some(&fake)).unwrap();
    assert_eq!(results.len(), 3);
}

#[test]
fn presentation_order_applies_to_the_final_top_k() {
    let (db, ids) = seeded();
    let fake = Fake::default();
    let (results, report) = reranked(&db, 3, true, None, Some("recency"), Some(&fake)).unwrap();
    // Same set as relevance order, presented newest first.
    let (relevance, _) = reranked(&db, 3, true, None, None, Some(&fake)).unwrap();
    let mut a = rids(&results);
    let mut b = rids(&relevance);
    a.sort();
    b.sort();
    assert_eq!(a, b);
    assert!(results
        .windows(2)
        .all(|w| w[0].created_at >= w[1].created_at));
    assert_eq!(
        rids(&results),
        report
            .hits
            .iter()
            .map(|h| h.rid.clone())
            .collect::<Vec<_>>()
    );
    assert!(rids(&results).contains(&ids[5]));
    // A bad order is rejected before any work.
    assert!(reranked(&db, 3, true, None, Some("sideways"), Some(&fake)).is_err());
}

/// Trust stamps are applied after reinforcement, as in plain recall: a
/// 100-day-old record read once before is "confirmed" by this read.
#[test]
fn trust_stamps_match_plain_recall() {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let mut aged = Row::new("TARGET an old answer", emb(1));
    aged.created_at = Some(crate::time::now_secs() - 100.0 * 86_400.0);
    let rid = write(&db, &aged);
    put(&db, "record filler", &emb(2), "default");
    // One earlier read: access_count 1, the edge of "rarely confirmed".
    plain_f(&db, 1, false, &Filters::default());
    let fake = Fake::default();
    let (results, _) = reranked(&db, 2, false, None, None, Some(&fake)).unwrap();
    let hit = results.iter().find(|r| r.rid == rid).unwrap();
    assert!(
        !hit.why_retrieved
            .iter()
            .any(|w| w.contains("rarely confirmed")),
        "{:?}",
        hit.why_retrieved
    );
    assert!(hit.aged_last_verified.is_none());
}

/// The served-superseded counter counts returned rows, not the pool.
#[test]
fn superseded_rows_left_in_the_pool_are_not_counted_as_served() {
    let (db, ids) = seeded();
    let newer = put(&db, "record newer filler", &emb(10), "default");
    db.link(
        &newer,
        &RecordLink {
            target_rid: ids[0].clone(),
            link_type: LinkType::Supersedes,
        },
    )
    .unwrap();
    let f = Filters {
        include_superseded: true,
        ..Filters::default()
    };
    let before = db.stats(None).unwrap().superseded_served_since_boot;
    let fake = Fake::default();
    let (results, _) = reranked_f(&db, 1, true, &f, Some(&fake)).unwrap();
    assert_ne!(
        results[0].rid, ids[0],
        "the superseded row stays in the pool"
    );
    assert_eq!(db.stats(None).unwrap().superseded_served_since_boot, before);
}

/// The reranker runs with no engine lock held: one that calls back into
/// the database (here, a full recall) must not deadlock.
#[test]
fn reranker_may_reenter_the_engine() {
    struct Reentrant(Arc<YantrikDB>);
    impl Reranker for Reentrant {
        fn score(
            &self,
            _query: &str,
            docs: &[&str],
        ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
            let _ = plain(&self.0, 3);
            let _ = self.0.stats(None);
            Ok(vec![0.0; docs.len()])
        }
    }
    let (db, _) = seeded();
    let db = Arc::new(db);
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = {
        let db = db.clone();
        std::thread::spawn(move || {
            let reentrant = Reentrant(db.clone());
            let out = reranked(&db, 3, false, None, None, Some(&reentrant)).map(|(r, _)| r.len());
            let _ = tx.send(out.is_ok());
        })
    };
    let ok = rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("reranked recall deadlocked with a re-entrant reranker");
    assert!(ok);
    worker.join().unwrap();
}

fn response(db: &YantrikDB, reranker: &dyn Reranker) -> crate::types::RecallResponse {
    db.recall_with_response_reranked(
        &basis(0),
        3,
        None,
        None,
        false,
        false,
        QUERY,
        true,
        None,
        None,
        None,
        false,
        Some(reranker),
    )
    .unwrap()
}

#[test]
fn reranked_response_carries_the_report() {
    let (db, ids) = seeded();
    let r = response(&db, &Fake::default());
    assert_eq!(r.results[0].rid, ids[5]);
    let report = r.rerank.clone().expect("rerank report");
    assert!(report.applied);
    assert_eq!(report.hits.len(), r.results.len());
    assert!(r
        .certainty_reasons
        .iter()
        .any(|c| c.starts_with("Reranked by fake")));
    // The plain envelope says nothing about reranking.
    let plain = db
        .recall_with_response(
            &basis(0),
            3,
            None,
            None,
            false,
            false,
            Some(QUERY),
            true,
            None,
            None,
            None,
            false,
        )
        .unwrap();
    assert!(plain.rerank.is_none());
}

/// The envelope reads the engine's scores in score order, whatever order
/// the reranker chose: promoting the weakest match must not report it as
/// the top similarity or turn the gap negative.
#[test]
fn the_envelope_does_not_read_the_reranked_order() {
    let (db, _) = seeded();
    let r = response(&db, &Inverse);
    let max_sim = r
        .results
        .iter()
        .map(|x| x.scores.similarity)
        .fold(f64::MIN, f64::max);
    assert_eq!(r.retrieval_summary.top_similarity, max_sim);
    assert!(r.retrieval_summary.score_spread >= 0.0);
    assert_eq!(r.coverage.top_similarity, max_sim);
    // And the order really was changed, or this test proves nothing.
    assert!(r.results[0].scores.similarity < max_sim);
}

// ── The timeline rule ───────────────────────────────────────────────────

const NOW_QUERY: &str = "which record is the answer now";

/// Eight records, engine order roughly 1..=8 by cosine, written oldest
/// first by that order: record `i` is `9 - i` days old, so the reranker's
/// head (under `Identity`) is oldest first and the rule has work to do.
fn dated_seed() -> (YantrikDB, Vec<String>) {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let now = crate::time::now_secs();
    let rids = (1..=8)
        .map(|i| {
            let mut row = Row::new(format!("record {i} filler text"), emb(i));
            row.created_at = Some(now - (9 - i) as f64 * 86_400.0);
            write(&db, &row)
        })
        .collect();
    (db, rids)
}

fn reranked_q(
    db: &YantrikDB,
    top_k: usize,
    skip_reinforce: bool,
    query: &str,
    order: Option<&'static str>,
    reranker: &dyn Reranker,
) -> crate::error::Result<(Vec<RecallResult>, crate::types::RerankReport)> {
    db.recall_reranked(
        &basis(0),
        top_k,
        None,
        None,
        false,
        false,
        query,
        skip_reinforce,
        None,
        None,
        None,
        None,
        order,
        false,
        None,
        None,
        Some(reranker),
    )
}

/// Runs `f` with the timeline rule off in this thread (the test stand-in
/// for `YANTRIKDB_RERANK_TIMELINE=off`).
fn timeline_off<T>(f: impl FnOnce() -> T) -> T {
    use crate::engine::rerank::TIMELINE_OFF_IN_THIS_THREAD as OFF;
    OFF.with(|c| c.set(true));
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    OFF.with(|c| c.set(false));
    out.unwrap_or_else(|e| std::panic::resume_unwind(e))
}

fn timeline_stamped(results: &[RecallResult]) -> usize {
    results
        .iter()
        .filter(|r| r.why_retrieved.iter().any(|w| w.starts_with("timeline:")))
        .count()
}

#[test]
fn the_timeline_permutes_the_head_and_nothing_else() {
    let (db, _) = dated_seed();
    for top_k in 0..=8 {
        let (on, report) = reranked_q(&db, top_k, true, NOW_QUERY, None, &Identity).unwrap();
        let (off, off_report) =
            timeline_off(|| reranked_q(&db, top_k, true, NOW_QUERY, None, &Identity)).unwrap();
        assert!(off_report.timeline.is_none(), "top_k {top_k}");
        // Same set.
        let (mut a, mut b) = (rids(&on), rids(&off));
        a.sort();
        b.sort();
        assert_eq!(a, b, "top_k {top_k}: the rule changed membership");
        if top_k == 0 {
            assert!(on.is_empty());
            assert!(report.timeline.is_none(), "nothing was reranked");
            continue;
        }
        let w = on.len().min(crate::engine::rerank::TIMELINE_WINDOW);
        let t = report
            .timeline
            .clone()
            .expect("a trigger query fires the rule");
        assert_eq!((t.trigger.as_str(), t.window), ("now", w), "top_k {top_k}");
        // The head is the reranker's head, newest first; the tail is untouched.
        let mut head = off[..w].to_vec();
        head.sort_by(|x, y| y.created_at.total_cmp(&x.created_at));
        assert_eq!(rids(&on[..w]), rids(&head), "top_k {top_k}");
        assert_eq!(rids(&on[w..]), rids(&off[w..]), "top_k {top_k}");
        let changed = (0..w).filter(|&i| on[i].rid != off[i].rid).count();
        assert_eq!(t.moved, changed, "top_k {top_k}");
        assert_eq!(timeline_stamped(&on), changed, "top_k {top_k}");
        // The report follows the final order.
        assert_eq!(
            rids(&on),
            report
                .hits
                .iter()
                .map(|h| h.rid.clone())
                .collect::<Vec<_>>()
        );
    }
    // The seed really is out of date order, or this test proves nothing.
    let (on, report) = reranked_q(&db, 5, true, NOW_QUERY, None, &Identity).unwrap();
    assert!(report.timeline.unwrap().moved >= 2);
    assert!(on.windows(2).all(|p| p[0].created_at >= p[1].created_at));
}

#[test]
fn the_timeline_moves_no_side_effect() {
    let by_text = |db: &YantrikDB, ids: &[String]| -> Vec<(String, u32)> {
        let mut v: Vec<(String, u32)> = ids
            .iter()
            .map(|r| {
                let m = db.get(r).unwrap().unwrap();
                (m.text, m.access_count)
            })
            .collect();
        v.sort();
        v
    };
    let (on_db, on_ids) = dated_seed();
    let (off_db, off_ids) = dated_seed();
    let (on, report) = reranked_q(&on_db, 4, false, NOW_QUERY, None, &Identity).unwrap();
    assert!(
        report.timeline.unwrap().moved > 0,
        "the rule must have moved rows"
    );
    let (off, _) =
        timeline_off(|| reranked_q(&off_db, 4, false, NOW_QUERY, None, &Identity)).unwrap();
    assert_eq!(on.len(), off.len());
    assert_eq!(by_text(&on_db, &on_ids), by_text(&off_db, &off_ids));
    assert_eq!(impressions(&on_db), impressions(&off_db));
    assert_eq!(impressions(&on_db), 4);
}

#[test]
fn a_query_without_a_trigger_is_exactly_the_reranker_order() {
    let (db, _) = dated_seed();
    let (results, report) = reranked_q(&db, 6, true, QUERY, None, &Identity).unwrap();
    assert!(report.timeline.is_none());
    assert_eq!(timeline_stamped(&results), 0);
    let ranks: Vec<usize> = report.hits.iter().map(|h| h.pre_rerank_rank).collect();
    let mut sorted = ranks.clone();
    sorted.sort();
    assert_eq!(ranks, sorted, "Identity keeps the engine order");
    let (off, _) = timeline_off(|| reranked_q(&db, 6, true, QUERY, None, &Identity)).unwrap();
    assert_eq!(rids(&results), rids(&off));
}

#[test]
fn the_off_switch_restores_the_reranker_order() {
    let (db, _) = dated_seed();
    let (off, report) =
        timeline_off(|| reranked_q(&db, 6, true, NOW_QUERY, None, &Identity)).unwrap();
    assert!(report.timeline.is_none());
    assert_eq!(timeline_stamped(&off), 0);
    let ranks: Vec<usize> = report.hits.iter().map(|h| h.pre_rerank_rank).collect();
    let mut sorted = ranks.clone();
    sorted.sort();
    assert_eq!(
        ranks, sorted,
        "off: the reranker's order, as before the rule"
    );
    // And on, the same call does reorder.
    let (on, _) = reranked_q(&db, 6, true, NOW_QUERY, None, &Identity).unwrap();
    assert_ne!(rids(&on), rids(&off));
}

#[test]
fn a_fallback_never_runs_the_timeline() {
    let (db, _) = dated_seed();
    let plain_now = |k: usize| {
        db.recall(
            &basis(0),
            k,
            None,
            None,
            false,
            false,
            Some(NOW_QUERY),
            true,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap()
    };
    for broken in [
        Broken::Error,
        Broken::WrongLength,
        Broken::NonFinite,
        Broken::Panic,
    ] {
        let (results, report) = reranked_q(&db, 5, true, NOW_QUERY, None, &broken).unwrap();
        assert!(report.fallback.is_some());
        assert!(report.timeline.is_none());
        assert_eq!(timeline_stamped(&results), 0);
        assert_eq!(rids(&results), rids(&plain_now(5)));
    }
}

#[test]
fn a_presentation_order_skips_the_timeline() {
    let (db, _) = dated_seed();
    for order in ["certainty", "recency", "first_mention", "chronological"] {
        let (on, report) = reranked_q(&db, 5, true, NOW_QUERY, Some(order), &Identity).unwrap();
        assert!(report.timeline.is_none(), "{order}");
        assert_eq!(timeline_stamped(&on), 0, "{order}");
        let (off, _) =
            timeline_off(|| reranked_q(&db, 5, true, NOW_QUERY, Some(order), &Identity)).unwrap();
        assert_eq!(rids(&on), rids(&off), "{order}");
    }
}

#[test]
fn the_response_entry_point_runs_and_explains_the_timeline() {
    let (db, _) = dated_seed();
    let call = || {
        db.recall_with_response_reranked(
            &basis(0),
            5,
            None,
            None,
            false,
            false,
            NOW_QUERY,
            true,
            None,
            None,
            None,
            false,
            Some(&Identity),
        )
        .unwrap()
    };
    let r = call();
    let t = r.rerank.clone().unwrap().timeline.expect("fired");
    assert!(t.moved >= 2);
    assert!(r
        .results
        .windows(2)
        .all(|p| p[0].created_at >= p[1].created_at));
    assert!(
        r.certainty_reasons
            .iter()
            .any(|c| c.contains("newest first because the query asks for the current state")),
        "{:?}",
        r.certainty_reasons
    );
    // Off, the reason is the plain one.
    let off = timeline_off(call);
    assert!(off.rerank.unwrap().timeline.is_none());
    assert!(off
        .certainty_reasons
        .iter()
        .any(|c| c.contains("results are in the reranker's order;")));
}
