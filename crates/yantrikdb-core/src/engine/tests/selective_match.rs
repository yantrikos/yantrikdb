//! The selective-match rule end to end (the gate run's G1 and G8).
//!
//! G1 (hard invariants, zero violations), checked here on fixtures:
//! - when the trigger does not fire, the final result is identical to the
//!   rule being off: rids, order and score bits;
//! - at the insertion point the candidate set equals the off run's, no score
//!   is lower, at most 4 host rids differ, and every tagged row is eligible,
//!   in the AND result, and unique;
//! - deterministic across three opens of one file, with tied ranks.
//!
//! Fixtures: AND counts 0, 1, 4 and 5; duplicated query terms; a person
//! term; an injected term; a mounted pack; an encrypted store; a finite lane
//! quota. G8 adds: a matching row of a selective query outranks a
//! higher-cosine non-matching row at 64 and 384 dimensions, which is also
//! the test that fails if the rule's call site in `recall_inner` is deleted
//! (it asserts on final results, not on the helper).

use super::*;
use crate::base::tuning::{SelectiveMode, Tuning};
use crate::engine::selective::{
    InsertionSnapshot, SelectiveStatus, INSERTION_PROBE, SELECTIVE_IN_THIS_THREAD, SELECTIVE_TAG,
};
use rand::{rngs::SmallRng, Rng, SeedableRng};

/// A unit vector of `dim` whose cosine with `e0` is `c`.
fn unit_with_cos(rng: &mut SmallRng, c: f32, dim: usize) -> Vec<f32> {
    let mut tail: Vec<f32> = (1..dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let n = tail.iter().map(|x| x * x).sum::<f32>().sqrt();
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut v = Vec::with_capacity(dim);
    v.push(c);
    v.extend(tail.iter_mut().map(|x| *x / n * s));
    v
}

fn e0(dim: usize) -> Vec<f32> {
    let mut q = vec![0.0f32; dim];
    q[0] = 1.0;
    q
}

fn input(text: &str, importance: f64, embedding: Vec<f32>) -> RecordInput {
    RecordInput {
        idempotency_key: None,
        created_at: Some(1_790_000_000.0),
        text: text.to_string(),
        memory_type: "semantic".to_string(),
        importance,
        valence: 0.0,
        half_life: 604800.0,
        metadata: serde_json::json!({}),
        embedding,
        namespace: "default".to_string(),
        certainty: 0.8,
        domain: "general".to_string(),
        source: "user".to_string(),
        emotional_state: None,
    }
}

/// Sets the rule's mode for this thread and clears the probe; restores both
/// on drop.
struct Mode;
impl Mode {
    fn set(mode: SelectiveMode) -> Self {
        SELECTIVE_IN_THIS_THREAD.with(|c| c.set(Some((mode, mode.default_rho()))));
        INSERTION_PROBE.with(|p| p.borrow_mut().clear());
        crate::engine::recall::KEYWORD_PROBE.with(|p| p.borrow_mut().clear());
        Mode
    }
}
impl Drop for Mode {
    fn drop(&mut self) {
        SELECTIVE_IN_THIS_THREAD.with(|c| c.set(None));
        INSERTION_PROBE.with(|p| p.borrow_mut().clear());
    }
}

struct Run {
    mode: SelectiveMode,
    /// The person-name filter shortened this recall's FTS keyword list.
    filter_shortened: bool,
    /// Final results: (rid, score bits, tagged).
    results: Vec<(String, u64, bool)>,
    explain: crate::types::RecallExplain,
    probe: InsertionSnapshot,
}

fn run(db: &YantrikDB, mode: SelectiveMode, q: &[f32], text: &str, top_k: usize) -> Run {
    let _m = Mode::set(mode);
    let (results, explain) = db
        .recall_explained(
            q,
            top_k,
            None,
            None,
            false,
            true,
            Some(text),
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
        .unwrap();
    let probe = INSERTION_PROBE.with(|p| p.borrow().clone());
    assert_eq!(probe.len(), 1, "one recall, one insertion-point snapshot");
    let filter_shortened = crate::engine::recall::KEYWORD_PROBE.with(|p| {
        p.borrow()
            .last()
            .is_some_and(|k| k.after_filter.len() < k.raw.len())
    });
    Run {
        mode,
        filter_shortened,
        results: results
            .iter()
            .map(|r| {
                (
                    r.rid.clone(),
                    r.score.to_bits(),
                    r.why_retrieved.iter().any(|w| w == SELECTIVE_TAG),
                )
            })
            .collect(),
        explain,
        probe: probe.into_iter().next().unwrap(),
    }
}

/// Scores of two separate recalls differ in the last bits: decay and recency
/// read the wall clock, which moves between calls (the `testing` feature's
/// clock is not part of this build). Across calls, compare the way every
/// recall-path selection does: rid and the score quantized at 1e-6
/// (`lexical::quantize_score`). Within one call (before vs after the rule)
/// the tests compare exact bits.
fn q2<T: Clone>(v: &[(String, u64, T)]) -> Vec<(String, i64, T)> {
    v.iter()
        .map(|(r, s, t)| {
            (
                r.clone(),
                crate::engine::lexical::quantize_score(f64::from_bits(*s)) as i64,
                t.clone(),
            )
        })
        .collect()
}

fn q1(v: &[(String, u64)]) -> Vec<(String, i64)> {
    v.iter()
        .map(|(r, s)| {
            (
                r.clone(),
                crate::engine::lexical::quantize_score(f64::from_bits(*s)) as i64,
            )
        })
        .collect()
}

/// The G1 insertion-point invariants for one query, the rule on against off.
fn check_g1(off: &Run, on: &Run) {
    let (a, b) = (&off.probe, &on.probe);
    // Off changes nothing at the insertion point.
    assert_eq!(
        a.before,
        a.after
            .iter()
            .map(|(r, s, _)| (r.clone(), *s))
            .collect::<Vec<_>>()
    );
    assert!(a.after.iter().all(|(_, _, t)| !t), "off tags nothing");
    // Everything upstream of the rule is identical.
    assert_eq!(
        q1(&a.before),
        q1(&b.before),
        "the pool entering the rule is unchanged"
    );
    // When the person-name filter shortened the keyword list, the rule-off
    // run decides on the shortened list (it reports the filter's abstention,
    // or too few groups when one group is left), while the rule-on run
    // decides on the user's full list (the extra AND query), which can be
    // any status except that abstention. On every other query the status is
    // decided identically. Only the status equality is relaxed: every check
    // below (candidate set, no lowered score, changed and tagged rows inside
    // the AND result the rule used, the reference, untriggered means
    // identical final results) still runs on every query.
    assert_eq!(off.filter_shortened, on.filter_shortened);
    if off.filter_shortened {
        assert_ne!(
            b.status,
            SelectiveStatus::PersonFiltered,
            "with the rule on, a person term never abstains"
        );
    } else {
        assert_eq!(a.status, b.status);
    }
    // Candidate set (and order) unchanged by the rule.
    let rids = |v: &Vec<(String, u64, bool)>| v.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
    assert_eq!(
        rids(&b.after),
        b.before.iter().map(|x| x.0.clone()).collect::<Vec<_>>()
    );
    let mut changed = std::collections::BTreeSet::new();
    let mut tagged = Vec::new();
    for ((rid, before), (rid2, after, tag)) in b.before.iter().zip(&b.after) {
        assert_eq!(rid, rid2);
        let (x, y) = (f64::from_bits(*before), f64::from_bits(*after));
        assert!(
            y >= x || (x.is_nan() && y.is_nan()),
            "{rid}: {x} -> {y} lowered a score"
        );
        if before != after {
            changed.insert(rid.clone());
        }
        if *tag {
            tagged.push(rid.clone());
        }
    }
    assert!(
        changed.len() <= 4,
        "at most 4 rows change: {}",
        changed.len()
    );
    for rid in &changed {
        assert!(
            b.and_rids.contains(rid),
            "{rid} changed but is not an AND row"
        );
    }
    let unique: std::collections::BTreeSet<_> = tagged.iter().cloned().collect();
    assert_eq!(unique.len(), tagged.len(), "every tagged rid is unique");
    assert_eq!(
        unique, changed,
        "the tagged rows are exactly the rows whose score rose"
    );
    // The reference is taken over eligible rows only: the best score before
    // the rule (lift) or the best similarity (floor). A pack row or a
    // lifecycle-ineligible row must never set it.
    if b.status == SelectiveStatus::Triggered && on.mode != SelectiveMode::Off {
        let value: std::collections::HashMap<&str, f64> = match on.mode {
            SelectiveMode::Floor => b
                .sims
                .iter()
                .map(|(r, v)| (r.as_str(), f64::from_bits(*v)))
                .collect(),
            _ => b
                .before
                .iter()
                .map(|(r, v)| (r.as_str(), f64::from_bits(*v)))
                .collect(),
        };
        let want = b
            .eligible
            .iter()
            .filter_map(|r| value.get(r.as_str()).copied())
            .filter(|v| v.is_finite() && *v > 0.0)
            .fold(None, |a: Option<f64>, v| Some(a.map_or(v, |x| x.max(v))));
        assert_eq!(
            b.reference.map(f64::to_bits),
            want.map(f64::to_bits),
            "{:?}: the reference is the best eligible {}",
            on.mode,
            if on.mode == SelectiveMode::Floor {
                "similarity"
            } else {
                "score"
            }
        );
    }
    for rid in &tagged {
        assert!(b.and_rids.contains(rid), "{rid} tagged but not an AND row");
        assert!(b.eligible.contains(rid), "{rid} tagged but not eligible");
    }
    if b.status != SelectiveStatus::Triggered {
        assert!(tagged.is_empty() && changed.is_empty());
        assert_eq!(
            q2(&off.results),
            q2(&on.results),
            "untriggered: final result identical to off"
        );
    }
}

/// `n_and` records contain both query words; 20 contain one; 20 neither.
fn and_store(dim: usize, n_and: usize, seed: u64) -> (YantrikDB, Vec<String>) {
    let db = YantrikDB::new(":memory:", dim).unwrap();
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut inputs = Vec::new();
    for i in 0..n_and {
        let c = 0.20 + 0.02 * i as f32;
        inputs.push(input(
            &format!("zephyr quokka record {i} with plain words"),
            0.5,
            unit_with_cos(&mut rng, c, dim),
        ));
    }
    for i in 0..20 {
        let word = if i % 2 == 0 { "zephyr" } else { "quokka" };
        let c = rng.gen_range(0.3f32..0.7);
        inputs.push(input(
            &format!("{word} only note {i} about routine logistics"),
            0.5,
            unit_with_cos(&mut rng, c, dim),
        ));
    }
    for i in 0..20 {
        let c = rng.gen_range(0.4f32..0.9);
        inputs.push(input(
            &format!("unrelated filler {i} on assorted chores"),
            0.5,
            unit_with_cos(&mut rng, c, dim),
        ));
    }
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();
    (db, rids[..n_and].to_vec())
}

#[test]
fn and_counts_0_1_4_and_5() {
    for (n, want) in [
        (0, SelectiveStatus::NotSelective),
        (1, SelectiveStatus::Triggered),
        (4, SelectiveStatus::Triggered),
        (5, SelectiveStatus::NotSelective),
    ] {
        let (db, and_rids) = and_store(16, n, 7 + n as u64);
        let q = e0(16);
        let off = run(&db, SelectiveMode::Off, &q, "zephyr quokka", 10);
        for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
            let on = run(&db, mode, &q, "zephyr quokka", 10);
            assert_eq!(on.probe.status, want, "AND count {n}, {mode:?}");
            check_g1(&off, &on);
            // Explain: the AND count and the trigger or
            // abstention reason on every query the rule is on for.
            let lane = &on.explain.lanes["selective_match"];
            let reason = lane.reason.as_deref().unwrap_or_default();
            assert!(
                reason.contains(&format!("mode={}", mode.as_str())),
                "{reason}"
            );
            assert!(
                reason.contains(&format!("status={}", want.as_str())),
                "{reason}"
            );
            assert!(reason.contains(&format!("and_count={n}")), "{reason}");
            if want != SelectiveStatus::Triggered {
                assert_eq!(lane.status, "never_ran");
                assert_eq!(lane.candidates, 0);
            }
            if want == SelectiveStatus::Triggered {
                // The rows matched, and each tagged row's score delta.
                assert!(reason.contains(&format!("in_pool={n}")), "{reason}");
                assert!(reason.contains("reference="), "{reason}");
                for rid in &and_rids {
                    assert!(reason.contains(&format!(" {rid}:+")), "{reason}");
                }
                let tagged_in_pool = on
                    .explain
                    .pool
                    .iter()
                    .filter(|p| p.lanes_admitted.iter().any(|l| l == "selective_match"))
                    .count();
                assert_eq!(tagged_in_pool, n, "explain marks every tagged row");
                let mut got = on.probe.and_rids.clone();
                got.sort();
                let mut exp = and_rids.clone();
                exp.sort();
                assert_eq!(got, exp, "the AND rows are the rule's input");
                let tagged = on.probe.after.iter().filter(|x| x.2).count();
                assert_eq!(tagged, n, "every AND row was a candidate and is tagged");
                let lane = &on.explain.lanes["selective_match"];
                assert_eq!(lane.status, "ran");
                assert_eq!(lane.candidates, n);
            }
        }
        assert!(
            !off.explain.lanes.contains_key("selective_match"),
            "explain is unchanged with the rule off"
        );
    }
}

#[test]
fn duplicated_query_terms_abstain() {
    let (db, _) = and_store(16, 2, 11);
    let q = e0(16);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        for text in ["quokka quokka", "Quokka quokka QUOKKA"] {
            let off = run(&db, SelectiveMode::Off, &q, text, 10);
            let on = run(&db, mode, &q, text, 10);
            assert_eq!(
                on.probe.status,
                SelectiveStatus::DuplicateTerms,
                "{mode:?} {text}"
            );
            check_g1(&off, &on);
        }
        // A single keyword never triggers.
        let off = run(&db, SelectiveMode::Off, &q, "quokka", 10);
        let on = run(&db, mode, &q, "quokka", 10);
        assert_eq!(on.probe.status, SelectiveStatus::TooFewGroups, "{mode:?}");
        check_g1(&off, &on);
    }
}

fn extra_queries() -> usize {
    crate::engine::recall::SELECTIVE_EXTRA_QUERIES.with(std::cell::Cell::get)
}

/// Filter on (the shipped default): a person term no longer makes the rule
/// abstain. The selective set is the AND over the user's own groups, from
/// one extra query. Here no record holds all three terms, so
/// nothing triggers, and the shortened AND's row is never tagged.
#[test]
fn a_person_term_uses_the_full_and() {
    let (db, _) = and_store(16, 1, 13);
    db.relate("Zelda", "Mike", "knows", 1.0).unwrap();
    let q = e0(16);
    let text = "zelda zephyr quokka";
    let off = run(&db, SelectiveMode::Off, &q, text, 10);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        let before = extra_queries();
        let on = run(&db, mode, &q, text, 10);
        assert_eq!(extra_queries() - before, 1, "{mode:?}: one extra AND query");
        assert_eq!(on.probe.status, SelectiveStatus::NotSelective, "{mode:?}");
        assert!(
            on.probe.after.iter().all(|x| !x.2),
            "{mode:?}: nothing tagged"
        );
        check_g1(&off, &on);
    }
}

/// The full-AND record (it holds the person term too) is the only selective
/// row; the two records matching only the shortened AND are not. The lifted
/// row leads the final result although its cosine is the lowest of the
/// matches. Deleting the 2.3 branch at the call site makes this fail (the
/// rule would abstain).
#[test]
fn the_full_and_row_of_a_person_term_query_is_lifted() {
    let (db, shortened) = and_store(16, 2, 19);
    let mut rng = SmallRng::seed_from_u64(1919);
    let full = db
        .record_batch(&[input(
            "zelda zephyr quokka shared note",
            0.5,
            unit_with_cos(&mut rng, 0.15, 16),
        )])
        .unwrap()
        .remove(0);
    db.search_state.load().vec_index.compact().unwrap();
    db.relate("Zelda", "Mike", "knows", 1.0).unwrap();
    let q = e0(16);
    let text = "zelda zephyr quokka";
    let off = run(&db, SelectiveMode::Off, &q, text, 5);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        let before = extra_queries();
        let on = run(&db, mode, &q, text, 5);
        assert_eq!(extra_queries() - before, 1, "{mode:?}: one extra AND query");
        assert_eq!(on.probe.status, SelectiveStatus::Triggered, "{mode:?}");
        assert_eq!(
            on.probe.and_rids,
            vec![full.clone()],
            "{mode:?}: the full AND"
        );
        for (rid, _, tagged) in &on.probe.after {
            if *tagged {
                assert_eq!(rid, &full, "{mode:?}: every tagged row is in the full AND");
            }
            assert!(!(shortened.contains(rid) && *tagged));
        }
        assert_eq!(&on.results[0].0, &full, "{mode:?}: the full-AND row leads");
        let reason = on.explain.lanes["selective_match"]
            .reason
            .clone()
            .unwrap_or_default();
        assert!(reason.contains("extra_query=true"), "{mode:?}: {reason}");
        assert!(on.results[0].2);
        check_g1(&off, &on);
    }
}

/// When the shortened AND is empty, the full AND is empty by containment:
/// no extra query runs.
#[test]
fn no_extra_query_when_the_shortened_and_is_empty() {
    let (db, _) = and_store(16, 1, 23);
    db.relate("Zelda", "Mike", "knows", 1.0).unwrap();
    let q = e0(16);
    // Two remaining groups whose AND is empty, and one remaining group that
    // matches nothing: either way the full AND is empty by containment.
    for text in ["zelda walrus quokka", "zelda walrus"] {
        let off = run(&db, SelectiveMode::Off, &q, text, 10);
        for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
            let before = extra_queries();
            let on = run(&db, mode, &q, text, 10);
            assert_eq!(extra_queries(), before, "{mode:?} {text}: no extra query");
            assert_eq!(
                on.probe.status,
                SelectiveStatus::NotSelective,
                "{mode:?} {text}"
            );
            check_g1(&off, &on);
        }
    }
    // With the rule off, no extra query ever runs.
    let before = extra_queries();
    run(&db, SelectiveMode::Off, &q, "zelda zephyr quokka", 10);
    assert_eq!(extra_queries(), before);
}

#[test]
fn an_injected_term_abstains() {
    let (db, _) = and_store(16, 1, 17);
    db.relate("Mike", "Flipkart", "works_at", 1.0).unwrap();
    // #434: a work relationship no longer types its subject `person`; the
    // person-typing now needs a person-person relation.
    db.relate("Mike", "Zelda", "knows", 1.0).unwrap();
    let q = e0(16);
    let text = "flipkart team zephyr quokka";
    let off = run(&db, SelectiveMode::Off, &q, text, 10);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        let on = run(&db, mode, &q, text, 10);
        assert_eq!(on.probe.status, SelectiveStatus::Injected, "{mode:?}");
        check_g1(&off, &on);
    }
}

#[test]
fn an_encrypted_store_never_triggers() {
    let key = [7u8; 32];
    let db = YantrikDB::new_encrypted(":memory:", 16, &key).unwrap();
    let mut rng = SmallRng::seed_from_u64(19);
    let mut inputs = vec![input(
        "zephyr quokka the only match",
        0.5,
        unit_with_cos(&mut rng, 0.2, 16),
    )];
    for i in 0..20 {
        let c = rng.gen_range(0.4f32..0.9);
        inputs.push(input(
            &format!("unrelated filler {i}"),
            0.5,
            unit_with_cos(&mut rng, c, 16),
        ));
    }
    db.record_batch(&inputs).unwrap();
    let q = e0(16);
    let off = run(&db, SelectiveMode::Off, &q, "zephyr quokka", 10);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        let on = run(&db, mode, &q, "zephyr quokka", 10);
        assert_eq!(on.probe.status, SelectiveStatus::FtsNotRun, "{mode:?}");
        check_g1(&off, &on);
    }
}

#[test]
fn a_finite_lane_quota_keeps_the_invariants() {
    let quota = Tuning {
        quota_lexical: 0.4,
        quota_vector: 0.6,
        ..Tuning::default()
    };
    crate::engine::recall::QUOTA_TUNING_IN_THIS_THREAD.with(|c| *c.borrow_mut() = Some(quota));
    let (db, _) = and_store(16, 3, 23);
    let q = e0(16);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        for text in ["zephyr quokka", "routine logistics"] {
            let off = run(&db, SelectiveMode::Off, &q, text, 5);
            let on = run(&db, mode, &q, text, 5);
            check_g1(&off, &on);
            let again = run(&db, mode, &q, text, 5);
            assert_eq!(
                q2(&on.results),
                q2(&again.results),
                "{mode:?}: deterministic under a quota"
            );
        }
    }
    crate::engine::recall::QUOTA_TUNING_IN_THIS_THREAD.with(|c| *c.borrow_mut() = None);
}

#[test]
fn deterministic_across_three_opens_with_tied_ranks() {
    let dir = std::env::temp_dir().join(format!("ydb-selective-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tie.db");
    let path = path.to_str().unwrap();
    {
        let db = YantrikDB::new(path, 16).unwrap();
        let mut rng = SmallRng::seed_from_u64(29);
        // Two AND rows with the same length, term counts and cosine: tied
        // bm25 ranks and tied scores, broken only by rid.
        let mut inputs = vec![
            input(
                "zephyr quokka alpha note",
                0.5,
                unit_with_cos(&mut rng, 0.3, 16),
            ),
            input(
                "zephyr quokka bravo note",
                0.5,
                unit_with_cos(&mut rng, 0.3, 16),
            ),
        ];
        for i in 0..30 {
            let c = rng.gen_range(0.4f32..0.9);
            inputs.push(input(
                &format!("unrelated filler {i}"),
                0.5,
                unit_with_cos(&mut rng, c, 16),
            ));
        }
        db.record_batch(&inputs).unwrap();
        db.search_state.load().vec_index.compact().unwrap();
    }
    let q = e0(16);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        let mut seen: Vec<Vec<(String, u64, bool)>> = Vec::new();
        for _ in 0..3 {
            let db = YantrikDB::new(path, 16).unwrap();
            let on = run(&db, mode, &q, "zephyr quokka", 5);
            assert_eq!(on.probe.status, SelectiveStatus::Triggered, "{mode:?}");
            assert_eq!(on.results.iter().filter(|r| r.2).count(), 2, "{mode:?}");
            seen.push(on.results);
        }
        assert_eq!(q2(&seen[0]), q2(&seen[1]), "{mode:?}");
        assert_eq!(q2(&seen[1]), q2(&seen[2]), "{mode:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One record holds both query words at low cosine; a non-matching record
/// sits at high cosine. Off: the high-cosine record leads. Lift and floor:
/// the selective match leads. Deleting the rule's call site in
/// `recall_inner` fails this test.
fn matching_row_outranks_higher_cosine(dim: usize) {
    let db = YantrikDB::new(":memory:", dim).unwrap();
    let mut rng = SmallRng::seed_from_u64(31 + dim as u64);
    let mut inputs = vec![
        input(
            "the zephyr quokka ledger entry",
            0.5,
            unit_with_cos(&mut rng, 0.30, dim),
        ),
        input(
            "a closely related paraphrase",
            0.5,
            unit_with_cos(&mut rng, 0.90, dim),
        ),
    ];
    for i in 0..30 {
        let c = rng.gen_range(0.0f32..0.6);
        inputs.push(input(
            &format!("filler {i} on assorted chores"),
            0.5,
            unit_with_cos(&mut rng, c, dim),
        ));
    }
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();
    let (target, rival) = (&rids[0], &rids[1]);
    let q = e0(dim);
    let off = run(&db, SelectiveMode::Off, &q, "zephyr quokka", 5);
    assert_eq!(
        &off.results[0].0, rival,
        "dim {dim}: off, the high-cosine row leads"
    );
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        let on = run(&db, mode, &q, "zephyr quokka", 5);
        assert_eq!(
            &on.results[0].0, target,
            "dim {dim} {mode:?}: the selective match leads"
        );
        assert!(on.results[0].2, "and carries the tag");
        check_g1(&off, &on);
    }
}

#[test]
fn a_selective_match_outranks_a_higher_cosine_row_at_64_dims() {
    matching_row_outranks_higher_cosine(64);
}

#[test]
fn a_selective_match_outranks_a_higher_cosine_row_at_384_dims() {
    matching_row_outranks_higher_cosine(384);
}

#[test]
fn a_raised_row_writes_a_marked_impression() {
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        raised_row_writes_a_marked_impression(mode);
    }
}

fn recall_plain(db: &YantrikDB, q: &[f32], text: &str, top_k: usize) -> Vec<RecallResult> {
    db.recall(
        q,
        top_k,
        None,
        None,
        false,
        true,
        Some(text),
        false,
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
}

/// `(episode, weight_generation)` of every impression of `rid`, oldest first.
fn impressions_of(db: &YantrikDB, rid: &str) -> Vec<(String, i64)> {
    let conn = db.conn();
    let mut stmt = conn
        .prepare(
            "SELECT episode_id, weight_generation FROM recall_impressions \
             WHERE rid = ?1 ORDER BY created_at, episode_id",
        )
        .unwrap();
    let rows = stmt
        .query_map(params![rid], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    rows
}

fn raised_row_writes_a_marked_impression(mode: SelectiveMode) {
    let (db, and_rids) = and_store(16, 1, 37);
    let q = e0(16);
    let _m = Mode::set(mode);
    let results = recall_plain(&db, &q, "zephyr quokka", 10);
    let raised = results.iter().find(|r| r.rid == and_rids[0]).unwrap();
    assert!(
        raised.why_retrieved.iter().any(|w| w == SELECTIVE_TAG),
        "{mode:?}: the AND row carries the tag"
    );
    let marker = crate::engine::impressions::SELECTIVE_MATCH_GENERATION;
    let own = impressions_of(&db, &and_rids[0]);
    assert_eq!(own.len(), 1, "{mode:?}: the raised row has one impression");
    assert_eq!(own[0].1, marker, "{mode:?}: under the marker generation");
    for other in results.iter().filter(|r| r.rid != and_rids[0]) {
        let theirs = impressions_of(&db, &other.rid);
        assert_eq!(theirs.len(), 1, "{mode:?}: untagged rows write theirs");
        assert_ne!(theirs[0].1, marker, "{mode:?}: unmarked");
        assert_eq!(theirs[0].0, own[0].0, "{mode:?}: one episode per recall");
    }
}

/// Review finding: with no impression for a tagged row, a label on it bound
/// to the rid's previous impression, from another query. Q1 serves the
/// target untagged; Q2 serves it tagged; feedback must bind to Q2.
#[test]
fn feedback_on_a_raised_row_binds_to_the_recall_that_served_it() {
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        let (db, and_rids) = and_store(16, 1, 41);
        let target = &and_rids[0];
        let q = e0(16);
        let _m = Mode::set(mode);
        let q1 = recall_plain(&db, &q, "quokka", 30);
        let served = q1.iter().find(|r| &r.rid == target).expect("Q1 serves it");
        assert!(
            !served.why_retrieved.iter().any(|w| w == SELECTIVE_TAG),
            "{mode:?}: Q1 (one keyword) never triggers"
        );
        let q2 = recall_plain(&db, &q, "zephyr quokka", 10);
        let served = q2.iter().find(|r| &r.rid == target).expect("Q2 serves it");
        assert!(
            served.why_retrieved.iter().any(|w| w == SELECTIVE_TAG),
            "{mode:?}: Q2 raises it"
        );
        let eps = impressions_of(&db, target);
        assert_eq!(eps.len(), 2, "{mode:?}: one impression per recall");
        let (q1_ep, q2_ep) = (eps[0].0.clone(), eps[1].0.clone());
        assert_ne!(q1_ep, q2_ep);
        db.recall_feedback(None, None, target, "irrelevant", None, None)
            .unwrap();
        let bound: Vec<(String, i64)> = {
            let conn = db.conn();
            let mut stmt = conn
                .prepare("SELECT episode_id, polarity FROM ranking_labels WHERE rid = ?1")
                .unwrap();
            let rows = stmt
                .query_map(params![target], |r| Ok((r.get(0)?, r.get(1)?)))
                .unwrap()
                .collect::<std::result::Result<Vec<_>, _>>()
                .unwrap();
            rows
        };
        assert_eq!(
            bound,
            vec![(q2_ep.clone(), -1)],
            "{mode:?}: the label binds to Q2's episode, not Q1's ({q1_ep})"
        );
    }
}

/// An unverified synthesis row with the highest cosine in the store. A lane
/// still admits it to the pool (the lifecycle `retain` after the rule is
/// what removes it), so it is present at the insertion point. It must
/// neither set the reference nor move.
#[test]
fn an_unverified_synthesis_row_never_sets_the_reference() {
    let (db, and_rids) = and_store(16, 1, 47);
    let mut rng = SmallRng::seed_from_u64(4747);
    let synth = db
        .record_batch(&[input(
            "a synthesis draft about the ledger",
            0.9,
            unit_with_cos(&mut rng, 0.99, 16),
        )])
        .unwrap()
        .remove(0);
    db.search_state.load().vec_index.compact().unwrap();
    db.conn()
        .execute(
            "UPDATE memories SET synthesis_state = 'unverified' WHERE rid = ?1",
            params![synth],
        )
        .unwrap();
    db.scoring_cache
        .write()
        .get_mut(&synth)
        .expect("cached")
        .synthesis_state = Some("unverified".to_string());
    let q = e0(16);
    let off = run(&db, SelectiveMode::Off, &q, "zephyr quokka", 10);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        let on = run(&db, mode, &q, "zephyr quokka", 10);
        assert_eq!(on.probe.status, SelectiveStatus::Triggered, "{mode:?}");
        let values = if mode == SelectiveMode::Floor {
            &on.probe.sims
        } else {
            &on.probe.before
        };
        let synth_value = values
            .iter()
            .find(|x| x.0 == synth)
            .map(|x| f64::from_bits(x.1))
            .expect("the unverified row is in the pool at the insertion point");
        assert!(
            !on.probe.eligible.contains(&synth),
            "{mode:?}: and is ineligible"
        );
        assert!(
            on.probe.reference.unwrap() < synth_value,
            "{mode:?}: it would have been the reference"
        );
        let synth_after = on.probe.after.iter().find(|x| x.0 == synth).unwrap();
        assert!(!synth_after.2, "{mode:?}: never tagged");
        // check_g1 pins the reference to the best ELIGIBLE value.
        check_g1(&off, &on);
        assert!(
            on.results.iter().all(|r| r.0 != synth),
            "{mode:?}: retained out"
        );
        let tagged: Vec<&String> = on.results.iter().filter(|r| r.2).map(|r| &r.0).collect();
        assert_eq!(tagged, vec![&and_rids[0]], "{mode:?}");
    }
}

// ── a mounted pack ───────────────────────────────────────────────────

struct FixedEmbedder;
impl crate::types::Embedder for FixedEmbedder {
    fn embed(&self, _text: &str) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(e0(16))
    }
    fn dim(&self) -> usize {
        16
    }
    fn fingerprint(&self) -> Option<String> {
        Some("selective-test".to_string())
    }
    fn name(&self) -> Option<String> {
        Some("fixed".to_string())
    }
}

#[test]
fn a_pack_row_is_never_the_reference_and_never_moves() {
    use crate::engine::pack::{PackEmbedder, PackManifest};
    let dir = std::env::temp_dir().join(format!("ydb-selective-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pack_path = dir.join("p.ydbpack");
    {
        let mut src = YantrikDB::new(dir.join("src.db").to_str().unwrap(), 16).unwrap();
        src.set_embedder(Box::new(FixedEmbedder)).unwrap();
        let mut rng = SmallRng::seed_from_u64(41);
        src.record_batch(&[
            input(
                "pack row about the same topic",
                0.5,
                unit_with_cos(&mut rng, 0.99, 16),
            ),
            input("second pack row", 0.5, unit_with_cos(&mut rng, 0.95, 16)),
        ])
        .unwrap();
        src.adopt_embedder_identity().unwrap();
        let manifest = PackManifest {
            name: "selective".into(),
            version: "1.0.0".into(),
            origin: "test/selective".into(),
            description: None,
            embedder: PackEmbedder {
                name: Some("fixed".into()),
                digest: Some("selective-test".into()),
                dim: 16,
            },
            content_digest: None,
            corpus_rows: 0,
            namespace: None,
            publisher_pubkey: None,
            signature: None,
            constitution: vec![],
            coverage: vec![],
            recommended_top_k: None,
            recommended_min_similarity: None,
            reembedded_from: None,
        };
        src.seal_pack(pack_path.to_str().unwrap(), &manifest, None)
            .unwrap();
    }
    let mut host = YantrikDB::new(dir.join("host.db").to_str().unwrap(), 16).unwrap();
    host.set_embedder(Box::new(FixedEmbedder)).unwrap();
    let mut rng = SmallRng::seed_from_u64(43);
    // A low cosine, so that both forms raise it: the floor's target is
    // RHO_F x the best eligible (host) similarity.
    let mut inputs = vec![input(
        "zephyr quokka host record",
        0.5,
        unit_with_cos(&mut rng, 0.05, 16),
    )];
    for i in 0..20 {
        let c = rng.gen_range(0.2f32..0.5);
        inputs.push(input(
            &format!("host filler {i}"),
            0.5,
            unit_with_cos(&mut rng, c, 16),
        ));
    }
    let rids = host.record_batch(&inputs).unwrap();
    host.adopt_embedder_identity().unwrap();
    host.mount_pack(pack_path.to_str().unwrap()).unwrap();
    let q = e0(16);
    let off = run(&host, SelectiveMode::Off, &q, "zephyr quokka", 10);
    for mode in [SelectiveMode::Lift, SelectiveMode::Floor] {
        pack_rows_stay_out_of_the_rule(&host, &off, mode, &rids[0]);
    }
    drop(host);
    let _ = std::fs::remove_dir_all(&dir);
}

fn pack_rows_stay_out_of_the_rule(host: &YantrikDB, off: &Run, mode: SelectiveMode, target: &str) {
    let q = e0(16);
    let on = run(host, mode, &q, "zephyr quokka", 10);
    assert_eq!(on.probe.status, SelectiveStatus::Triggered, "{mode:?}");
    check_g1(off, &on);
    let pack_rids: Vec<&str> = on
        .explain
        .pool
        .iter()
        .filter(|p| p.lanes_admitted.iter().any(|l| l == "pack"))
        .map(|p| p.rid.as_str())
        .collect();
    assert!(!pack_rids.is_empty(), "the pack is mounted and competes");
    for p in &pack_rids {
        assert!(
            !on.probe.eligible.iter().any(|e| e == p),
            "pack rows are ineligible"
        );
    }
    // The pack rows out-rank every host row on both score and similarity,
    // so check_g1's reference check above would fail if either set it.
    let values = if mode == SelectiveMode::Floor {
        &on.probe.sims
    } else {
        &on.probe.before
    };
    let pack_best = values
        .iter()
        .filter(|(r, _)| pack_rids.contains(&r.as_str()))
        .map(|(_, v)| f64::from_bits(*v))
        .fold(f64::MIN, f64::max);
    assert!(
        on.probe.reference.unwrap() < pack_best,
        "{mode:?}: a pack row would have been a higher reference"
    );
    // The host match rose, but only toward RHO x the best HOST value: had
    // the pack row been the reference it would now lead the pack row.
    let pos = |rid: &str| on.results.iter().position(|r| r.0 == rid);
    let target_pos = pos(target).expect("the host match is returned");
    assert!(
        on.results[target_pos].2,
        "{mode:?}: the host match is tagged"
    );
    let before = off.probe.before.iter().find(|x| x.0 == target).unwrap().1;
    let after = on.probe.after.iter().find(|x| x.0 == target).unwrap().1;
    assert!(
        f64::from_bits(after) > f64::from_bits(before),
        "{mode:?}: the host match rose"
    );
    let best_pack = on
        .results
        .iter()
        .position(|r| pack_rids.contains(&r.0.as_str()))
        .expect("a pack row is returned");
    assert!(
        best_pack < target_pos,
        "{mode:?}: the pack row still leads the raised host row"
    );
}
