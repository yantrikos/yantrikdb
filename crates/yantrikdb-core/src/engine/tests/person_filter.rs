//! The person-name keyword filter switch (`YANTRIKDB_PERSON_FILTER`,
//! DESIGN_v2 2026-12-15, section 1.3; stage A gates A-G1 and A-G8).
//!
//! A-G1, checked here on fixtures:
//! - with the filter off, the FTS keyword list before group injection equals
//!   the user's list (`raw_keywords`) on every query;
//! - on every query where the shipped filter removed no keyword, off is
//!   identical to on (rids, order, scores);
//! - fixtures: a person entity matched; none matched; every keyword is a
//!   person token; a group-injection query.
//!
//! A-G8: the switch moves results through the call site in `recall_inner`,
//! not only through the helper. `the_off_branch_admits_a_person_term_match`
//! asserts on final results and fails if the off branch is not taken.

use super::*;
use crate::base::tuning::SelectiveMode;
use crate::engine::recall::{KeywordProbe, KEYWORD_PROBE, PERSON_FILTER_IN_THIS_THREAD};
use crate::engine::selective::{SelectiveStatus, INSERTION_PROBE, SELECTIVE_IN_THIS_THREAD};
use rand::{rngs::SmallRng, Rng, SeedableRng};

const DIM: usize = 16;

fn unit_with_cos(rng: &mut SmallRng, c: f32) -> Vec<f32> {
    let mut tail: Vec<f32> = (1..DIM).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let n = tail.iter().map(|x| x * x).sum::<f32>().sqrt();
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut v = Vec::with_capacity(DIM);
    v.push(c);
    v.extend(tail.iter_mut().map(|x| *x / n * s));
    v
}

fn e0() -> Vec<f32> {
    let mut q = vec![0.0f32; DIM];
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

/// Sets the filter switch (and the selective rule, when given) for this
/// thread and clears both probes; restores everything on drop.
struct Switch;
impl Switch {
    fn set(filter_on: bool, selective: Option<SelectiveMode>) -> Self {
        PERSON_FILTER_IN_THIS_THREAD.with(|c| c.set(Some(filter_on)));
        if let Some(m) = selective {
            SELECTIVE_IN_THIS_THREAD.with(|c| c.set(Some((m, m.default_rho()))));
        }
        KEYWORD_PROBE.with(|p| p.borrow_mut().clear());
        INSERTION_PROBE.with(|p| p.borrow_mut().clear());
        Switch
    }
}
impl Drop for Switch {
    fn drop(&mut self) {
        PERSON_FILTER_IN_THIS_THREAD.with(|c| c.set(None));
        SELECTIVE_IN_THIS_THREAD.with(|c| c.set(None));
        KEYWORD_PROBE.with(|p| p.borrow_mut().clear());
        INSERTION_PROBE.with(|p| p.borrow_mut().clear());
    }
}

struct Run {
    /// Final results: (rid, score quantized at 1e-6).
    results: Vec<(String, i64)>,
    keywords: KeywordProbe,
    status: Option<SelectiveStatus>,
}

fn run(
    db: &YantrikDB,
    filter_on: bool,
    selective: Option<SelectiveMode>,
    text: &str,
    top_k: usize,
) -> Run {
    let _s = Switch::set(filter_on, selective);
    let (results, _) = db
        .recall_explained(
            &e0(),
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
    let probes = KEYWORD_PROBE.with(|p| p.borrow().clone());
    assert_eq!(probes.len(), 1, "one recall, one keyword probe");
    let status = INSERTION_PROBE.with(|p| p.borrow().last().map(|x| x.status));
    Run {
        // Scores of two separate recalls differ in the last bits (decay and
        // recency read the clock); compare at the engine's 1e-6 quantum.
        results: results
            .iter()
            .map(|r| {
                (
                    r.rid.clone(),
                    crate::engine::lexical::quantize_score(r.score) as i64,
                )
            })
            .collect(),
        keywords: probes.into_iter().next().unwrap(),
        status,
    }
}

/// 60 high-cosine fillers (they fill the vector pool), 2 records holding both
/// "zephyr" and "quokka", and `extra` records appended last. Returns the db
/// and the rids of the extra records.
fn store(extra: &[(&str, f32)]) -> (YantrikDB, Vec<String>) {
    let db = YantrikDB::new(":memory:", DIM).unwrap();
    let mut rng = SmallRng::seed_from_u64(4101);
    let mut inputs = Vec::new();
    for i in 0..60 {
        let c = rng.gen_range(0.5f32..0.95);
        inputs.push(input(
            &format!("filler entry {i} on routine logistics"),
            0.5,
            unit_with_cos(&mut rng, c),
        ));
    }
    for i in 0..2 {
        inputs.push(input(
            &format!("zephyr quokka record {i} with plain words"),
            0.5,
            unit_with_cos(&mut rng, 0.3),
        ));
    }
    for (text, c) in extra {
        inputs.push(input(text, 0.5, unit_with_cos(&mut rng, *c)));
    }
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();
    let n = extra.len();
    (db, rids[rids.len() - n..].to_vec())
}

fn lower(v: &[String]) -> Vec<String> {
    v.iter().map(|s| s.to_lowercase()).collect()
}

#[test]
fn a_matched_person_entity_is_removed_only_when_on() {
    let (db, _) = store(&[]);
    db.relate("Zelda", "Mike", "knows", 1.0).unwrap();
    let text = "zelda zephyr quokka";
    let on = run(&db, true, Some(SelectiveMode::Lift), text, 10);
    let off = run(&db, false, Some(SelectiveMode::Lift), text, 10);
    assert_eq!(lower(&on.keywords.raw), ["zelda", "zephyr", "quokka"]);
    assert_eq!(
        lower(&on.keywords.after_filter),
        ["zephyr", "quokka"],
        "on: the person token is removed"
    );
    assert_eq!(
        off.keywords.after_filter, off.keywords.raw,
        "off: the keyword list is the user's"
    );
    assert_eq!(off.keywords.after_injection, off.keywords.raw);
    // The person-name abstention never occurs: with the filter off the list
    // is the user's; with it on, the rule uses the full AND (DESIGN_v2 2.3).
    assert_ne!(on.status, Some(SelectiveStatus::PersonFiltered));
    assert_ne!(off.status, Some(SelectiveStatus::PersonFiltered));
}

#[test]
fn no_matched_person_entity_is_identical_on_and_off() {
    let (db, _) = store(&[]);
    db.relate("Zelda", "Mike", "knows", 1.0).unwrap();
    for text in ["zephyr quokka", "routine logistics quokka", "filler zephyr"] {
        let on = run(&db, true, None, text, 10);
        let off = run(&db, false, None, text, 10);
        assert_eq!(on.keywords.after_filter, on.keywords.raw, "{text}");
        assert_eq!(off.keywords.after_filter, off.keywords.raw, "{text}");
        assert_eq!(on.keywords.after_injection, off.keywords.after_injection);
        assert_eq!(on.results, off.results, "{text}: final result identical");
    }
}

#[test]
fn a_query_of_person_tokens_only_keeps_its_list_either_way() {
    // When every keyword is a person token the shipped filter keeps the
    // whole list (an empty list would disable FTS), so on and off agree.
    let (db, _) = store(&[("zelda wrote this note", 0.2)]);
    db.relate("Zelda", "Mike", "knows", 1.0).unwrap();
    for text in ["zelda", "Zelda Mike"] {
        let on = run(&db, true, None, text, 10);
        let off = run(&db, false, None, text, 10);
        assert_eq!(on.keywords.after_filter, on.keywords.raw, "{text}");
        assert_eq!(off.keywords.after_filter, off.keywords.raw, "{text}");
        assert_eq!(on.results, off.results, "{text}: final result identical");
    }
}

#[test]
fn group_injection_still_runs_with_the_filter_off() {
    let (db, _) = store(&[]);
    db.relate("Zelda", "Mike", "knows", 1.0).unwrap();
    let text = "zelda team zephyr";
    let on = run(&db, true, Some(SelectiveMode::Lift), text, 10);
    let off = run(&db, false, Some(SelectiveMode::Lift), text, 10);
    assert_eq!(lower(&off.keywords.raw), ["zelda", "team", "zephyr"]);
    assert_eq!(
        off.keywords.after_filter, off.keywords.raw,
        "off: before injection the list is the user's"
    );
    assert_eq!(lower(&on.keywords.after_filter), ["team", "zephyr"]);
    for r in [&on, &off] {
        assert!(
            lower(&r.keywords.after_injection).contains(&"mike".to_string()),
            "injection adds the connected person either way"
        );
    }
    assert_eq!(off.status, Some(SelectiveStatus::Injected));
}

#[test]
fn the_off_branch_admits_a_person_term_match() {
    // The target holds the person token and nothing else of the query, and
    // its cosine is far below the 60 fillers, so only the keyword lane can
    // admit it. On: "zelda" is removed, the list is ["zephyr"], and the
    // target is never a candidate. Off: AND finds nothing, OR matches the
    // target, and the keyword reserve keeps it in the final top 5. Deleting
    // the off branch at the call site makes this fail.
    let (db, extra) = store(&[("zelda wrote this note about the garden", 0.15)]);
    db.relate("Zelda", "Mike", "knows", 1.0).unwrap();
    let target = &extra[0];
    let text = "zelda zephyr";
    let on = run(&db, true, None, text, 5);
    let off = run(&db, false, None, text, 5);
    assert!(
        !on.results.iter().any(|(r, _)| r == target),
        "on: the person-token match is not retrieved"
    );
    assert!(
        off.results.iter().any(|(r, _)| r == target),
        "off: the person-token match is retrieved"
    );
}
