//! The selective-match rule.
//!
//! # What it is for
//!
//! The additive keyword boost stays exactly as it is: on the production
//! store at 384 dimensions it is the most valuable single term in recall
//! (turning it off loses 23% of the pool's golds and takes literal
//! self-retrieval hit@1 from 0.94 to 0.61). A stronger global boost helps
//! literal and identifier queries and hurts natural questions. This rule
//! adds lexical weight only where lexical evidence is close to decisive on
//! its own: the query's AND search (every content group) matched 1 to 4
//! records. The engine already runs that search and already tests that
//! count; before this rule it dropped the result and fell back to OR.
//!
//! # What it does
//!
//! Score-only. No candidate is admitted, no lexical strength changes, and no
//! row outside the AND result is touched. At most four rows per query move,
//! and none moves down. Two pre-registered forms, chosen by
//! `YANTRIKDB_SELECTIVE_MATCH`:
//!
//! - `floor` (the default): `rel = sim + lex * max(RHO_F * s_top - sim, 0)`
//!   with `s_top` the best eligible similarity and `RHO_F = 1.30`; the row's
//!   score becomes `max(score, composite(rel))`. It passed every recall
//!   gate on MiniLM-384, potion-8M-256 and bundled potion-2M-64.
//! - `lift` (experiments only): `score += lex * max(RHO * S_top - score, 0)`,
//!   with `S_top` the query's best final score among eligible host rows
//!   before any lift and `RHO = 1.05`. Written in units of the query's own
//!   score. It failed the labelled-question gate on bundled-64 stores, so it
//!   is not the default.
//!
//! `off` is the rollback: it restores 0.30.0 scoring at the next process
//! start, with no stored state.
//!
//! A row is tagged `selective_and_match` only when the rule raised its
//! score. An AND row the rule left unchanged (its score was already at or
//! above the target) is not tagged and behaves like any other row; explain
//! still lists it, as `unchanged`. A tagged row's impression is written
//! with the `SELECTIVE_MATCH_GENERATION` marker (see `engine/impressions.rs`)
//! so explicit and caller-used labels bind to the recall that served it,
//! while the learner never fits on it: its score is not a function of the
//! features the ledger stores. Tagged rows do not set the Python binding's
//! `min_score_ratio` cut.

use crate::base::tuning::SelectiveMode;
use crate::base::types::RecallResult;
use std::collections::HashMap;

/// The `why_retrieved` tag on every row the rule touched.
pub(crate) const SELECTIVE_TAG: &str = "selective_and_match";

/// The largest AND result the rule treats as selective. The engine's own
/// test (`fts_hits.len() < 5` replaces AND by OR) is the same boundary.
pub(crate) const SELECTIVE_MAX_ROWS: usize = 4;

#[cfg(test)]
thread_local! {
    /// The test stand-in for `YANTRIKDB_SELECTIVE_MATCH` and
    /// `YANTRIKDB_SELECTIVE_MATCH_RHO`: the tuning is read once per process,
    /// so a test sets the mode for its own thread here.
    pub(crate) static SELECTIVE_IN_THIS_THREAD: std::cell::Cell<Option<(SelectiveMode, f64)>> =
        const { std::cell::Cell::new(None) };
}

/// The mode and multiplier this recall runs with.
pub(crate) fn config() -> (SelectiveMode, f64) {
    #[cfg(test)]
    if let Some(c) = SELECTIVE_IN_THIS_THREAD.with(std::cell::Cell::get) {
        return c;
    }
    let t = crate::base::tuning::tuning();
    (t.selective_match, t.selective_match_rho)
}

/// Why the rule did or did not fire for one query. Decided in the FTS step,
/// read at the insertion point, reported by explain and capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum SelectiveStatus {
    /// FTS did not run (encrypted store, no query text, no keyword).
    #[default]
    FtsNotRun,
    /// Fewer than two distinct normalised keyword groups.
    TooFewGroups,
    /// Two or more groups, but they normalise to fewer than two distinct
    /// keys (a repeated token, or two forms of one stem).
    DuplicateTerms,
    /// The person-name filter removed a query term. With the rule on this is
    /// no longer an abstention: the selective set is the AND over the user's
    /// own groups, from one extra query, so this status is
    /// only reported when the rule is off.
    PersonFiltered,
    /// Group injection added a term the user did not type.
    Injected,
    /// The AND query failed to prepare or run, or a row failed to decode.
    AndIncomplete,
    /// The AND query returned 0 rows, or more than [`SELECTIVE_MAX_ROWS`].
    NotSelective,
    /// Every condition held: the AND rows are the rule's input.
    Triggered,
}

impl SelectiveStatus {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::FtsNotRun => "fts_not_run",
            Self::TooFewGroups => "too_few_groups",
            Self::DuplicateTerms => "duplicate_terms",
            Self::PersonFiltered => "person_filtered",
            Self::Injected => "injected_terms",
            Self::AndIncomplete => "and_incomplete",
            Self::NotSelective => "not_selective",
            Self::Triggered => "triggered",
        }
    }
}

/// What the FTS step hands to the insertion point.
#[derive(Clone, Debug, Default)]
pub(crate) struct SelectiveCapture {
    pub status: SelectiveStatus,
    /// Rows the AND query returned, when it ran (for the report).
    pub and_count: Option<usize>,
    /// `(rid, raw bm25 rank)` of the AND rows; filled only when triggered.
    pub rows: Vec<(String, f64)>,
    /// The normaliser `lexical_strengths` used for this query: the best
    /// (most negative) rank over every FTS phase's rows. Never a normaliser
    /// over the AND rows alone.
    pub best_rank: Option<f64>,
    /// True when the AND rows came from the one extra query over the user's
    /// own groups because the person filter shortened the list.
    pub extra_query: bool,
}

impl SelectiveCapture {
    /// Decide the trigger from the facts the FTS step gathered.
    pub(crate) fn decide(
        distinct_groups: usize,
        group_count: usize,
        person_filtered: bool,
        injected: bool,
        and_result: Option<(&[(String, f64)], bool)>,
    ) -> Self {
        let and_count = and_result.map(|(rows, _)| rows.len());
        let status = if distinct_groups < 2 {
            if group_count >= 2 {
                SelectiveStatus::DuplicateTerms
            } else {
                SelectiveStatus::TooFewGroups
            }
        } else if person_filtered {
            SelectiveStatus::PersonFiltered
        } else if injected {
            SelectiveStatus::Injected
        } else {
            match and_result {
                None => SelectiveStatus::TooFewGroups,
                Some((_, false)) => SelectiveStatus::AndIncomplete,
                Some((rows, true)) if rows.is_empty() || rows.len() > SELECTIVE_MAX_ROWS => {
                    SelectiveStatus::NotSelective
                }
                Some(_) => SelectiveStatus::Triggered,
            }
        };
        let rows = match (status, and_result) {
            (SelectiveStatus::Triggered, Some((rows, _))) => rows.to_vec(),
            _ => Vec::new(),
        };
        Self {
            status,
            and_count,
            rows,
            best_rank: None,
            extra_query: false,
        }
    }
}

/// The normalised key of one keyword group: the stem the engine's FTS group
/// matches as a prefix, or the lowercased token. Two groups with one key
/// (`cache cache`, `caching cached`) are one group for the trigger.
pub(crate) fn group_key(keyword: &str, stem: Option<String>) -> String {
    stem.unwrap_or_else(|| keyword.to_lowercase())
}

/// One query's account of the rule, for explain, capture and the G9 funnel.
#[derive(Clone, Debug, Default)]
pub(crate) struct SelectiveReport {
    pub status: SelectiveStatus,
    pub and_count: Option<usize>,
    /// The AND rows came from the extra query over the user's own groups.
    pub extra_query: bool,
    /// AND rows present in the pool at the insertion point.
    pub in_pool: usize,
    /// Of those, rows that are eligible (host row, lifecycle-eligible).
    pub eligible: usize,
    /// Of those, rows whose lexical strength came from `lex_by_rid`.
    pub lex_available: usize,
    /// Rows whose score actually rose.
    pub raised: usize,
    /// The reference: best eligible score (lift) or similarity (floor).
    pub reference: Option<f64>,
    /// `(rid, score before, score after)` for every eligible AND row in
    /// the pool; only rows with `after > before` are tagged.
    pub deltas: Vec<(String, f64, f64)>,
}

impl SelectiveReport {
    /// A compact one-line account (rids and numbers only) for explain.
    pub(crate) fn summary(&self, mode: SelectiveMode, rho: f64) -> String {
        let mut s = format!(
            "mode={} rho={rho:.3} status={} and_count={} in_pool={} eligible={} lex={} raised={}",
            mode.as_str(),
            self.status.as_str(),
            self.and_count
                .map_or_else(|| "none".to_string(), |n| n.to_string()),
            self.in_pool,
            self.eligible,
            self.lex_available,
            self.raised,
        );
        if self.extra_query {
            s.push_str(" extra_query=true");
        }
        if let Some(r) = self.reference {
            s.push_str(&format!(" reference={r:.6}"));
        }
        for (rid, before, after) in &self.deltas {
            if after > before {
                s.push_str(&format!(" {rid}:{:+.6}", after - before));
            } else {
                s.push_str(&format!(" {rid}:unchanged"));
            }
        }
        s
    }
}

/// Apply the rule at the insertion point (immediately before lane
/// agreement). `eligible` is the host-row and lifecycle predicate, evaluated
/// under the same scoring-cache snapshot the later lifecycle `retain` uses.
/// `composite(rel, row)` is the floor form's composite for a row at
/// relevance `rel`; the lift form does not call it.
///
/// Invariants at the insertion point, pinned by the tests: the candidate set
/// is unchanged; no score decreases; only rows in `cap.rows` change, each at
/// most once; the tagged rows are exactly the rows whose score rose, and
/// every one is eligible; the reference is taken over eligible rows only.
pub(crate) fn apply_selective_match(
    scored: &mut [RecallResult],
    cap: &SelectiveCapture,
    lex_by_rid: &HashMap<String, f64>,
    mode: SelectiveMode,
    rho: f64,
    eligible: impl Fn(&RecallResult) -> bool,
    composite: impl Fn(f64, &RecallResult) -> f64,
) -> SelectiveReport {
    let mut report = SelectiveReport {
        status: cap.status,
        and_count: cap.and_count,
        extra_query: cap.extra_query,
        ..Default::default()
    };
    if mode == SelectiveMode::Off || cap.status != SelectiveStatus::Triggered {
        return report;
    }
    let selective: HashMap<&str, f64> = cap.rows.iter().map(|(r, k)| (r.as_str(), *k)).collect();
    let elig: Vec<bool> = scored.iter().map(&eligible).collect();

    // The reference, over every eligible row, before any row changes.
    let reference = scored
        .iter()
        .zip(&elig)
        .filter(|(_, &e)| e)
        .map(|(r, _)| match mode {
            SelectiveMode::Floor => r.scores.similarity,
            _ => r.score,
        })
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(None, |acc: Option<f64>, v| {
            Some(acc.map_or(v, |a| a.max(v)))
        });

    // Targets: the first pool row of each AND rid, visited in rid order.
    let mut targets: Vec<usize> = Vec::new();
    {
        let mut seen: std::collections::HashSet<&str> = Default::default();
        for (i, r) in scored.iter().enumerate() {
            if selective.contains_key(r.rid.as_str()) && seen.insert(r.rid.as_str()) {
                report.in_pool += 1;
                if elig[i] {
                    targets.push(i);
                }
            }
        }
    }
    targets.sort_by(|&a, &b| scored[a].rid.cmp(&scored[b].rid));
    report.eligible = targets.len();
    let Some(reference) = reference else {
        return report;
    };
    report.reference = Some(reference);

    let normaliser = cap.best_rank.filter(|b| *b < -1e-9);
    for i in targets {
        let rid = scored[i].rid.clone();
        let lex = match lex_by_rid.get(rid.as_str()) {
            Some(l) => {
                report.lex_available += 1;
                *l
            }
            // Not in `lex_by_rid`: the AND rank over the query's normaliser.
            // For a row from the extra query over the user's full list (the
            // person filter shortened the engine's list), that rank comes
            // from a query with more terms than the normaliser's, so the
            // ratio usually clamps to 1.0: such a row gets the full floor.
            // That is what the gates measured; changing it needs a new run.
            None => match normaliser {
                Some(best) => (selective[rid.as_str()] / best).clamp(0.0, 1.0),
                // Mirrors lexical_strengths' degenerate branch.
                None => 1.0,
            },
        };
        let lex = lex.clamp(0.0, 1.0);
        let before = scored[i].score;
        if before.is_finite() {
            let after = match mode {
                SelectiveMode::Lift => {
                    let target = rho * reference;
                    if target > before {
                        before + lex * (target - before)
                    } else {
                        before
                    }
                }
                SelectiveMode::Floor => {
                    let sim = scored[i].scores.similarity;
                    let rel = sim + lex * (rho * reference - sim).max(0.0);
                    let c = composite(rel, &scored[i]);
                    if c.is_finite() && c > before {
                        c
                    } else {
                        before
                    }
                }
                SelectiveMode::Off => before,
            };
            if after > before {
                report.raised += 1;
                scored[i].score = after;
                scored[i].why_retrieved.push(SELECTIVE_TAG.to_string());
            }
        }
        report.deltas.push((rid, before, scored[i].score));
    }
    report
}

/// One recall's insertion-point state, for the G1 invariant tests: the pool
/// immediately before and after the rule, and what the FTS step decided.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct InsertionSnapshot {
    pub status: SelectiveStatus,
    pub and_rids: Vec<String>,
    /// `(rid, score bits)` before the rule.
    pub before: Vec<(String, u64)>,
    /// `(rid, similarity bits)` of the same rows.
    pub sims: Vec<(String, u64)>,
    /// The reference the rule used (best eligible score for the lift, best
    /// eligible similarity for the floor), when it fired.
    pub reference: Option<f64>,
    /// `(rid, score bits, tagged)` after the rule.
    pub after: Vec<(String, u64, bool)>,
    /// Rids the eligibility predicate accepted, after the rule.
    pub eligible: Vec<String>,
}

#[cfg(test)]
thread_local! {
    /// Every recall on this thread appends its insertion-point snapshot.
    pub(crate) static INSERTION_PROBE: std::cell::RefCell<Vec<InsertionSnapshot>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn record_probe(
    before: Vec<(String, u64)>,
    scored: &[RecallResult],
    cap: &SelectiveCapture,
    report: &SelectiveReport,
    eligible: impl Fn(&RecallResult) -> bool,
) {
    let snap = InsertionSnapshot {
        status: cap.status,
        and_rids: cap.rows.iter().map(|(r, _)| r.clone()).collect(),
        before,
        sims: scored
            .iter()
            .map(|r| (r.rid.clone(), r.scores.similarity.to_bits()))
            .collect(),
        reference: report.reference,
        after: scored
            .iter()
            .map(|r| (r.rid.clone(), r.score.to_bits(), is_tagged(r)))
            .collect(),
        eligible: scored
            .iter()
            .filter(|r| eligible(r))
            .map(|r| r.rid.clone())
            .collect(),
    };
    INSERTION_PROBE.with(|p| p.borrow_mut().push(snap));
}

/// Whether a result row carries the rule's tag.
pub(crate) fn is_tagged(r: &RecallResult) -> bool {
    r.why_retrieved.iter().any(|w| w == SELECTIVE_TAG)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::types::{ScoreBreakdown, ScoreContributions};

    fn row(rid: &str, score: f64, sim: f64) -> RecallResult {
        RecallResult {
            rid: rid.to_string(),
            memory_type: "semantic".to_string(),
            text: String::new(),
            created_at: 0.0,
            importance: 0.5,
            valence: 0.0,
            score,
            scores: ScoreBreakdown {
                similarity: sim,
                decay: 0.0,
                recency: 0.0,
                importance: 0.5,
                graph_proximity: 0.0,
                contributions: ScoreContributions {
                    similarity: 0.0,
                    decay: 0.0,
                    recency: 0.0,
                    importance: 0.0,
                    graph_proximity: 0.0,
                },
                valence_multiplier: 1.0,
            },
            why_retrieved: vec![],
            metadata: serde_json::Value::Null,
            namespace: "default".to_string(),
            certainty: 0.8,
            domain: "general".to_string(),
            source: "user".to_string(),
            emotional_state: None,
            current_status: Default::default(),
            superseded_by: None,
            disputed_with: Vec::new(),
            aged_last_verified: None,
            best_span: None,
            pack: None,
            event_time_min: None,
            event_time_max: None,
        }
    }

    fn triggered(rows: &[(&str, f64)]) -> SelectiveCapture {
        let rows: Vec<(String, f64)> = rows.iter().map(|(r, k)| (r.to_string(), *k)).collect();
        let mut c = SelectiveCapture::decide(2, 2, false, false, Some((&rows, true)));
        c.best_rank = Some(-10.0);
        c
    }

    #[test]
    fn decide_covers_every_abstention() {
        let one = vec![("a".to_string(), -1.0)];
        let five: Vec<(String, f64)> = (0..5).map(|i| (format!("r{i}"), -1.0)).collect();
        let four: Vec<(String, f64)> = (0..4).map(|i| (format!("r{i}"), -1.0)).collect();
        let d = |g, n, p, i, a| SelectiveCapture::decide(g, n, p, i, a).status;
        assert_eq!(d(1, 1, false, false, None), SelectiveStatus::TooFewGroups);
        assert_eq!(
            d(1, 2, false, false, Some((&one, true))),
            SelectiveStatus::DuplicateTerms
        );
        assert_eq!(
            d(2, 2, true, false, Some((&one, true))),
            SelectiveStatus::PersonFiltered
        );
        assert_eq!(
            d(2, 3, false, true, Some((&one, true))),
            SelectiveStatus::Injected
        );
        assert_eq!(
            d(2, 2, false, false, Some((&one, false))),
            SelectiveStatus::AndIncomplete
        );
        assert_eq!(
            d(2, 2, false, false, Some((&[], true))),
            SelectiveStatus::NotSelective
        );
        assert_eq!(
            d(2, 2, false, false, Some((&five, true))),
            SelectiveStatus::NotSelective
        );
        assert_eq!(
            d(2, 2, false, false, Some((&four, true))),
            SelectiveStatus::Triggered
        );
        assert_eq!(
            d(2, 2, false, false, Some((&one, true))),
            SelectiveStatus::Triggered
        );
        // Rows are kept only when the rule fires.
        assert!(
            SelectiveCapture::decide(2, 2, false, false, Some((&five, true)))
                .rows
                .is_empty()
        );
    }

    #[test]
    fn lift_moves_only_and_rows_and_never_down() {
        let mut scored = vec![
            row("a", 0.50, 0.8),
            row("b", 0.30, 0.2),
            row("c", 0.10, 0.1),
        ];
        let cap = triggered(&[("b", -10.0), ("z", -9.0)]);
        let lex: HashMap<String, f64> = [("b".to_string(), 1.0)].into();
        let rep = apply_selective_match(
            &mut scored,
            &cap,
            &lex,
            SelectiveMode::Lift,
            1.05,
            |_| true,
            |_, _| unreachable!("the lift never calls the composite"),
        );
        assert_eq!(scored[0].score, 0.50);
        assert_eq!(scored[2].score, 0.10);
        assert!(
            (scored[1].score - 0.525).abs() < 1e-12,
            "full lex reaches RHO x S_top"
        );
        assert!(is_tagged(&scored[1]) && !is_tagged(&scored[0]) && !is_tagged(&scored[2]));
        assert_eq!(
            (rep.in_pool, rep.eligible, rep.lex_available, rep.raised),
            (1, 1, 1, 1)
        );
        assert_eq!(rep.reference, Some(0.50));
    }

    #[test]
    fn lift_is_partial_by_lex_and_uses_the_query_normaliser_as_fallback() {
        let mut scored = vec![row("a", 0.40, 0.8), row("b", 0.20, 0.2)];
        // b is absent from lex_by_rid: lex = rank / best_rank = -5 / -10.
        let cap = triggered(&[("b", -5.0)]);
        apply_selective_match(
            &mut scored,
            &cap,
            &HashMap::new(),
            SelectiveMode::Lift,
            1.05,
            |_| true,
            |_, _| 0.0,
        );
        let want = 0.20 + 0.5 * (1.05 * 0.40 - 0.20);
        assert!((scored[1].score - want).abs() < 1e-12);
    }

    #[test]
    fn a_row_already_above_the_target_keeps_its_score_and_no_tag() {
        let mut scored = vec![row("a", 0.60, 0.8), row("b", 0.10, 0.2)];
        let cap = triggered(&[("a", -10.0)]);
        let lex: HashMap<String, f64> = [("a".to_string(), 1.0)].into();
        let rep = apply_selective_match(
            &mut scored,
            &cap,
            &lex,
            SelectiveMode::Lift,
            1.05,
            |_| true,
            |_, _| 0.0,
        );
        // The best row is lifted to 1.05 x itself: it rises, so it is
        // tagged.
        assert!(scored[0].score > 0.60);
        assert!(is_tagged(&scored[0]));
        assert_eq!(rep.deltas.len(), 1);

        // A row the floor cannot raise keeps its score and gets no tag; the
        // report still lists it, unchanged.
        let mut scored = vec![row("a", 0.60, 0.8), row("b", 0.10, 0.2)];
        let rep = apply_selective_match(
            &mut scored,
            &cap,
            &lex,
            SelectiveMode::Floor,
            1.30,
            |_| true,
            |_, _| 0.30,
        );
        assert_eq!(scored[0].score, 0.60);
        assert!(!is_tagged(&scored[0]));
        assert_eq!((rep.raised, rep.deltas.len()), (0, 1));
        assert!(rep
            .summary(SelectiveMode::Floor, 1.30)
            .contains(" a:unchanged"));
    }

    #[test]
    fn ineligible_rows_neither_set_the_reference_nor_move() {
        let mut scored = vec![
            row("pack", 0.90, 0.9),
            row("a", 0.40, 0.8),
            row("b", 0.20, 0.2),
        ];
        let cap = triggered(&[("pack", -10.0), ("b", -10.0)]);
        let lex: HashMap<String, f64> = [("b".to_string(), 1.0), ("pack".to_string(), 1.0)].into();
        let rep = apply_selective_match(
            &mut scored,
            &cap,
            &lex,
            SelectiveMode::Lift,
            1.05,
            |r| r.rid != "pack",
            |_, _| 0.0,
        );
        assert_eq!(scored[0].score, 0.90);
        assert!(!is_tagged(&scored[0]));
        assert_eq!(
            rep.reference,
            Some(0.40),
            "the pack row is not the reference"
        );
        assert!((scored[2].score - 0.42).abs() < 1e-12);
        assert_eq!((rep.in_pool, rep.eligible), (2, 1));
    }

    #[test]
    fn ineligible_rows_neither_set_the_floor_reference_nor_move() {
        // The pack row and a lifecycle-ineligible row both have a higher
        // similarity than any eligible row. Neither may set s_top.
        let mut scored = vec![
            row("pack", 0.90, 0.95),
            row("unverified", 0.85, 0.90),
            row("a", 0.40, 0.60),
            row("b", 0.20, 0.20),
        ];
        let cap = triggered(&[("pack", -10.0), ("unverified", -10.0), ("b", -10.0)]);
        let lex: HashMap<String, f64> = [
            ("b".to_string(), 1.0),
            ("pack".to_string(), 1.0),
            ("unverified".to_string(), 1.0),
        ]
        .into();
        let rep = apply_selective_match(
            &mut scored,
            &cap,
            &lex,
            SelectiveMode::Floor,
            1.30,
            |r| r.rid != "pack" && r.rid != "unverified",
            |rel, _| 0.5 * rel,
        );
        assert_eq!(
            rep.reference,
            Some(0.60),
            "only eligible rows set the reference"
        );
        assert_eq!(scored[0].score, 0.90);
        assert_eq!(scored[1].score, 0.85);
        assert!(!is_tagged(&scored[0]) && !is_tagged(&scored[1]));
        // rel = 0.2 + 1.0 * (1.30 * 0.60 - 0.2) = 0.78; composite 0.39.
        assert!((scored[3].score - 0.39).abs() < 1e-12);
        assert!(is_tagged(&scored[3]));
        assert_eq!((rep.in_pool, rep.eligible, rep.raised), (3, 1, 1));
    }

    #[test]
    fn a_duplicated_pool_rid_is_tagged_once() {
        let mut scored = vec![
            row("a", 0.40, 0.8),
            row("b", 0.20, 0.2),
            row("b", 0.20, 0.2),
        ];
        let cap = triggered(&[("b", -10.0)]);
        let lex: HashMap<String, f64> = [("b".to_string(), 1.0)].into();
        apply_selective_match(
            &mut scored,
            &cap,
            &lex,
            SelectiveMode::Lift,
            1.05,
            |_| true,
            |_, _| 0.0,
        );
        assert_eq!(scored.iter().filter(|r| is_tagged(r)).count(), 1);
    }

    #[test]
    fn off_and_untriggered_change_nothing() {
        let base = vec![row("a", 0.40, 0.8), row("b", 0.20, 0.2)];
        let lex: HashMap<String, f64> = [("b".to_string(), 1.0)].into();
        for (mode, cap) in [
            (SelectiveMode::Off, triggered(&[("b", -10.0)])),
            (
                SelectiveMode::Lift,
                SelectiveCapture::decide(2, 2, false, false, Some((&[], true))),
            ),
        ] {
            let mut scored = base.clone();
            apply_selective_match(&mut scored, &cap, &lex, mode, 1.05, |_| true, |_, _| 9.0);
            for (x, y) in scored.iter().zip(&base) {
                assert_eq!(x.score.to_bits(), y.score.to_bits());
                assert_eq!(x.why_retrieved, y.why_retrieved);
            }
        }
    }

    #[test]
    fn floor_uses_the_composite_of_the_lifted_relevance() {
        let mut scored = vec![row("a", 0.40, 0.80), row("b", 0.10, 0.20)];
        let cap = triggered(&[("b", -10.0)]);
        let lex: HashMap<String, f64> = [("b".to_string(), 1.0)].into();
        apply_selective_match(
            &mut scored,
            &cap,
            &lex,
            SelectiveMode::Floor,
            1.30,
            |_| true,
            |rel, _| 0.5 * rel,
        );
        // rel = 0.2 + 1.0 * (1.30 * 0.80 - 0.2) = 1.04; composite 0.52.
        assert!((scored[1].score - 0.52).abs() < 1e-12);
        assert_eq!(scored[0].score, 0.40);
    }

    #[test]
    fn floor_never_lowers_a_score() {
        let mut scored = vec![row("a", 0.40, 0.80), row("b", 0.35, 0.20)];
        let cap = triggered(&[("b", -10.0)]);
        let lex: HashMap<String, f64> = [("b".to_string(), 0.1)].into();
        apply_selective_match(
            &mut scored,
            &cap,
            &lex,
            SelectiveMode::Floor,
            1.30,
            |_| true,
            |_, _| 0.01,
        );
        assert_eq!(scored[1].score, 0.35);
        assert!(!is_tagged(&scored[1]), "an unraised row is not tagged");
    }
}
