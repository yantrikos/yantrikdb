//! BM25 lexical fusion — the keyword lane learns to tell a rare-term
//! exact match from common-term frame noise.
//!
//! The defect this fixes (reproduced from a production report,
//! tests/repros/exact_phrase_starvation.py): a record containing the
//! query phrase VERBATIM ranked nowhere in top-10 while 150
//! frame-shaped distractors filled the results. Three stacked causes,
//! all measured on the repro:
//!
//! 1. **Dilution** — mean-pooled static embedders push a long record's
//!    vector toward its dominant topic; cos(query, verbatim record)
//!    measured 0.057 at dim 64. The lexical lane is the only route in.
//! 2. **Flat boost** — the old boost `keyword_boost * (1 - sim)` paid
//!    every FTS candidate alike, so common-term noise ("failure",
//!    "class" in every frame record) got the same credit as an
//!    all-terms-including-rare match. FTS5 computes bm25() for every
//!    match and the engine discarded it.
//! 3. **Expired calibration** — KEYWORD_RESERVE_MIN_SIM = 0.25 was
//!    calibrated on 384-dim MiniLM cosines; at dim 64 the rescue lane
//!    refused sim 0.057–0.20, i.e. exactly the records it was built to
//!    rescue.
//!
//! The fusion: capture the raw bm25 rank FTS5 already computes,
//! normalize per query to a strength in (0, 1] (best match = 1), and
//! (a) scale the keyword boost by that strength — the query's best
//! lexical match keeps the old boost magnitude (whose +0.034 MRR
//! contribution on the production clone is the measured baseline to
//! preserve), noise pays its own discount; (b) admit reserve slots by
//! lexical strength OR cosine, so an exact match is rescuable at any
//! similarity; (c) let a top-tier lexical match bypass the FTS_MIN_SIM
//! cosine floor, which is itself a dim-calibrated constant.
//!
//! # Why the boost is additive, and why 0.31 (measured 2026-12-15)
//!
//! Real engine 0.30.0, MiniLM-384, the 9,545-record production snapshot of
//! 2026-12-09, plain recall with the MCP's arguments, 200 labelled
//! questions and 300 literal self-retrieval probes, by
//! `YANTRIKDB_KEYWORD_BOOST`:
//!
//! | weight | golds in top-50 pool | top-5 passes | MRR@10 | self hit@1 |
//! |---|---|---|---|---|
//! | 0    | 215 | 92  | 0.333 | 0.610 |
//! | 0.15 | 276 | 104 | 0.441 | 0.823 |
//! | 0.31 | 280 | 108 | 0.472 | 0.940 |
//! | 0.60 | 268 | 93  | 0.367 | 0.973 |
//!
//! The 2026-08-17 collapse (removing the boost) is not a weak-embedder
//! effect: it reproduces at 384 dimensions. The shipped 0.31 sits at the
//! label optimum of this curve. Above it, literal retrieval keeps improving
//! while natural questions fall, which is why the extra lexical weight for
//! literal queries belongs in a narrowly triggered rule (the selective-match
//! rule of DESIGN 2026-12-15) and
//! not a larger global weight.
//!
//! Everything here is called from `recall_inner`. It was split out while a
//! profiled copy of the pipeline existed (a formula patched in one copy and
//! not the other is a silent divergence); that copy is gone, replaced by
//! stage timers in the one pipeline (engine/stage_timer.rs).

use crate::base::types::RecallResult;
use std::collections::HashMap;

/// Reserve up to this many top_k slots for keyword-matched candidates
/// buried below the score cutoff.
pub(crate) const KEYWORD_RESERVE_SLOTS: usize = 3;

/// Cosine admission floor for a reserve slot. A 384-dim calibration —
/// kept as the OR-branch for high-dim installs where cosine is still
/// informative, but no longer the only door (see
/// [`KEYWORD_RESERVE_MIN_LEX`]).
pub(crate) const KEYWORD_RESERVE_MIN_SIM: f64 = 0.25;

/// Lexical admission floor for a reserve slot: at least half the
/// query's best bm25 strength. Dimension-independent — bm25 is
/// computed on the text, not the embedding.
pub(crate) const KEYWORD_RESERVE_MIN_LEX: f64 = 0.5;

/// A candidate at or above this lexical strength may enter the pool
/// even below the FTS_MIN_SIM cosine floor. Deliberately stricter than
/// [`KEYWORD_RESERVE_MIN_LEX`]: bypassing the noise floor entirely is
/// reserved for near-best lexical matches (the verbatim-phrase case),
/// not everything that clears reserve admission.
pub(crate) const LEX_STRONG: f64 = 0.75;

/// Per-query lexical strength from raw FTS5 bm25 ranks.
///
/// Input: `(rid, rank)` rows as FTS5 returns them — rank is NEGATIVE,
/// more negative = better match. Duplicates (a rid seen by both the
/// AND and OR pass, or by phase 1 and phase 2) keep their best rank.
///
/// Output: rid → strength in (0, 1], computed as `rank / best_rank`.
/// The query's best match gets exactly 1.0; a doc matching only the
/// common terms of a five-term query lands well below
/// [`KEYWORD_RESERVE_MIN_LEX`]. When bm25 does NOT discriminate (all
/// matches near-equal, e.g. a single-keyword query over uniform text)
/// every strength is ~1.0 and the lane behaves exactly as it did
/// before fusion — the discount only exists where the evidence does.
pub(crate) fn lexical_strengths(ranked: &[(String, f64)]) -> HashMap<String, f64> {
    let mut best: HashMap<String, f64> = HashMap::new();
    for (rid, rank) in ranked {
        best.entry(rid.clone())
            .and_modify(|r| *r = r.min(*rank))
            .or_insert(*rank);
    }
    if best.is_empty() {
        return best;
    }
    let top = best.values().fold(f64::INFINITY, |a, &r| a.min(r));
    if top >= -1e-9 {
        // Degenerate: no negative ranks (bm25 never returns this for a
        // real match). Treat everything as equally strong rather than
        // dividing by ~zero.
        for v in best.values_mut() {
            *v = 1.0;
        }
        return best;
    }
    for v in best.values_mut() {
        *v = (*v / top).clamp(0.0, 1.0);
    }
    best
}

/// Quantize a score for COMPARISON: ~1e-6 resolution, far below any
/// meaningful score difference and far above the cross-open float-
/// summation jitter (~1e-6 last-bit) measured on every build including
/// released. Fix (h): every ranking comparison in the recall path —
/// not just the reserve — must run on quantized scores with rid as the
/// total tiebreak, or the jitter picks the order (fifth determinism
/// source: the MMR pre-sort re-sorted raw floats AFTER the reserve's
/// deterministic order, and MMR's strict-> tie handling then depended
/// on that order).
pub(crate) fn quantize_score(s: f64) -> f64 {
    (s * 1e6).round()
}

/// THE ranking comparator: quantized score desc, rid asc. The only
/// comparator any recall-path selection is allowed to use — a raw
/// float sort anywhere downstream re-introduces jitter sensitivity
/// (the audit rule: any candidate stream feeding a truncation or tie
/// band carries a total order, applied BEFORE the truncation).
pub(crate) fn rank_cmp(a: &RecallResult, b: &RecallResult) -> std::cmp::Ordering {
    quantize_score(b.score)
        .total_cmp(&quantize_score(a.score))
        .then_with(|| a.rid.cmp(&b.rid))
}

/// The keyword-lane boost: the pre-fusion `keyword_boost * (1 - sim)`
/// scaled by lexical strength. `lex = 1.0` reproduces the old formula
/// bit-for-bit, so the measured +0.034 contribution of the lane's
/// genuine matches is preserved; weaker matches pay `lex` as a direct
/// discount.
///
/// The weight is resolved here, once, so the two call sites stay unchanged:
/// a non-negative `YANTRIKDB_KEYWORD_BOOST` override replaces the learned
/// weight for a sweep. The formula itself lives in
/// [`keyword_lane_boost_with`] and takes the weight as an argument — a
/// function that reads the process environment on every call cannot be
/// pinned by a unit test.
pub(crate) fn keyword_lane_boost(keyword_boost: f64, sim: f64, lex: f64) -> f64 {
    // A negative override defers to the learned weight, so the default path
    // is unchanged and the knob exists only to be swept.
    let t = crate::base::tuning::tuning();
    let kb = if t.keyword_boost_override >= 0.0 {
        t.keyword_boost_override
    } else {
        keyword_boost
    };
    keyword_lane_boost_with(kb, sim, lex)
}

/// The keyword-lane formula for an already-resolved weight.
///
/// Pure on purpose: no environment, no tuning singleton. The tests pin this
/// one, which is what makes them independent of how the host was configured.
pub(crate) fn keyword_lane_boost_with(kb: f64, sim: f64, lex: f64) -> f64 {
    kb * lex.clamp(0.0, 1.0) * (1.0 - sim).max(0.2)
}

/// Keyword slot reservation (step 3.5 of recall): sort by score, then
/// lift the best keyword-matched candidates stranded below the top_k
/// cutoff to just above it. Admission is lexical strength OR cosine;
/// candidates are ranked by strength first, cosine as tie-break —
/// an exact-phrase match with a diluted embedding beats a paraphrase
/// with a middling one for the rescue slots.
/// Returns what the overwrite added per reserved rid
/// (`(cutoff + epsilon) - score before`), because the reserve replaces
/// a score rather than boosting it and the explain snapshot (#430)
/// cannot recover the old value from the new one. Rows the reserve did
/// not touch are absent and mean exactly 0.0.
pub(crate) fn apply_keyword_reserve(
    scored: &mut [RecallResult],
    lex_by_rid: &HashMap<String, f64>,
    top_k: usize,
    collect: bool,
) -> HashMap<String, f64> {
    // Fix (g), 2026-08-06: sort AND band-edge membership run on
    // QUANTIZED scores. A benign ~1e-6 float-summation jitter exists
    // across engine opens on every build including released; it never
    // mattered until the reserve made a raw-float comparison at the
    // top_k boundary decide SET MEMBERSHIP — a last-bit flip moved the
    // cutoff, and every lifted score (cutoff+ε) moved as a block
    // (hermes k-widening probe: candidate generation measured clean at
    // top_k=50, instability confined to the band edge). Quantizing at
    // 1e-6 sits far below any meaningful score difference and far
    // above the jitter; rid breaks quantized ties totally.
    scored.sort_by(rank_cmp);
    let quant = quantize_score;

    let cutoff_idx = top_k.min(scored.len()).saturating_sub(1);
    let cutoff_score = scored.get(cutoff_idx).map(|r| r.score).unwrap_or(0.0);

    // #126: with a single returned slot the cutoff IS the best score, so
    // "lift the candidate to just above the cutoff" does not displace a
    // weaker member — it evicts the best match. Measured: `top_k=1` on two
    // records returned the similarity-0.0 record because it shared one query
    // term, while the similarity-1.0 record was dropped. The reserve exists to
    // trade a slot that would otherwise go to a weaker candidate; when there
    // is no weaker candidate to trade, it must do nothing.
    if cutoff_idx == 0 {
        return HashMap::new();
    }

    let mut kw_below: Vec<(usize, f64, f64)> = scored
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            r.why_retrieved
                .iter()
                .any(|w| w == "keyword_match" || w.starts_with("claims_match"))
                && quant(r.score) < quant(cutoff_score)
        })
        .map(|(i, r)| {
            // C4: a claims-lane candidate is EXACT evidence — it enters
            // the contest at full lexical strength regardless of any
            // term statistic (its embedding may be arbitrarily far). A
            // two-hop path (claim-chain traversal, 2026-09-05) is exact
            // but derived, and ranks just below a direct claim.
            let lex = crate::engine::claims_lane::claims_lex_strength(&r.why_retrieved)
                .unwrap_or_else(|| lex_by_rid.get(r.rid.as_str()).copied().unwrap_or(0.0));
            (i, lex, r.scores.similarity)
        })
        .filter(|(_, lex, sim)| *lex >= KEYWORD_RESERVE_MIN_LEX || *sim >= KEYWORD_RESERVE_MIN_SIM)
        .collect();
    // Fully deterministic order: lex desc, sim desc, rid as the total
    // tiebreak. Fix (e), 2026-08-06: without the rid tiebreak, equal
    // (lex, sim) candidates — every claims candidate is lex=1.0 — kept
    // whatever order upstream hash iteration produced, and the shared
    // +0.001 score below preserved it through the stable sort: same
    // bytes in, three different top-5s out (hermes determinism probe).
    {
        let snapshot: &[RecallResult] = scored;
        kw_below.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then(b.2.total_cmp(&a.2))
                .then_with(|| snapshot[a.0].rid.cmp(&snapshot[b.0].rid))
        });
    }

    // Distinct, descending epsilons — reserve rank becomes score rank,
    // so downstream sorting never faces a tie inside the band.
    let mut added: HashMap<String, f64> = HashMap::new();
    for (pos, (idx, _, _)) in kw_below.into_iter().take(KEYWORD_RESERVE_SLOTS).enumerate() {
        let before = scored[idx].score;
        scored[idx].score = cutoff_score + 0.001 * (KEYWORD_RESERVE_SLOTS - pos) as f64;
        if collect {
            added.insert(scored[idx].rid.clone(), scored[idx].score - before);
        }
        scored[idx]
            .why_retrieved
            .push("keyword_reserved".to_string());
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::types::{RecallResult, ScoreBreakdown, ScoreContributions};

    fn hit(rid: &str, score: f64, sim: f64, why: &[&str]) -> RecallResult {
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
            why_retrieved: why.iter().map(|s| s.to_string()).collect(),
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

    #[test]
    fn strengths_normalize_best_to_one_and_noise_below_reserve_floor() {
        // A five-term query: the verbatim record matches all terms
        // (bm25 -12.4), frame noise matches the two common ones (-2.1).
        let ranked = vec![
            ("verbatim".to_string(), -12.4),
            ("noise1".to_string(), -2.1),
            ("noise2".to_string(), -1.7),
        ];
        let lex = lexical_strengths(&ranked);
        assert_eq!(lex["verbatim"], 1.0);
        assert!(lex["noise1"] < KEYWORD_RESERVE_MIN_LEX);
        assert!(lex["noise2"] < lex["noise1"]);
    }

    #[test]
    fn strengths_keep_best_rank_across_duplicate_rows() {
        // Same rid from the AND pass (-9.0) and the OR pass (-9.0) and
        // an importance-phase row (-4.0 from a partial-group query):
        // the best rank wins, never the last-seen.
        let ranked = vec![
            ("a".to_string(), -4.0),
            ("a".to_string(), -9.0),
            ("b".to_string(), -9.0),
        ];
        let lex = lexical_strengths(&ranked);
        assert_eq!(lex["a"], 1.0);
        assert_eq!(lex["b"], 1.0);
    }

    #[test]
    fn uniform_ranks_reproduce_the_pre_fusion_lane() {
        // When bm25 does not discriminate, every strength is 1.0 and the lane
        // equals the old flat formula exactly. Pinned on the pure function:
        // `keyword_lane_boost` resolves a process-wide override first, so on a
        // host that exported the sweep knob this assertion failed for a reason
        // that had nothing to do with the formula (#348).
        let ranked = vec![("x".to_string(), -3.0), ("y".to_string(), -3.0)];
        let lex = lexical_strengths(&ranked);
        for rid in ["x", "y"] {
            let old = 0.31 * (1.0f64 - 0.4).max(0.2);
            assert_eq!(keyword_lane_boost_with(0.31, 0.4, lex[rid]), old);
        }
    }

    #[test]
    fn degenerate_non_negative_ranks_do_not_divide_by_zero() {
        let ranked = vec![("a".to_string(), 0.0), ("b".to_string(), 0.0)];
        let lex = lexical_strengths(&ranked);
        assert_eq!(lex["a"], 1.0);
        assert_eq!(lex["b"], 1.0);
        assert!(lexical_strengths(&[]).is_empty());
    }

    #[test]
    fn reserve_admits_diluted_exact_match_by_lexical_strength() {
        // The hermes case: verbatim-phrase record at sim 0.057 — the
        // old sim>=0.25 door refused it; the lexical door admits it.
        let mut scored = vec![
            hit("top1", 0.90, 0.60, &[]),
            hit("top2", 0.80, 0.55, &[]),
            hit("top3", 0.70, 0.50, &[]),
            hit("verbatim", 0.10, 0.057, &["keyword_match"]),
        ];
        let mut lex = HashMap::new();
        lex.insert("verbatim".to_string(), 1.0);
        apply_keyword_reserve(&mut scored, &lex, 3, true);
        let v = scored.iter().find(|r| r.rid == "verbatim").unwrap();
        assert!(
            v.why_retrieved.iter().any(|w| w == "keyword_reserved"),
            "lexical-top match must win a reserve slot at any cosine"
        );
        assert!(v.score > 0.70, "lifted just above the cutoff");
    }

    #[test]
    fn reserve_still_admits_by_cosine_and_refuses_weak_noise() {
        // A keyword match with decent cosine but no lexical entry
        // (grandfathered door) is admitted; a weak-both candidate is not.
        let mut scored = vec![
            hit("top1", 0.90, 0.60, &[]),
            hit("top2", 0.80, 0.55, &[]),
            hit("top3", 0.70, 0.50, &[]),
            hit("cosine_ok", 0.20, 0.30, &["keyword_match"]),
            hit("weak_noise", 0.15, 0.10, &["keyword_match"]),
        ];
        let mut lex = HashMap::new();
        lex.insert("cosine_ok".to_string(), 0.2);
        lex.insert("weak_noise".to_string(), 0.2);
        apply_keyword_reserve(&mut scored, &lex, 3, true);
        assert!(scored
            .iter()
            .find(|r| r.rid == "cosine_ok")
            .unwrap()
            .why_retrieved
            .iter()
            .any(|w| w == "keyword_reserved"));
        assert!(!scored
            .iter()
            .find(|r| r.rid == "weak_noise")
            .unwrap()
            .why_retrieved
            .iter()
            .any(|w| w == "keyword_reserved"));
    }

    #[test]
    fn a_single_slot_is_never_evicted_by_the_reserve() {
        // #126: with one returned slot the cutoff IS the best score, so a lift
        // to `cutoff + ε` evicts the best match instead of displacing a weaker
        // one. Nothing may be reserved when there is no weaker member to trade.
        let mut scored = vec![
            hit("best", 0.90, 0.99, &[]),
            hit("runner_up", 0.35, 0.0, &["keyword_match"]),
        ];
        let mut lex = HashMap::new();
        lex.insert("runner_up".to_string(), 1.0);
        apply_keyword_reserve(&mut scored, &lex, 1, true);

        assert!(
            !scored
                .iter()
                .any(|r| r.why_retrieved.iter().any(|w| w == "keyword_reserved")),
            "a single slot must not be traded away"
        );
        scored.sort_by(rank_cmp);
        assert_eq!(scored[0].rid, "best");
        assert_eq!(scored[0].score, 0.90, "the best score is untouched");
    }

    #[test]
    fn reserve_ranks_by_lexical_strength_before_cosine() {
        // Four admissible candidates, three slots: the lowest lexical
        // strength (cosine-door admit) loses the contest.
        let mut scored = vec![
            hit("top1", 0.90, 0.60, &[]),
            hit("top2", 0.85, 0.55, &[]),
            hit("top3", 0.80, 0.50, &[]),
            hit("lex_hi", 0.10, 0.05, &["keyword_match"]),
            hit("lex_mid", 0.10, 0.06, &["keyword_match"]),
            hit("lex_low_cos_hi", 0.10, 0.40, &["keyword_match"]),
            hit("lex_hi2", 0.10, 0.07, &["keyword_match"]),
        ];
        let mut lex = HashMap::new();
        lex.insert("lex_hi".to_string(), 1.0);
        lex.insert("lex_mid".to_string(), 0.8);
        lex.insert("lex_hi2".to_string(), 0.9);
        lex.insert("lex_low_cos_hi".to_string(), 0.1);
        apply_keyword_reserve(&mut scored, &lex, 3, true);
        let reserved: Vec<&str> = scored
            .iter()
            .filter(|r| r.why_retrieved.iter().any(|w| w == "keyword_reserved"))
            .map(|r| r.rid.as_str())
            .collect();
        assert_eq!(reserved.len(), KEYWORD_RESERVE_SLOTS);
        assert!(reserved.contains(&"lex_hi"));
        assert!(reserved.contains(&"lex_hi2"));
        assert!(reserved.contains(&"lex_mid"));
        assert!(!reserved.contains(&"lex_low_cos_hi"));
    }
}
