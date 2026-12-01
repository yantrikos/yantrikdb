//! Opt-in rerank stage for recall.
//!
//! # Why
//!
//! Measured 2026-11-30 on a 10.7k-record production clone (50 hand-labeled
//! probes plus an independent 50-probe holdout): the gold record was usually
//! in the engine's top 100 but not its top 5. Ranking, not recall, was the
//! bottleneck, and no tuning knob moved it (keyword boost, policy budget,
//! freshness weight, gate, entity expansion: all neutral or worse). A
//! cross-encoder reading the query and each candidate together, over the
//! engine's own top 50, lifted why/when probes 8/15 -> 12/15 and the
//! 300-probe exact-wording census MRR@10 0.958 -> 0.998.
//!
//! # Shape
//!
//! 1. The normal pipeline runs unchanged, with `top_k = pool`, inside its
//!    own seqlock loop, with NO side effects and no stamps. Every filter,
//!    status rule, pack merge and lane still decides eligibility, so the
//!    reranker can only reorder records recall would have admitted.
//! 2. The reranker scores the first [`RERANK_MAX_SCORED`] rows of that pool
//!    with no engine lock held. Its scores (read as logits) decide the
//!    order: `sigmoid(score)`, times the pack trust-tier multiplier for pack
//!    rows, so mounted packs keep ranking below the user's own records at
//!    equal relevance. Rows past the scored window keep engine order after
//!    it. A near-duplicate guard keeps copies from filling `top_k`.
//! 3. The caller's presentation order (`order=`) applies to the final
//!    `top_k`; the read's side effects (impressions, reinforcement, demand)
//!    commit on exactly the records returned, never the pool; then conflict
//!    and trust stamps are applied, as plain recall does, after
//!    reinforcement.
//!
//! A reranker that errors, panics, or returns the wrong number of scores or
//! a non-finite one never fails the recall: the result is then exactly what
//! plain [`YantrikDB::recall`] returns for the same arguments (the pipeline
//! runs again at the caller's `top_k`, because several stages — keyword
//! reserve, lane quotas, the graph cap, MMR — depend on `top_k`), and the
//! fallback is reported in the [`RerankReport`] and on each result's
//! `why_retrieved`.
//!
//! # Consistency
//!
//! The read linearizes when the candidate pool is built: the pool passes
//! the same correction-epoch check as plain recall. A correction or forget
//! that commits while the reranker is scoring is not reflected in this
//! result (the next recall sees it); the reinforcement and impression for
//! such a row still land, as they would for a plain recall that returned a
//! moment earlier.
//!
//! `score` on each result stays the engine's composite score; the
//! reranker's score is reported separately in [`RerankReport::hits`].
//! `retrieval_limits` describes the candidate-pool run (its `requested_top_k`
//! is the pool), since that is the search that ran.

use std::sync::Arc;
use std::time::Instant;

use crate::error::{Result, YantrikDbError};
use crate::types::*;

use super::pack::PackTrust;
use super::recall::RecallOrder;
use super::recall::{apply_first_mention_order, apply_presentation_order, parse_recall_order};
use super::YantrikDB;

/// The most candidates one recall sends to the reranker. Bounds the cost of
/// a large `top_k`: rows past it keep the engine's order after the scored
/// ones.
pub const RERANK_MAX_SCORED: usize = 200;

/// Records at least this cosine-similar to one already selected are
/// skipped: the same guard MMR applies to near-exact duplicates.
const NEAR_DUPLICATE_COSINE: f64 = 0.98;

/// The pack trust-tier multiplier for a row; 1.0 for the host's own rows.
/// An unknown tier word gets the lowest tier, never a free pass.
fn trust_tier(row: &RecallResult) -> f64 {
    row.pack.as_ref().map_or(1.0, |pack| {
        PackTrust::from_word(&pack.trust)
            .unwrap_or(PackTrust::Unverified)
            .tier_multiplier()
    })
}

/// Ranking key for one candidate: `sigmoid(score)` times the trust tier.
/// Monotone in the score for host rows, so their order is exactly the
/// reranker's.
fn rerank_key(score: f32, row: &RecallResult) -> f64 {
    let p = 1.0 / (1.0 + (-(score as f64)).exp());
    p * trust_tier(row)
}

/// Indices `0..scores.len()` into `rows`, best first. Ties keep the
/// engine's order (stable sort).
fn rank_scored(scores: &[f32], rows: &[RecallResult]) -> Vec<usize> {
    let keys: Vec<f64> = scores
        .iter()
        .zip(rows)
        .map(|(&s, row)| rerank_key(s, row))
        .collect();
    let mut idx: Vec<usize> = (0..keys.len()).collect();
    idx.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]));
    idx
}

/// The head of `text`, at most `max_chars` characters, cut on a char
/// boundary.
fn head_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte, _)) => &text[..byte],
        None => text,
    }
}

/// Run the reranker and validate what it returned. `Err` carries the
/// fallback reason; the recall itself never fails here.
fn score_pool(
    reranker: &dyn Reranker,
    query: &str,
    docs: &[&str],
) -> std::result::Result<Vec<f32>, String> {
    let outcome =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| reranker.score(query, docs)));
    let scores = match outcome {
        Err(_) => return Err("reranker panicked".to_string()),
        Ok(Err(e)) => return Err(format!("reranker error: {e}")),
        Ok(Ok(scores)) => scores,
    };
    if scores.len() != docs.len() {
        return Err(format!(
            "reranker returned {} scores for {} documents",
            scores.len(),
            docs.len()
        ));
    }
    if let Some(i) = scores.iter().position(|s| !s.is_finite()) {
        return Err(format!("reranker returned a non-finite score at index {i}"));
    }
    Ok(scores)
}

/// The reranker's name and fingerprint, guarded like `score`: a host
/// reranker that panics here must not fail the recall either.
fn identity(reranker: &dyn Reranker) -> (String, Option<String>) {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (reranker.name(), reranker.fingerprint())
    }))
    .unwrap_or_else(|_| ("reranker".to_string(), None))
}

impl YantrikDB {
    /// Attach (or with `None`, detach) the reranker used by
    /// [`Self::recall_reranked`] when the call does not pass its own.
    pub fn set_reranker(&self, reranker: Option<Arc<dyn Reranker>>) {
        *self.reranker.write() = reranker;
    }

    /// Whether a reranker is attached.
    pub fn has_reranker(&self) -> bool {
        self.reranker.read().is_some()
    }

    /// [`Self::recall`] with the rerank stage (see the module docs).
    ///
    /// `reranker` overrides the attached one for this call; with neither,
    /// the call is an `InvalidInput` error rather than a silent plain
    /// recall. `query_text` is required: a reranker reads text.
    #[allow(clippy::too_many_arguments)]
    #[tracing::instrument(skip(self, query_embedding, reranker), fields(top_k, namespace))]
    pub fn recall_reranked(
        &self,
        query_embedding: &[f32],
        top_k: usize,
        time_window: Option<(f64, f64)>,
        memory_type: Option<&str>,
        include_consolidated: bool,
        expand_entities: bool,
        query_text: &str,
        skip_reinforce: bool,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
        certainty_min: Option<f64>,
        order: Option<&str>,
        include_superseded: bool,
        event_after: Option<f64>,
        event_before: Option<f64>,
        reranker: Option<&dyn Reranker>,
    ) -> Result<(Vec<RecallResult>, RerankReport)> {
        self.recall_reranked_with_limits(
            query_embedding,
            top_k,
            time_window,
            memory_type,
            include_consolidated,
            expand_entities,
            query_text,
            skip_reinforce,
            namespace,
            domain,
            source,
            certainty_min,
            order,
            include_superseded,
            event_after,
            event_before,
            reranker,
        )
        .map(|(results, _limits, report)| (results, report))
    }

    /// [`Self::recall_with_response`] with the rerank stage. The response's
    /// `rerank` field carries the [`RerankReport`].
    ///
    /// The envelope (confidence, retrieval summary, hints, coverage) is
    /// computed from the engine's scores of the returned records, read in
    /// score order, so it means what it means for plain recall; only
    /// `results` is in the reranker's order. A certainty reason says so.
    #[allow(clippy::too_many_arguments)]
    pub fn recall_with_response_reranked(
        &self,
        query_embedding: &[f32],
        top_k: usize,
        time_window: Option<(f64, f64)>,
        memory_type: Option<&str>,
        include_consolidated: bool,
        expand_entities: bool,
        query_text: &str,
        skip_reinforce: bool,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
        include_superseded: bool,
        reranker: Option<&dyn Reranker>,
    ) -> Result<RecallResponse> {
        let (results, limits, report) = self.recall_reranked_with_limits(
            query_embedding,
            top_k,
            time_window,
            memory_type,
            include_consolidated,
            expand_entities,
            query_text,
            skip_reinforce,
            namespace,
            domain,
            source,
            None,
            None,
            include_superseded,
            None,
            None,
            reranker,
        )?;
        let mut by_score = results.clone();
        by_score.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.rid.cmp(&b.rid)));
        let mut response = self.build_recall_response(
            by_score,
            limits,
            query_embedding,
            top_k,
            memory_type,
            include_consolidated,
            expand_entities,
            Some(query_text),
            namespace,
            domain,
            source,
        )?;
        response.results = results;
        response.certainty_reasons.push(match &report.fallback {
            None => format!(
                "Reranked by {}: results are in the reranker's order; confidence and \
                 coverage come from the engine's scores for the same results",
                report.model
            ),
            Some(reason) => format!("Rerank fell back to plain recall: {reason}"),
        });
        response.rerank = Some(report);
        Ok(response)
    }

    #[allow(clippy::too_many_arguments)]
    fn recall_reranked_with_limits(
        &self,
        query_embedding: &[f32],
        top_k: usize,
        time_window: Option<(f64, f64)>,
        memory_type: Option<&str>,
        include_consolidated: bool,
        expand_entities: bool,
        query_text: &str,
        skip_reinforce: bool,
        namespace: Option<&str>,
        domain: Option<&str>,
        source: Option<&str>,
        certainty_min: Option<f64>,
        order: Option<&str>,
        include_superseded: bool,
        event_after: Option<f64>,
        event_before: Option<f64>,
        reranker: Option<&dyn Reranker>,
    ) -> Result<(Vec<RecallResult>, RetrievalLimits, RerankReport)> {
        // Validate before any work, as plain recall does.
        let recall_order = parse_recall_order(order)?;
        let attached: Arc<dyn Reranker>;
        let reranker: &dyn Reranker = match reranker {
            Some(r) => r,
            None => {
                attached = self.reranker.read().clone().ok_or_else(|| {
                    YantrikDbError::InvalidInput(
                        "rerank requested but no reranker is attached (set_reranker)".to_string(),
                    )
                })?;
                &*attached
            }
        };
        let (model, model_fingerprint) = identity(reranker);
        let tuning = crate::base::tuning::tuning();
        let pool = tuning.rerank_pool.max(top_k);
        let mut report = RerankReport {
            model,
            model_fingerprint,
            pool,
            ..RerankReport::default()
        };

        // Plain recall at the caller's top_k, with its own side effects and
        // stamps: the result of a fallback, and of top_k = 0.
        let plain = |mut report: RerankReport,
                     reason: Option<String>|
         -> Result<(Vec<RecallResult>, RetrievalLimits, RerankReport)> {
            let (mut results, limits) = self.recall_with_limits(
                query_embedding,
                top_k,
                time_window,
                memory_type,
                include_consolidated,
                expand_entities,
                Some(query_text),
                skip_reinforce,
                namespace,
                domain,
                source,
                certainty_min,
                order,
                include_superseded,
                event_after,
                event_before,
                true,
            )?;
            if let Some(reason) = &reason {
                for row in &mut results {
                    row.why_retrieved
                        .push(format!("rerank fallback, plain recall order: {reason}"));
                }
            }
            report.applied = false;
            report.fallback = reason;
            report.hits = results
                .iter()
                .enumerate()
                .map(|(i, r)| RerankHit {
                    rid: r.rid.clone(),
                    rerank_score: None,
                    pre_rerank_rank: i,
                })
                .collect();
            Ok((results, limits, report))
        };

        if top_k == 0 {
            return plain(report, None);
        }

        // Stage 1: the unchanged pipeline at top_k = pool, side-effect free
        // and unstamped. Its own seqlock loop validates the pool; `order`
        // is applied to the final top_k below, not to the pool.
        let started = Instant::now();
        let (candidates, limits) = self.recall_with_limits(
            query_embedding,
            pool,
            time_window,
            memory_type,
            include_consolidated,
            expand_entities,
            Some(query_text),
            true,
            namespace,
            domain,
            source,
            certainty_min,
            None,
            include_superseded,
            event_after,
            event_before,
            false,
        )?;
        report.pool_ms = started.elapsed().as_secs_f64() * 1000.0;

        // Stage 2: score the head of the pool with no engine lock held.
        let n_scored = candidates.len().min(RERANK_MAX_SCORED);
        let docs: Vec<&str> = candidates[..n_scored]
            .iter()
            .map(|r| head_chars(&r.text, tuning.rerank_doc_chars))
            .collect();
        let started = Instant::now();
        let scored = if docs.is_empty() {
            Ok(Vec::new())
        } else {
            score_pool(reranker, query_text, &docs)
        };
        report.ms = started.elapsed().as_secs_f64() * 1000.0;
        report.scored = docs.len();
        let scores = match scored {
            Ok(scores) => scores,
            Err(reason) => {
                tracing::warn!(%reason, "rerank fallback: plain recall");
                return plain(report, Some(reason));
            }
        };
        report.applied = !scores.is_empty();

        let mut ranked = rank_scored(&scores, &candidates);
        ranked.extend(n_scored..candidates.len());
        let chosen = self.select_distinct(&candidates, &ranked, top_k);

        let mut by_index: Vec<Option<RecallResult>> = candidates.into_iter().map(Some).collect();
        let mut results: Vec<RecallResult> = Vec::with_capacity(chosen.len());
        let mut placed: std::collections::HashMap<String, (Option<f64>, usize)> =
            std::collections::HashMap::with_capacity(chosen.len());
        for i in chosen {
            let Some(mut row) = by_index[i].take() else {
                continue;
            };
            let score = scores.get(i).map(|&s| s as f64);
            row.why_retrieved.push(match score {
                Some(s) => format!(
                    "reranked by {} (engine rank {}, rerank score {:.3})",
                    report.model,
                    i + 1,
                    s
                ),
                None => format!("beyond the rerank window (engine rank {})", i + 1),
            });
            placed.insert(row.rid.clone(), (score, i));
            results.push(row);
        }

        // The caller's presentation order, on the final top_k only.
        apply_presentation_order(&mut results, recall_order);
        if recall_order == RecallOrder::FirstMention {
            apply_first_mention_order(&mut results);
        }

        report.hits = results
            .iter()
            .map(|r| {
                let (rerank_score, pre_rerank_rank) = placed[r.rid.as_str()];
                RerankHit {
                    rid: r.rid.clone(),
                    rerank_score,
                    pre_rerank_rank,
                }
            })
            .collect();

        // Stage 3: the read's side effects, on exactly what is returned,
        // then the stamps, in plain recall's order.
        if !skip_reinforce {
            match self.load_learned_weights() {
                Ok(weights) => self.commit_recall_side_effects(
                    &results,
                    query_embedding,
                    namespace,
                    Some(query_text),
                    weights.generation,
                ),
                Err(e) => tracing::warn!(
                    error = %e,
                    "rerank: learned weights unreadable; impressions and reinforcement skipped"
                ),
            }
        }
        self.stamp_recall_results(&mut results)?;

        Ok((results, limits, report))
    }

    /// `top_k` indices from `ranked`, skipping near-duplicates of a row
    /// already chosen; skipped rows backfill, in rank order, when too few
    /// distinct rows remain. Like plain recall, nothing is skipped when
    /// the pool is no larger than `top_k`. Best-effort: when the stored
    /// embeddings cannot be read, the ranked order is used as is.
    fn select_distinct(
        &self,
        candidates: &[RecallResult],
        ranked: &[usize],
        top_k: usize,
    ) -> Vec<usize> {
        if candidates.len() <= top_k {
            return ranked.to_vec();
        }
        let rids: Vec<&str> = candidates.iter().map(|r| r.rid.as_str()).collect();
        let embeddings: std::collections::HashMap<String, Vec<f32>> = match self
            .fetch_embeddings_by_rids(&rids)
        {
            Ok(map) => map
                .into_iter()
                .map(|(rid, blob)| (rid, crate::serde_helpers::deserialize_f32(&blob)))
                .collect(),
            Err(e) => {
                tracing::warn!(error = %e, "rerank: embeddings unreadable; duplicate guard skipped");
                return ranked.iter().copied().take(top_k).collect();
            }
        };
        let emb = |i: usize| embeddings.get(candidates[i].rid.as_str());
        let mut chosen: Vec<usize> = Vec::with_capacity(top_k);
        let mut skipped: Vec<usize> = Vec::new();
        for &i in ranked {
            if chosen.len() >= top_k {
                break;
            }
            let duplicate = emb(i).is_some_and(|e| {
                chosen.iter().any(|&j| {
                    emb(j).is_some_and(|other| {
                        crate::consolidate::cosine_similarity(e, other) > NEAR_DUPLICATE_COSINE
                    })
                })
            });
            if duplicate {
                skipped.push(i);
            } else {
                chosen.push(i);
            }
        }
        let room = top_k.saturating_sub(chosen.len());
        chosen.extend(skipped.into_iter().take(room));
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(rid: &str, pack_trust: Option<&str>) -> RecallResult {
        let mut r: RecallResult = serde_json::from_value(serde_json::json!({
            "rid": rid, "memory_type": "semantic", "text": "", "created_at": 0.0,
            "importance": 0.5, "valence": 0.0, "score": 0.0,
            "scores": {
                "similarity": 0.0, "decay": 0.0, "recency": 0.0, "importance": 0.0,
                "graph_proximity": 0.0, "valence_multiplier": 1.0,
                "contributions": {"similarity": 0.0, "decay": 0.0, "recency": 0.0,
                                  "importance": 0.0, "graph_proximity": 0.0}
            },
            "why_retrieved": [], "metadata": {}, "namespace": "default",
            "certainty": 0.8, "domain": "general", "source": "user",
            "emotional_state": null
        }))
        .unwrap();
        r.pack = pack_trust.map(|t| PackProvenance {
            pack_id: "p@1".into(),
            name: "p".into(),
            version: "1".into(),
            trust: t.into(),
            content_digest: None,
        });
        r
    }

    #[test]
    fn pack_rows_rank_below_host_rows_at_equal_score() {
        // Through the ranking the stage uses, not just the key.
        for tier in ["signed", "unsigned", "unverified", "made-up"] {
            let rows = vec![row("pack", Some(tier)), row("host", None)];
            let order = rank_scored(&[2.0, 2.0], &rows);
            assert_eq!(order, vec![1, 0], "{tier}: the host row must lead");
        }
        // A clearly better pack row still wins.
        let rows = vec![row("pack", Some("signed")), row("host", None)];
        assert_eq!(rank_scored(&[6.0, -2.0], &rows), vec![0, 1]);
        // An unknown tier word gets the lowest multiplier.
        assert_eq!(
            rerank_key(2.0, &row("a", Some("made-up"))),
            rerank_key(2.0, &row("b", Some("unverified")))
        );
    }

    #[test]
    fn ranking_follows_the_scores_and_keeps_ties_stable() {
        let rows: Vec<RecallResult> = (0..4).map(|i| row(&i.to_string(), None)).collect();
        assert_eq!(rank_scored(&[0.0, 3.0, -1.0, 3.0], &rows), vec![1, 3, 0, 2]);
    }

    #[test]
    fn head_cuts_on_char_boundaries() {
        assert_eq!(head_chars("héllo", 2), "hé");
        assert_eq!(head_chars("héllo", 99), "héllo");
        assert_eq!(head_chars("", 3), "");
    }

    #[test]
    fn identity_survives_a_panicking_name() {
        struct Bad;
        impl Reranker for Bad {
            fn score(
                &self,
                _q: &str,
                d: &[&str],
            ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>>
            {
                Ok(vec![0.0; d.len()])
            }
            fn name(&self) -> String {
                panic!("no name")
            }
        }
        assert_eq!(identity(&Bad), ("reranker".to_string(), None));
    }
}
