//! Per-stage wall-clock timers for the ONE recall pipeline.
//!
//! # Why this exists
//!
//! Recall used to have a second, feature-gated copy of the whole pipeline
//! (`recall_profiled`) whose only job was to time it. A copy receives fixes
//! only when someone remembers: it shipped uncompilable once, and it lumped
//! the importance fallback and the FTS lanes into one number, which is the
//! exact split a 2026-12 profile needed and had to recover with a sampling
//! profiler. The timers now live in `recall_inner` itself, so what is timed
//! is what runs.
//!
//! # Cost
//!
//! One `Instant::now()` per stage boundary (about 20 of them, tens of
//! nanoseconds each) and an array of `u64`s on the stack. On success the
//! per-call numbers are added to since-boot totals with relaxed atomics.
//! Nothing allocates unless an explain report asks for the per-call map.
//!
//! # Semantics
//!
//! [`StageTimer::mark`] charges the time since the previous mark to the
//! named stage, so the stages tile the call with no gaps: their sum is the
//! call's wall time up to the last mark. A stage that is skipped (a lane
//! that did not run) is charged only the few nanoseconds between two marks.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// One stage of `recall_inner`, in pipeline order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum RecallStage {
    /// Argument checks, learned weights, the valid-time allow-set query.
    Setup,
    /// HNSW candidate generation.
    VectorSearch,
    /// Scoring the vector candidates from the in-memory cache.
    CacheScore,
    /// The importance fallback lane (Step 2.5).
    ImportanceFallback,
    /// The valid-time universe lane (Step 2.6).
    EventUniverse,
    /// The namespace lane (Step 2.65, #414).
    NamespaceLane,
    /// The FTS keyword lanes (Step 1.5, every phase).
    Fts,
    /// The claims lane (Step 1.6).
    Claims,
    /// The valence scan (Step 2.7).
    Valence,
    /// Lexical rescue (Step 2.9).
    LexicalRescue,
    /// Graph expansion (Step 3).
    Graph,
    /// Pack candidates (Step 3.45).
    Packs,
    /// The superseded check (Step 3.4).
    Superseded,
    /// Keyword reserve, lane agreement, lifecycle recheck, sort, quotas.
    Rank,
    /// The explain snapshot (only when explain is on).
    Explain,
    /// Novelty or MMR selection, including its embedding reads.
    Select,
    /// Text and metadata hydration of the final rows.
    Hydrate,
    /// Snippet spans.
    Snippets,
    /// Impression ledger, reinforcement, demand (skipped with
    /// `skip_reinforce`).
    SideEffects,
    /// Conflict and trust stamps.
    Stamp,
}

impl RecallStage {
    pub(crate) const COUNT: usize = RecallStage::Stamp as usize + 1;

    pub(crate) const ALL: [RecallStage; Self::COUNT] = [
        RecallStage::Setup,
        RecallStage::VectorSearch,
        RecallStage::CacheScore,
        RecallStage::ImportanceFallback,
        RecallStage::EventUniverse,
        RecallStage::NamespaceLane,
        RecallStage::Fts,
        RecallStage::Claims,
        RecallStage::Valence,
        RecallStage::LexicalRescue,
        RecallStage::Graph,
        RecallStage::Packs,
        RecallStage::Superseded,
        RecallStage::Rank,
        RecallStage::Explain,
        RecallStage::Select,
        RecallStage::Hydrate,
        RecallStage::Snippets,
        RecallStage::SideEffects,
        RecallStage::Stamp,
    ];

    /// Stable key used in explain and stats output.
    pub(crate) fn key(self) -> &'static str {
        match self {
            RecallStage::Setup => "setup",
            RecallStage::VectorSearch => "vector_search",
            RecallStage::CacheScore => "cache_score",
            RecallStage::ImportanceFallback => "importance_fallback",
            RecallStage::EventUniverse => "event_universe",
            RecallStage::NamespaceLane => "namespace_lane",
            RecallStage::Fts => "fts",
            RecallStage::Claims => "claims",
            RecallStage::Valence => "valence",
            RecallStage::LexicalRescue => "lexical_rescue",
            RecallStage::Graph => "graph",
            RecallStage::Packs => "packs",
            RecallStage::Superseded => "superseded",
            RecallStage::Rank => "rank",
            RecallStage::Explain => "explain",
            RecallStage::Select => "select",
            RecallStage::Hydrate => "hydrate",
            RecallStage::Snippets => "snippets",
            RecallStage::SideEffects => "side_effects",
            RecallStage::Stamp => "stamp",
        }
    }
}

/// Per-call stage timer. Lives on the stack of one `recall_inner` attempt.
pub(crate) struct StageTimer {
    last: Instant,
    ns: [u64; RecallStage::COUNT],
}

impl StageTimer {
    pub(crate) fn start() -> Self {
        Self {
            last: Instant::now(),
            ns: [0; RecallStage::COUNT],
        }
    }

    /// Charge the time since the previous mark to `stage`.
    #[inline]
    pub(crate) fn mark(&mut self, stage: RecallStage) {
        let now = Instant::now();
        let d = now.saturating_duration_since(self.last);
        self.ns[stage as usize] =
            self.ns[stage as usize].saturating_add(d.as_nanos().min(u64::MAX as u128) as u64);
        self.last = now;
    }

    /// Per-stage milliseconds plus `total`, for an explain report.
    pub(crate) fn to_ms_map(&self) -> std::collections::BTreeMap<String, f64> {
        let mut out = std::collections::BTreeMap::new();
        let mut total = 0u64;
        for stage in RecallStage::ALL {
            let ns = self.ns[stage as usize];
            total = total.saturating_add(ns);
            out.insert(stage.key().to_string(), ns as f64 / 1e6);
        }
        out.insert("total".to_string(), total as f64 / 1e6);
        out
    }
}

/// Since-boot totals across successful recalls (discarded seqlock
/// attempts are not counted).
pub(crate) struct RecallStageTotals {
    calls: AtomicU64,
    ns: [AtomicU64; RecallStage::COUNT],
}

impl RecallStageTotals {
    pub(crate) fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            ns: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    pub(crate) fn add(&self, timer: &StageTimer) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        for (slot, ns) in self.ns.iter().zip(timer.ns.iter()) {
            if *ns != 0 {
                slot.fetch_add(*ns, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// Cumulative milliseconds per stage since the engine opened.
    pub(crate) fn ms_map(&self) -> std::collections::BTreeMap<String, f64> {
        RecallStage::ALL
            .iter()
            .map(|s| {
                (
                    s.key().to_string(),
                    self.ns[*s as usize].load(Ordering::Relaxed) as f64 / 1e6,
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_are_listed_once_in_order() {
        for (i, s) in RecallStage::ALL.iter().enumerate() {
            assert_eq!(*s as usize, i, "{s:?} out of order");
        }
        let keys: std::collections::HashSet<_> = RecallStage::ALL.iter().map(|s| s.key()).collect();
        assert_eq!(keys.len(), RecallStage::COUNT);
    }

    #[test]
    fn marks_tile_the_call_and_totals_accumulate() {
        let mut t = StageTimer::start();
        std::thread::sleep(std::time::Duration::from_millis(2));
        t.mark(RecallStage::VectorSearch);
        t.mark(RecallStage::Fts);
        let m = t.to_ms_map();
        assert!(m["vector_search"] >= 1.0, "{m:?}");
        let sum: f64 = RecallStage::ALL.iter().map(|s| m[s.key()]).sum();
        assert!((sum - m["total"]).abs() < 1e-9);

        let totals = RecallStageTotals::new();
        totals.add(&t);
        totals.add(&t);
        assert_eq!(totals.calls(), 2);
        assert!(totals.ms_map()["vector_search"] >= 2.0);
    }
}
