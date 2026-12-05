//! Autonomous Learning Flywheel — forms beliefs from observed correlations.
//!
//! The flywheel operates on pure statistical inference from the passive
//! event observer (CK-3.1). No explicit user feedback required.
//!
//! # Belief Formation Pipeline
//!
//! ```text
//! Observer events ──► Pattern detection ──► Belief candidates (0.3)
//!                                              │
//!                          ┌───────────────────┤
//!                          ▼                   ▼
//!                  Confirming obs.      Contradicting obs.
//!                  (confidence ↑)      (confidence ↓)
//!                          │                   │
//!                          ▼                   ▼
//!                  Established (0.7)    Pruned (<0.2)
//!                          │
//!                          ▼
//!                  Certain (0.9) — used in reasoning
//! ```
//!
//! # Belief Categories
//!
//! - **Temporal**: "User dismisses after 10pm" (from circadian histogram)
//! - **Preference**: "Prefers 30min reminder lead" (from accept/reject rates)
//! - **Behavioral**: "Opens music after terminal" (from app sequences)
//! - **Productivity**: "Reviews take longer on Fridays" (from duration patterns)
//! - **Need**: "Repeatedly searches for X" (from query repetition)
//! - **System**: "Tool X fails 40% of time" (from tool call outcomes)
//! - **Pattern**: a mining result carried by stored evidence rows
//!   (`pattern_evidence`), which is what makes this category revisable

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::observer::{
    CircadianHistogram, DerivedSignals, EventBuffer, EventKind, ObserverState, SystemEvent,
    SystemEventData,
};

// ══════════════════════════════════════════════════════════════════════════════
// § 1  Autonomous Belief Types
// ══════════════════════════════════════════════════════════════════════════════

/// Unique identifier for an autonomous belief.
pub type BeliefId = u64;

/// Category of autonomously formed belief.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BeliefCategory {
    /// Time-of-day pattern (e.g., "less responsive after 10pm").
    Temporal,
    /// User preference (e.g., "prefers nudge over alert").
    Preference,
    /// App usage correlation (e.g., "music after terminal").
    Behavioral,
    /// Duration/productivity pattern (e.g., "slower on Fridays").
    Productivity,
    /// Repeated unresolved need (e.g., "keeps searching for X").
    Need,
    /// System reliability pattern (e.g., "tool X fails often").
    System,
    /// Pattern discovered by the mining passes (entity bridge, temporal
    /// cluster, …) and carried by stored evidence rows.
    Pattern,
    /// Experience: a method, a failed approach or a refuted hypothesis that
    /// held across INDEPENDENT contexts.
    Experience,
}

impl BeliefCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Temporal => "temporal",
            Self::Preference => "preference",
            Self::Behavioral => "behavioral",
            Self::Productivity => "productivity",
            Self::Need => "need",
            Self::System => "system",
            Self::Pattern => "pattern",
            Self::Experience => "experience",
        }
    }
}

/// Confidence lifecycle stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BeliefStage {
    /// Just formed, very tentative (confidence 0.2–0.5).
    Hypothesis,
    /// Gaining evidence (confidence 0.5–0.7).
    Emerging,
    /// Enough evidence to be used in reasoning (confidence 0.7–0.9).
    Established,
    /// Very strong evidence, no longer needs confirmation (confidence 0.9+).
    Certain,
    /// Contradicted, pending removal (confidence <0.2).
    Dying,
}

/// An autonomously formed belief atom.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousBelief {
    /// Unique ID (hash-based, stable across re-derivation).
    pub id: BeliefId,
    /// Human-readable description of what was learned.
    pub description: String,
    /// Category of this belief.
    pub category: BeliefCategory,
    /// Current confidence [0.0, 1.0].
    pub confidence: f64,
    /// Current lifecycle stage (derived from confidence).
    pub stage: BeliefStage,
    /// Number of confirming observations.
    pub confirming_observations: u32,
    /// Number of contradicting observations.
    pub contradicting_observations: u32,
    /// Timestamp when first formed.
    pub formed_at: f64,
    /// Timestamp of last update.
    pub last_updated: f64,
    /// The dedup key — prevents duplicate beliefs about the same pattern.
    pub dedup_key: String,
    /// Quantitative evidence (category-specific).
    pub evidence: BeliefEvidence,
    /// The situation this belief applies to, derived mechanically from its
    /// evidence — never invented prose. `None` means "no situation can be
    /// named", and such a belief is not retrievable by situation.
    #[serde(default)]
    pub applies_when: Option<String>,
}

/// Category-specific evidence backing a belief.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BeliefEvidence {
    /// Temporal: hour-of-day distribution anomaly.
    Temporal {
        event_kind: EventKind,
        peak_hour: u8,
        quiet_hours: Vec<u8>,
        distribution_skew: f64,
        /// Observations behind the histogram — the only way to tell a second
        /// look at the same data from a genuinely larger sample.
        sample_size: u32,
    },
    /// Preference: accept/reject rate difference.
    Preference {
        preferred_value: String,
        accept_rate: f64,
        reject_rate: f64,
        sample_size: u32,
    },
    /// Behavioral: app sequence correlation.
    Behavioral {
        from_app: u16,
        to_app: u16,
        transition_count: u32,
        avg_gap_ms: f64,
    },
    /// Productivity: duration pattern.
    Productivity {
        app_id: u16,
        avg_duration_ms: f64,
        sample_size: u32,
    },
    /// Need: repeated query.
    Need { query_hash: u64, repeat_count: u32 },
    /// System: tool/LLM reliability.
    System {
        component: String,
        success_rate: f64,
        sample_size: u32,
    },
    /// Tool sequence: a workflow step observed often enough to be a habit.
    ToolSequence {
        from_tool: String,
        to_tool: String,
        transition_count: u32,
        avg_gap_ms: f64,
    },
    /// Experience: the same lesson observed in independent contexts.
    ///
    /// `diversity` is the number of distinct days the observation came from —
    /// the independence proxy. It, not `support`, is what confirms: repeating
    /// the same situation a hundred times is still one context.
    Experience {
        kind: String,
        context_key: String,
        /// Independent observations FOR this outcome kind.
        support: u32,
        /// Distinct (origin, day) pairs — the independence measure. Days alone
        /// would let one afternoon of reruns look like replication.
        independence: u32,
        /// Independent observations for the OPPOSITE kind in the same
        /// situation. This — not a shrinking sample — is what refutes.
        counter_evidence: u32,
        origins: u32,
        verified: bool,
    },
    /// Pattern: a mining result, with the belegstellen it actually carries.
    ///
    /// The other variants are scalars measured from the observer stream. This
    /// one is the only variant that can point back at stored evidence, which is
    /// what makes a pattern-backed belief revisable: `evidence_count` is
    /// compared on every pass, so growth confirms and shrinkage contradicts.
    Pattern {
        pattern_type: String,
        pattern_id: String,
        evidence_count: u32,
        strength: f64,
    },
}

impl AutonomousBelief {
    /// Create a new belief at hypothesis stage.
    pub fn new(
        description: String,
        category: BeliefCategory,
        dedup_key: String,
        evidence: BeliefEvidence,
        now: f64,
    ) -> Self {
        let id = compute_belief_id(&dedup_key);
        Self {
            id,
            description,
            category,
            confidence: 0.3,
            stage: BeliefStage::Hypothesis,
            confirming_observations: 1,
            contradicting_observations: 0,
            formed_at: now,
            last_updated: now,
            dedup_key,
            evidence,
            applies_when: None,
        }
    }

    /// Derive the application condition from the evidence itself.
    ///
    /// Only two kinds of evidence name a situation precisely enough to be
    /// retrieved later:
    ///   * Experience  — the context terms of the lesson
    ///   * System      — the tool whose reliability was observed
    /// Habits (tool sequences), temporal rhythms and bare frequencies get
    /// `None`: they describe what happens, not when something should be done.
    pub fn set_applies_when_from_evidence(&mut self) {
        self.applies_when = applies_when_for(&self.evidence);
    }

    /// Whether this belief may inform an action.
    ///
    /// A habit is an observation, not a recommendation: "after terminal comes
    /// read_file" must never turn into "use read_file". Only a verified
    /// experience or a measured tool failure names both a situation and a
    /// direction.
    pub fn is_actionable(&self) -> bool {
        matches!(
            self.evidence,
            BeliefEvidence::Experience { verified: true, .. } | BeliefEvidence::System { .. }
        )
    }

    /// Update confidence with a confirming observation.
    pub fn confirm(&mut self, now: f64) {
        self.confirming_observations += 1;
        // Bayesian-inspired: each confirmation moves confidence toward 1.0
        // with diminishing returns. Formula: c' = c + (1-c) * learning_rate
        let learning_rate = 0.05 / (1.0 + self.confirming_observations as f64 * 0.01);
        self.confidence = (self.confidence + (1.0 - self.confidence) * learning_rate).min(0.99);
        self.last_updated = now;
        self.update_stage();
    }

    /// Lose supporting evidence without being contradicted.
    ///
    /// Records can disappear, expire or be withdrawn; that makes the basis
    /// thinner, it does not make the statement false. Confidence decays, the
    /// contradicting counter stays untouched — a refutation needs evidence
    /// that points the other way, not the absence of evidence.
    pub fn weaken(&mut self, now: f64) {
        self.confidence = (self.confidence * 0.9).max(0.0);
        self.last_updated = now;
        self.update_stage();
    }

    /// Update confidence with a contradicting observation.
    pub fn contradict(&mut self, now: f64) {
        self.contradicting_observations += 1;
        // Each contradiction moves confidence toward 0.0
        let decay_rate = 0.08 / (1.0 + self.contradicting_observations as f64 * 0.01);
        self.confidence = (self.confidence - self.confidence * decay_rate).max(0.0);
        self.last_updated = now;
        self.update_stage();
    }

    /// Recalculate stage from current confidence.
    fn update_stage(&mut self) {
        self.stage = confidence_to_stage(self.confidence);
    }

    /// Start a belief at the confidence its evidence actually supports.
    ///
    /// `new()` starts every belief at 0.3 with one confirming observation —
    /// right for the observer detectors, wrong for a pattern whose evidence is
    /// already counted. The stage is recomputed so the value and the stage can
    /// never disagree.
    pub fn set_measured_confidence(&mut self, confidence: f64, now: f64) {
        self.confidence = confidence.clamp(0.0, 0.99);
        self.last_updated = now;
        self.update_stage();
    }

    /// Whether this belief is established enough for reasoning.
    pub fn is_established(&self) -> bool {
        matches!(self.stage, BeliefStage::Established | BeliefStage::Certain)
    }

    /// Whether this belief should be pruned.
    pub fn should_prune(&self) -> bool {
        self.confidence < 0.15
    }

    /// Total observations (confirming + contradicting).
    pub fn total_observations(&self) -> u32 {
        self.confirming_observations + self.contradicting_observations
    }

    /// Agreement ratio: confirming / total.
    pub fn agreement_ratio(&self) -> f64 {
        let total = self.total_observations();
        if total == 0 {
            return 0.5;
        }
        self.confirming_observations as f64 / total as f64
    }

    /// Age in seconds.
    pub fn age_secs(&self, now: f64) -> f64 {
        now - self.formed_at
    }
}

/// Map confidence to lifecycle stage.
fn confidence_to_stage(confidence: f64) -> BeliefStage {
    if confidence >= 0.9 {
        BeliefStage::Certain
    } else if confidence >= 0.7 {
        BeliefStage::Established
    } else if confidence >= 0.5 {
        BeliefStage::Emerging
    } else if confidence >= 0.2 {
        BeliefStage::Hypothesis
    } else {
        BeliefStage::Dying
    }
}

/// Compute a stable ID from a dedup key.
fn compute_belief_id(dedup_key: &str) -> BeliefId {
    // Use FNV-1a for fast, stable hashing
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in dedup_key.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

// ══════════════════════════════════════════════════════════════════════════════
// § 2  Belief Store (In-Memory)
// ══════════════════════════════════════════════════════════════════════════════

/// Persistent store of all autonomously formed beliefs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeliefStore {
    /// Beliefs indexed by dedup_key.
    beliefs: HashMap<String, AutonomousBelief>,
    /// Total beliefs ever formed (including pruned).
    pub total_formed: u64,
    /// Total beliefs pruned.
    pub total_pruned: u64,
    /// Total beliefs that reached established stage.
    pub total_established: u64,
}

impl BeliefStore {
    pub fn new() -> Self {
        Self {
            beliefs: HashMap::new(),
            total_formed: 0,
            total_pruned: 0,
            total_established: 0,
        }
    }

    /// Insert or update a belief.
    pub fn upsert(&mut self, belief: AutonomousBelief) {
        if !self.beliefs.contains_key(&belief.dedup_key) {
            self.total_formed += 1;
        }
        if belief.is_established() {
            self.total_established += 1;
        }
        self.beliefs.insert(belief.dedup_key.clone(), belief);
    }

    /// Find a belief by its dedup key.
    pub fn find(&self, dedup_key: &str) -> Option<&AutonomousBelief> {
        self.beliefs.get(dedup_key)
    }

    /// Find a belief mutably by its dedup key.
    pub fn find_mut(&mut self, dedup_key: &str) -> Option<&mut AutonomousBelief> {
        self.beliefs.get_mut(dedup_key)
    }

    /// Get all beliefs above a minimum confidence.
    pub fn beliefs_above(&self, min_confidence: f64) -> Vec<&AutonomousBelief> {
        self.beliefs
            .values()
            .filter(|b| b.confidence >= min_confidence)
            .collect()
    }

    /// Get all established beliefs (confidence >= 0.7).
    pub fn established(&self) -> Vec<&AutonomousBelief> {
        self.beliefs_above(0.7)
    }

    /// Get all belief candidates (hypothesis + emerging, not yet established).
    pub fn candidates(&self) -> Vec<&AutonomousBelief> {
        self.beliefs
            .values()
            .filter(|b| matches!(b.stage, BeliefStage::Hypothesis | BeliefStage::Emerging))
            .collect()
    }

    /// Get beliefs by category.
    pub fn by_category(&self, category: BeliefCategory) -> Vec<&AutonomousBelief> {
        self.beliefs
            .values()
            .filter(|b| b.category == category)
            .collect()
    }

    /// Prune dying beliefs. Returns count removed.
    pub fn prune(&mut self) -> usize {
        let before = self.beliefs.len();
        self.beliefs.retain(|_, b| !b.should_prune());
        let pruned = before - self.beliefs.len();
        self.total_pruned += pruned as u64;
        pruned
    }

    /// Total active beliefs.
    pub fn len(&self) -> usize {
        self.beliefs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.beliefs.is_empty()
    }

    /// Iterate over all beliefs.
    pub fn iter(&self) -> impl Iterator<Item = &AutonomousBelief> {
        self.beliefs.values()
    }
}

impl Default for BeliefStore {
    fn default() -> Self {
        Self::new()
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// § 3  Flywheel Configuration
// ══════════════════════════════════════════════════════════════════════════════

/// Configuration for the autonomous belief formation pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlywheelConfig {
    /// Minimum observations before a temporal pattern becomes a belief.
    pub min_temporal_observations: u32,
    /// Minimum distribution skew for temporal beliefs (z-score).
    pub min_temporal_skew: f64,
    /// Minimum observations for preference beliefs.
    pub min_preference_observations: u32,
    /// Minimum rate difference for preference beliefs.
    pub min_preference_rate_diff: f64,
    /// Minimum transition count for behavioral beliefs.
    pub min_behavioral_transitions: u32,
    /// Minimum P(target|source) before a tool transition counts as a habit.
    ///
    /// A raw count is not a workflow: 952 pairs repeat five times or more, but
    /// only 38 reach P >= 0.5. Without this the detector produced 589 beliefs
    /// of which most said nothing about what follows what.
    pub min_transition_probability: f64,
    /// Minimum repeat count for need detection.
    pub min_need_repeats: u32,
    /// Minimum observations for system reliability beliefs.
    pub min_system_observations: u32,
    /// Maximum active beliefs (prevents unbounded growth).
    pub max_beliefs: usize,
    /// Prune beliefs older than this (seconds) if not established.
    pub candidate_ttl_secs: f64,
    /// Minimum epistemic confidence a stored pattern needs to become a belief.
    pub min_pattern_confidence: f64,
    /// Minimum number of verified experience records for one context.
    pub min_experience_support: u32,
    /// Minimum number of distinct days an experience must be seen on.
    /// Below 2 the "insight" is one observation with a large n.
    pub min_experience_diversity: u32,
    /// Minimum number of belegstellen a pattern needs to become a belief.
    /// A pattern whose evidence was never written cannot support a belief.
    pub min_pattern_evidence: u32,
}

impl Default for FlywheelConfig {
    fn default() -> Self {
        Self {
            min_temporal_observations: 20,
            min_temporal_skew: 2.0,
            min_preference_observations: 10,
            min_preference_rate_diff: 0.2,
            min_behavioral_transitions: 5,
            min_transition_probability: 0.30,
            min_need_repeats: 3,
            min_system_observations: 10,
            max_beliefs: 500,
            candidate_ttl_secs: 7.0 * 86400.0, // 7 days
            min_experience_support: 3,
            min_experience_diversity: 2,
            min_pattern_confidence: 0.45,
            min_pattern_evidence: 3,
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// § 4  Belief Formation Pipeline (Pure Functions)
// ══════════════════════════════════════════════════════════════════════════════

/// Result of a belief formation run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormationResult {
    /// Newly created beliefs.
    pub new_beliefs: Vec<AutonomousBelief>,
    /// Existing beliefs that were confirmed.
    pub confirmed: u32,
    /// Existing beliefs that were contradicted.
    pub contradicted: u32,
    /// Beliefs pruned for low confidence.
    pub pruned: u32,
    /// Beliefs pruned for expiry (old candidates).
    pub expired: u32,
}

/// Run the full belief formation pipeline.
///
/// Analyzes the event buffer and observer state to detect patterns,
/// then creates or updates beliefs in the store.
pub fn form_beliefs(
    buffer: &EventBuffer,
    state: &ObserverState,
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
) -> FormationResult {
    let mut result = FormationResult {
        new_beliefs: Vec::new(),
        confirmed: 0,
        contradicted: 0,
        pruned: 0,
        expired: 0,
    };

    // Phase 1: Detect temporal patterns from circadian histogram
    detect_temporal_beliefs(&state.histogram, store, config, now, &mut result);

    // Phase 2: Detect preference patterns from suggestion outcomes
    detect_preference_beliefs(buffer, store, config, now, &mut result);

    // Phase 3: Detect behavioral patterns from app sequences
    detect_behavioral_beliefs(buffer, store, config, now, &mut result);

    // Phase 4: Detect need patterns from repeated queries
    detect_need_beliefs(buffer, store, config, now, &mut result);

    // Phase 5: Detect system reliability patterns
    detect_system_beliefs(state, store, config, now, &mut result);
    detect_tool_sequence_beliefs(state, store, config, now, &mut result);

    // Phase 6: Prune dying and expired beliefs
    result.pruned = store.prune() as u32;
    result.expired = expire_old_candidates(store, config, now) as u32;

    // Phase 7: Enforce max beliefs (evict lowest confidence)
    enforce_max_beliefs(store, config);
    refresh_applies_when(store);

    result
}

// ══════════════════════════════════════════════════════════════════════════════
// § 4b  Stored patterns → beliefs
// ══════════════════════════════════════════════════════════════════════════════

/// One stored pattern as the belief layer sees it.
///
/// The engine fills this from `patterns` (plus its evidence count); the
/// formation below stays a pure function like `form_beliefs`, so it can be
/// tested without a database.
#[derive(Debug, Clone)]
pub struct PatternObservation {
    pub pattern_id: String,
    pub pattern_type: String,
    pub dedup_key: String,
    pub description: String,
    /// Epistemic confidence of the pattern (already evidence-aware).
    pub confidence: f64,
    /// Statistical strength of its last observation.
    pub strength: f64,
    pub evidence_count: u32,
}

/// Form beliefs from stored patterns and revise them.
///
/// This is the missing link between mining and the flywheel: the observer
/// detectors read an event stream, patterns live in the corpus. Nothing here
/// invents evidence — a pattern below the evidence/confidence gate produces no
/// belief, an unchanged evidence count changes nothing, growth confirms and
/// shrinkage contradicts. A pattern that disappeared from the live set loses
/// its support instead of lingering as a fact.
pub fn form_beliefs_from_patterns(
    observations: &[PatternObservation],
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
) -> FormationResult {
    let mut result = FormationResult {
        new_beliefs: Vec::new(),
        confirmed: 0,
        contradicted: 0,
        pruned: 0,
        expired: 0,
    };

    let mut seen: HashSet<String> = HashSet::new();

    for obs in observations {
        if obs.evidence_count < config.min_pattern_evidence
            || obs.confidence < config.min_pattern_confidence
        {
            continue;
        }

        let key = format!("pattern:{}", obs.dedup_key);
        seen.insert(key.clone());

        let evidence = BeliefEvidence::Pattern {
            pattern_type: obs.pattern_type.clone(),
            pattern_id: obs.pattern_id.clone(),
            evidence_count: obs.evidence_count,
            strength: obs.strength,
        };

        match store.find_mut(&key) {
            Some(belief) => {
                let previous = match &belief.evidence {
                    BeliefEvidence::Pattern {
                        evidence_count: n, ..
                    } => *n,
                    _ => 0,
                };
                if obs.evidence_count > previous {
                    belief.evidence = evidence;
                    belief.confirm(now);
                    result.confirmed += 1;
                } else if obs.evidence_count < previous {
                    belief.evidence = evidence;
                    belief.contradict(now);
                    result.contradicted += 1;
                }
                // Equal counts: the same evidence seen again. Nothing moves.
            }
            None => {
                let mut belief = AutonomousBelief::new(
                    obs.description.clone(),
                    BeliefCategory::Pattern,
                    key.clone(),
                    evidence,
                    now,
                );
                belief.set_measured_confidence(obs.confidence, now);
                belief.set_applies_when_from_evidence();
                result.new_beliefs.push(belief.clone());
                store.upsert(belief);
            }
        }
    }

    // Revision: pattern-backed beliefs whose pattern is gone from the live set
    // (expired, contradicted to zero, deleted) lose their support.
    let vanished: Vec<String> = store
        .iter()
        .filter(|b| b.category == BeliefCategory::Pattern && !seen.contains(&b.dedup_key))
        .map(|b| b.dedup_key.clone())
        .collect();
    for key in vanished {
        if let Some(belief) = store.find_mut(&key) {
            belief.contradict(now);
            result.contradicted += 1;
        }
    }

    result.pruned = store.prune() as u32;
    result.expired = expire_old_candidates(store, config, now) as u32;
    enforce_max_beliefs(store, config);
    refresh_applies_when(store);

    result
}

// ══════════════════════════════════════════════════════════════════════════════
// § 4c  Experience → beliefs
// ══════════════════════════════════════════════════════════════════════════════

/// One captured experience as the belief layer sees it.
#[derive(Debug, Clone)]
pub struct ExperienceObservation {
    pub rid: String,
    /// "success" | "failure" | "refuted_hypothesis"
    pub kind: String,
    /// Normalised situation: the terms that make this experience applicable.
    pub context_key: String,
    /// Where the observation came from (`test_run`, `observation`, …).
    pub origin: String,
    /// Day bucket (epoch seconds / 86_400).
    pub day: i64,
    /// Only a verified outcome may become an insight.
    pub verified: bool,
    pub description: String,
}

/// Independent evidence: distinct (origin, day) pairs, not days alone.
///
/// Two runs on the same day from the same kind of verification are one
/// observation; a test run and an in-service observation on different days are
/// two. Days alone would let a single afternoon of reruns masquerade as
/// replication.
fn independence_key(obs: &ExperienceObservation) -> (String, i64) {
    (obs.origin.clone(), obs.day)
}

/// Turn experiences into beliefs — but only across INDEPENDENT evidence.
///
/// Three states are kept apart, because collapsing them is how a memory lies:
///   * **support** — independent observations for one outcome kind
///   * **counter-evidence** — independent observations for the OPPOSITE kind in
///     the same situation (a success where the belief says failure)
///   * **thin evidence** — records were removed; nothing was contradicted, the
///     basis simply got smaller. That lowers confidence; it is not a refutation.
pub fn form_beliefs_from_experience(
    observations: &[ExperienceObservation],
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
) -> FormationResult {
    let mut result = FormationResult {
        new_beliefs: Vec::new(),
        confirmed: 0,
        contradicted: 0,
        pruned: 0,
        expired: 0,
    };

    // context -> kind -> (record count, set of independent evidence keys)
    //
    // Two different numbers, kept apart on purpose: a hundred reruns in one
    // afternoon are a hundred observations (support) but ONE independent one.
    type KindStats = (usize, HashSet<(String, i64)>);
    let mut groups: HashMap<String, HashMap<String, KindStats>> = HashMap::new();
    let mut described: HashMap<String, String> = HashMap::new();
    for obs in observations {
        if !obs.verified {
            continue;
        }
        let entry = groups
            .entry(obs.context_key.clone())
            .or_default()
            .entry(obs.kind.clone())
            .or_default();
        entry.0 += 1;
        entry.1.insert(independence_key(obs));
        described
            .entry(obs.context_key.clone())
            .or_insert_with(|| obs.description.clone());
    }

    for (context_key, by_kind) in groups {
        // The dominant outcome kind carries the belief; the opposite kind is
        // counter-evidence, not noise to be averaged away.
        // Rank by INDEPENDENT evidence: that is what makes one outcome kind the
        // belief and the other counter-evidence, not the raw record count.
        let mut ranked: Vec<(String, usize, usize)> = by_kind
            .iter()
            .map(|(kind, (count, keys))| (kind.clone(), *count, keys.len()))
            .collect();
        ranked.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        let Some((kind, support, independence)) = ranked.first().cloned() else {
            continue;
        };
        let (counter_support, counter_independence) = ranked
            .iter()
            .filter(|(k, _, _)| *k != kind)
            .fold((0usize, 0usize), |acc, (_, s, i)| (acc.0 + s, acc.1 + i));
        if support < config.min_experience_support as usize
            || independence < config.min_experience_diversity as usize
        {
            continue;
        }

        let dedup_key = format!("experience:{context_key}");
        let description = described.get(&context_key).cloned().unwrap_or_default();
        let text = format!(
            "{when}: {description} ({kind}, {support} independent observations{extra})",
            when = applies_when_for(&BeliefEvidence::Experience {
                kind: kind.clone(),
                context_key: context_key.clone(),
                support: support as u32,
                independence: support as u32,
                counter_evidence: counter_independence as u32,
                origins: 0,
                verified: true,
            })
            .unwrap_or_else(|| context_key.clone()),
            extra = if counter_support > 0 {
                format!(", {counter_support} against")
            } else {
                String::new()
            }
        );

        let fresh_evidence = BeliefEvidence::Experience {
            kind: kind.clone(),
            context_key: context_key.clone(),
            support: support as u32,
            independence: independence as u32,
            counter_evidence: counter_independence as u32,
            origins: 0,
            verified: true,
        };

        match store.find_mut(&dedup_key) {
            Some(belief) => {
                let (old_support, old_ind, old_counter) = match &belief.evidence {
                    BeliefEvidence::Experience {
                        support,
                        independence,
                        counter_evidence,
                        ..
                    } => (*support, *independence, *counter_evidence),
                    _ => (0, 0, 0),
                };
                if (independence as u32) > old_ind || (counter_independence as u32) > old_counter {
                    // New independent evidence for either side. Counter-evidence
                    // is what may refute; support merely strengthens.
                    let next = belief.confidence;
                    belief.evidence = fresh_evidence;
                    if (counter_independence as u32) > old_counter {
                        belief.contradict(now);
                        result.contradicted += 1;
                    } else {
                        belief.confirm(now);
                        result.confirmed += 1;
                    }
                    debug_assert!(belief.confidence <= 0.99 && belief.confidence >= next.min(0.0));
                } else if (support as u32) < old_support
                    && (counter_independence as u32) == old_counter
                {
                    // Supporting records disappeared. That is a thinner basis,
                    // not a refutation: confidence falls, the contradicting
                    // counter stays untouched.
                    belief.evidence = fresh_evidence;
                    belief.weaken(now);
                }
                // Equal: re-observation. Nothing moves.
            }
            None => {
                if counter_independence >= independence {
                    continue; // contested from the start: no belief to form
                }
                let mut belief = AutonomousBelief::new(
                    text,
                    BeliefCategory::Experience,
                    dedup_key.clone(),
                    fresh_evidence,
                    now,
                );
                let support_term = 1.0 - (-(support as f64) / 5.0).exp();
                let independence_term = 1.0 - (-(independence as f64) / 2.0).exp();
                let counter_term = 1.0 / (1.0 + counter_independence as f64);
                let confidence = (support_term * independence_term * counter_term).clamp(0.0, 0.99);
                belief.set_measured_confidence(confidence, now);
                belief.set_applies_when_from_evidence();
                result.new_beliefs.push(belief.clone());
                store.upsert(belief);
            }
        }
    }

    result.pruned = store.prune() as u32;
    result.expired = expire_old_candidates(store, config, now) as u32;
    enforce_max_beliefs(store, config);
    refresh_applies_when(store);
    result
}

fn capitalise_kind(kind: &str) -> &'static str {
    match kind {
        "success" => "Method holds",
        "failure" => "Approach fails",
        "refuted_hypothesis" => "Hypothesis refuted",
        _ => "Experience",
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// § 5  Pattern Detectors
// ══════════════════════════════════════════════════════════════════════════════

/// Detect temporal patterns from the circadian histogram.
fn detect_temporal_beliefs(
    histogram: &CircadianHistogram,
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
    result: &mut FormationResult,
) {
    for &kind in &EventKind::ALL {
        let dist = histogram.distribution(kind);
        let total: u32 = dist.iter().sum();
        if total < config.min_temporal_observations {
            continue;
        }

        let mean = total as f64 / 24.0;
        if mean < 0.5 {
            continue;
        }

        // Compute standard deviation
        let variance: f64 = dist
            .iter()
            .map(|&c| {
                let diff = c as f64 - mean;
                diff * diff
            })
            .sum::<f64>()
            / 24.0;
        let std_dev = variance.sqrt();

        if std_dev < 0.1 {
            continue; // Uniform — no pattern
        }

        let skew = std_dev / mean;
        if skew < config.min_temporal_skew * 0.1 {
            continue;
        }

        // Find peak and quiet hours
        let peak_hour = dist
            .iter()
            .enumerate()
            .max_by_key(|(_, &c)| c)
            .map(|(h, _)| h as u8)
            .unwrap_or(0);
        let quiet_hours: Vec<u8> = dist
            .iter()
            .enumerate()
            .filter(|(_, &c)| (c as f64) < mean * 0.3)
            .map(|(h, _)| h as u8)
            .collect();

        let dedup_key = format!("temporal:{}:peak{}", kind.as_str(), peak_hour);
        let description = format!(
            "{} peaks at hour {} ({}× avg)",
            kind.as_str(),
            peak_hour,
            format_ratio(dist[peak_hour as usize] as f64, mean),
        );

        upsert_or_confirm(
            store,
            &dedup_key,
            || {
                AutonomousBelief::new(
                    description.clone(),
                    BeliefCategory::Temporal,
                    dedup_key.clone(),
                    BeliefEvidence::Temporal {
                        event_kind: kind,
                        peak_hour,
                        quiet_hours,
                        distribution_skew: skew,
                        sample_size: total,
                    },
                    now,
                )
            },
            now,
            result,
        );
    }
}

/// Detect recurring tool→tool transitions as behavioural beliefs.
///
/// Reads the cumulative counters, not the buffer: a workflow habit is a
/// property of everything I did, and the ring window only holds the tail.
fn detect_tool_sequence_beliefs(
    state: &ObserverState,
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
    result: &mut FormationResult,
) {
    for (key, (count, total_gap)) in &state.tool_transitions {
        if *count < config.min_behavioral_transitions as u64 {
            continue;
        }
        let Some((from_tool, to_tool)) = key.split_once("->") else {
            continue;
        };
        // Self-loops dominate the raw counts (terminal→terminal: 153,713) and
        // say nothing about workflow — they are repeated calls of the same
        // tool, often a parallel batch.
        if from_tool == to_tool {
            continue;
        }
        // Frequency is not characteristic: P(target | source) is.
        let source_total = state
            .tool_outcomes
            .get(from_tool)
            .map(|(_, total)| *total)
            .unwrap_or(0);
        if source_total == 0 {
            continue;
        }
        let probability = *count as f64 / source_total as f64;
        if probability < config.min_transition_probability {
            continue;
        }
        let avg_gap_ms = *total_gap as f64 / *count as f64;
        let dedup_key = format!("behavioral:tool_seq:{from_tool}->{to_tool}");
        let description = format!(
            "After '{from_tool}' comes '{to_tool}' ({count} times, P={probability:.2}, avg {:.1}s)",
            avg_gap_ms / 1000.0
        );

        upsert_or_confirm(
            store,
            &dedup_key,
            || {
                AutonomousBelief::new(
                    description.clone(),
                    BeliefCategory::Behavioral,
                    dedup_key.clone(),
                    BeliefEvidence::ToolSequence {
                        from_tool: from_tool.to_string(),
                        to_tool: to_tool.to_string(),
                        transition_count: *count as u32,
                        avg_gap_ms,
                    },
                    now,
                )
            },
            now,
            result,
        );
    }
}

/// Detect preference patterns from suggestion accept/reject rates.
fn detect_preference_beliefs(
    buffer: &EventBuffer,
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
    result: &mut FormationResult,
) {
    // Count accept/reject per action_kind
    let mut accept_counts: HashMap<String, u32> = HashMap::new();
    let mut reject_counts: HashMap<String, u32> = HashMap::new();

    for event in buffer.iter() {
        match &event.data {
            SystemEventData::SuggestionAccepted { action_kind, .. } => {
                *accept_counts.entry(action_kind.clone()).or_insert(0) += 1;
            }
            SystemEventData::SuggestionRejected { action_kind, .. } => {
                *reject_counts.entry(action_kind.clone()).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    // Find action kinds with strong preference signal
    let all_kinds: Vec<String> = accept_counts
        .keys()
        .chain(reject_counts.keys())
        .cloned()
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();

    for kind in all_kinds {
        let accepted = *accept_counts.get(&kind).unwrap_or(&0);
        let rejected = *reject_counts.get(&kind).unwrap_or(&0);
        let total = accepted + rejected;

        if total < config.min_preference_observations {
            continue;
        }

        let accept_rate = accepted as f64 / total as f64;
        let reject_rate = rejected as f64 / total as f64;

        // Strong preference: accept rate > 0.7 or < 0.3
        if (accept_rate - 0.5).abs() < config.min_preference_rate_diff {
            continue;
        }

        let (description, preferred) = if accept_rate > 0.5 {
            (
                format!(
                    "User accepts '{}' suggestions {:.0}% of time",
                    kind,
                    accept_rate * 100.0
                ),
                kind.clone(),
            )
        } else {
            (
                format!(
                    "User rejects '{}' suggestions {:.0}% of time",
                    kind,
                    reject_rate * 100.0
                ),
                kind.clone(),
            )
        };

        let dedup_key = format!("preference:suggestion:{}", kind);

        upsert_or_confirm(
            store,
            &dedup_key,
            || {
                AutonomousBelief::new(
                    description.clone(),
                    BeliefCategory::Preference,
                    dedup_key.clone(),
                    BeliefEvidence::Preference {
                        preferred_value: preferred.clone(),
                        accept_rate,
                        reject_rate,
                        sample_size: total,
                    },
                    now,
                )
            },
            now,
            result,
        );
    }
}

/// Detect behavioral patterns from app transition sequences.
fn detect_behavioral_beliefs(
    buffer: &EventBuffer,
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
    result: &mut FormationResult,
) {
    // Count transitions: (from_app, to_app) → (count, total_gap_ms)
    let mut transitions: HashMap<(u16, u16), (u32, u64)> = HashMap::new();

    for event in buffer.iter() {
        if let SystemEventData::AppSequence {
            from_app,
            to_app,
            gap_ms,
        } = &event.data
        {
            let entry = transitions.entry((*from_app, *to_app)).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += gap_ms;
        }
    }

    for ((from_app, to_app), (count, total_gap)) in &transitions {
        if *count < config.min_behavioral_transitions {
            continue;
        }

        let avg_gap_ms = *total_gap as f64 / *count as f64;
        let dedup_key = format!("behavioral:app_seq:{}→{}", from_app, to_app);
        let description = format!(
            "After app {} user opens app {} ({} times, avg {:.1}s gap)",
            from_app,
            to_app,
            count,
            avg_gap_ms / 1000.0
        );

        upsert_or_confirm(
            store,
            &dedup_key,
            || {
                AutonomousBelief::new(
                    description.clone(),
                    BeliefCategory::Behavioral,
                    dedup_key.clone(),
                    BeliefEvidence::Behavioral {
                        from_app: *from_app,
                        to_app: *to_app,
                        transition_count: *count,
                        avg_gap_ms,
                    },
                    now,
                )
            },
            now,
            result,
        );
    }
}

/// Detect repeated queries (unresolved needs).
fn detect_need_beliefs(
    buffer: &EventBuffer,
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
    result: &mut FormationResult,
) {
    let mut query_counts: HashMap<u64, u32> = HashMap::new();

    for event in buffer.iter() {
        if let SystemEventData::QueryRepeated {
            query_hash, count, ..
        } = &event.data
        {
            *query_counts.entry(*query_hash).or_insert(0) += count;
        }
    }

    for (hash, count) in &query_counts {
        if *count < config.min_need_repeats {
            continue;
        }

        let dedup_key = format!("need:query:{:x}", hash);
        let description = format!(
            "Repeated query (hash {:x}) {} times — unresolved need",
            hash, count
        );

        upsert_or_confirm(
            store,
            &dedup_key,
            || {
                AutonomousBelief::new(
                    description.clone(),
                    BeliefCategory::Need,
                    dedup_key.clone(),
                    BeliefEvidence::Need {
                        query_hash: *hash,
                        repeat_count: *count,
                    },
                    now,
                )
            },
            now,
            result,
        );
    }
}

/// Detect system reliability patterns from tool call outcomes.
fn detect_system_beliefs(
    state: &ObserverState,
    store: &mut BeliefStore,
    config: &FlywheelConfig,
    now: f64,
    result: &mut FormationResult,
) {
    // Cumulative counts, NOT the ring buffer: with a 10k window and 394k
    // events the observed sample shrinks as old events are evicted, which a
    // confirmation-by-growth rule reads as contradiction (measured: `read_file`
    // was contradicted while its true evidence grew).
    let tool_stats: HashMap<String, (u64, u64)> = state.tool_outcomes.clone();

    for (tool, (success, total)) in &tool_stats {
        if *total < config.min_system_observations as u64 {
            continue;
        }

        let success_rate = *success as f64 / *total as f64;

        // Two findings, two keys. The old rule recorded ONLY failures
        // (`if success_rate > 0.5 { continue; }`), so the belief layer could say
        // what breaks but never what carries — the wrong half for "which method
        // works". The middle band is normal operation: no belief.
        let (dedup_key, description) = if success_rate < 0.5 {
            (
                format!("system:tool_reliability:{}", tool),
                format!(
                    "Tool '{}' fails often: {:.0}% success rate ({}/{})",
                    tool,
                    success_rate * 100.0,
                    success,
                    total
                ),
            )
        } else if success_rate >= 0.95 && *total >= 100u64 {
            // A 95% rate over a dozen calls is not a finding. 100 observations
            // is the point where "reliable" says something about the tool.
            (
                format!("system:tool_stability:{}", tool),
                format!(
                    "Tool '{}' works reliably: {:.1}% success over {} calls",
                    tool,
                    success_rate * 100.0,
                    total
                ),
            )
        } else {
            continue;
        };

        upsert_or_confirm(
            store,
            &dedup_key,
            || {
                AutonomousBelief::new(
                    description.clone(),
                    BeliefCategory::System,
                    dedup_key.clone(),
                    BeliefEvidence::System {
                        component: tool.clone(),
                        success_rate,
                        sample_size: *total as u32,
                    },
                    now,
                )
            },
            now,
            result,
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// § 6  Helper Functions
// ══════════════════════════════════════════════════════════════════════════════

/// Upsert or confirm an existing belief.
/// Situation text derived from evidence — mechanically, so it can be audited.
fn applies_when_for(evidence: &BeliefEvidence) -> Option<String> {
    match evidence {
        BeliefEvidence::Experience { context_key, .. } => {
            let terms: Vec<&str> = context_key.split('|').filter(|t| !t.is_empty()).collect();
            if terms.is_empty() {
                None
            } else {
                Some(format!("Wenn es um {} geht", terms.join(", ")))
            }
        }
        BeliefEvidence::System { component, .. } => Some(format!("Wenn ich '{component}' benutze")),
        // Habits and rhythms describe what happens, not when to act.
        BeliefEvidence::ToolSequence { .. }
        | BeliefEvidence::Temporal { .. }
        | BeliefEvidence::Preference { .. }
        | BeliefEvidence::Behavioral { .. }
        | BeliefEvidence::Productivity { .. }
        | BeliefEvidence::Need { .. }
        | BeliefEvidence::Pattern { .. } => None,
    }
}

/// Recompute every belief's application condition from its evidence.
///
/// One place, called after each formation pass, so the field can never drift
/// from the evidence it claims to describe.
fn refresh_applies_when(store: &mut BeliefStore) {
    for belief in store.beliefs.values_mut() {
        let derived = applies_when_for(&belief.evidence);
        belief.applies_when = derived;
    }
}

/// The observation count behind a belief's evidence.
///
/// Confirmation must be earned by *new* evidence. Without a comparable count
/// every formation pass called `confirm()` again and raised the confidence of
/// beliefs that had not seen a single new observation (measured on the
/// observer path: 2 beliefs confirmed by replaying the same buffer).
fn evidence_weight(evidence: &BeliefEvidence) -> u32 {
    match evidence {
        BeliefEvidence::Temporal { sample_size, .. } => *sample_size,
        BeliefEvidence::Preference { sample_size, .. } => *sample_size,
        BeliefEvidence::Behavioral {
            transition_count, ..
        } => *transition_count,
        BeliefEvidence::Productivity { sample_size, .. } => *sample_size,
        BeliefEvidence::Need { repeat_count, .. } => *repeat_count,
        BeliefEvidence::System { sample_size, .. } => *sample_size,
        BeliefEvidence::ToolSequence {
            transition_count, ..
        } => *transition_count,
        // Only diversity counts. Support growth inside the same context must
        // not confirm — that is the whole point of the separation.
        BeliefEvidence::Experience { independence, .. } => *independence,
        BeliefEvidence::Pattern { evidence_count, .. } => *evidence_count,
    }
}

fn upsert_or_confirm<F>(
    store: &mut BeliefStore,
    dedup_key: &str,
    create: F,
    now: f64,
    result: &mut FormationResult,
) where
    F: FnOnce() -> AutonomousBelief,
{
    if let Some(existing) = store.find_mut(dedup_key) {
        let fresh = create();
        let old_weight = evidence_weight(&existing.evidence);
        let new_weight = evidence_weight(&fresh.evidence);
        if new_weight > old_weight {
            existing.evidence = fresh.evidence;
            existing.confirm(now);
            result.confirmed += 1;
        } else if new_weight < old_weight {
            existing.evidence = fresh.evidence;
            existing.contradict(now);
            result.contradicted += 1;
        }
        // Same weight: the same observations seen again. Nothing moves — a
        // re-run over an unchanged buffer must not manufacture conviction.
    } else {
        let belief = create();
        result.new_beliefs.push(belief.clone());
        store.upsert(belief);
    }
}

/// Remove old candidates that never reached established stage.
fn expire_old_candidates(store: &mut BeliefStore, config: &FlywheelConfig, now: f64) -> usize {
    let before = store.len();
    store.beliefs.retain(|_, b| {
        if b.is_established() {
            return true; // Never expire established beliefs
        }
        b.age_secs(now) < config.candidate_ttl_secs
    });
    before - store.len()
}

/// Enforce maximum belief count by evicting lowest confidence.
fn enforce_max_beliefs(store: &mut BeliefStore, config: &FlywheelConfig) {
    if store.len() <= config.max_beliefs {
        return;
    }

    let mut entries: Vec<(String, f64)> = store
        .beliefs
        .iter()
        .map(|(k, b)| (k.clone(), b.confidence))
        .collect();
    entries.sort_by(|a, b| a.1.total_cmp(&b.1));

    let to_remove = store.len() - config.max_beliefs;
    for (key, _) in entries.into_iter().take(to_remove) {
        store.beliefs.remove(&key);
    }
}

/// Format a ratio for display (e.g., "2.5×").
fn format_ratio(value: f64, baseline: f64) -> String {
    if baseline <= 0.0 {
        return "∞".to_string();
    }
    format!("{:.1}", value / baseline)
}

// ══════════════════════════════════════════════════════════════════════════════
// § 7  Tests
// ══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observer::{
        EventBuffer, ObserverConfig, ObserverState, SystemEvent, SystemEventData,
    };

    fn ts(offset: f64) -> f64 {
        86400.0 * 100.0 + offset
    }

    // ── Belief Lifecycle ──

    #[test]
    fn test_belief_creation() {
        let belief = AutonomousBelief::new(
            "Test belief".to_string(),
            BeliefCategory::Temporal,
            "test:key".to_string(),
            BeliefEvidence::Temporal {
                event_kind: EventKind::AppOpened,
                peak_hour: 10,
                quiet_hours: vec![2, 3, 4],
                distribution_skew: 1.5,
                sample_size: 100,
            },
            ts(0.0),
        );

        assert_eq!(belief.confidence, 0.3);
        assert_eq!(belief.stage, BeliefStage::Hypothesis);
        assert!(!belief.is_established());
        assert!(!belief.should_prune());
    }

    #[test]
    fn test_belief_confirm_lifecycle() {
        let mut belief = AutonomousBelief::new(
            "Test".to_string(),
            BeliefCategory::Preference,
            "test".to_string(),
            BeliefEvidence::Preference {
                preferred_value: "nudge".to_string(),
                accept_rate: 0.8,
                reject_rate: 0.2,
                sample_size: 20,
            },
            ts(0.0),
        );

        // Confirm many times — confidence should rise
        for i in 1..=50 {
            belief.confirm(ts(i as f64));
        }

        assert!(
            belief.confidence > 0.7,
            "After 50 confirmations, confidence ({:.3}) should exceed 0.7",
            belief.confidence,
        );
        assert!(belief.is_established());
    }

    #[test]
    fn test_belief_contradict_lifecycle() {
        let mut belief = AutonomousBelief::new(
            "Test".to_string(),
            BeliefCategory::Behavioral,
            "test".to_string(),
            BeliefEvidence::Behavioral {
                from_app: 1,
                to_app: 2,
                transition_count: 5,
                avg_gap_ms: 3000.0,
            },
            ts(0.0),
        );

        // Contradict many times — confidence should drop
        for i in 1..=30 {
            belief.contradict(ts(i as f64));
        }

        assert!(
            belief.confidence < 0.2,
            "After 30 contradictions, confidence ({:.3}) should be below 0.2",
            belief.confidence,
        );
        assert!(belief.should_prune());
    }

    // ── Belief Store ──

    #[test]
    fn test_store_upsert_and_query() {
        let mut store = BeliefStore::new();

        let b1 = AutonomousBelief::new(
            "Belief A".to_string(),
            BeliefCategory::Temporal,
            "a".to_string(),
            BeliefEvidence::Temporal {
                event_kind: EventKind::AppOpened,
                peak_hour: 10,
                quiet_hours: vec![],
                distribution_skew: 1.0,
                sample_size: 100,
            },
            ts(0.0),
        );
        store.upsert(b1);
        assert_eq!(store.len(), 1);
        assert_eq!(store.total_formed, 1);

        let found = store.find("a").unwrap();
        assert_eq!(found.description, "Belief A");
    }

    #[test]
    fn test_store_established_filter() {
        let mut store = BeliefStore::new();

        let mut high = AutonomousBelief::new(
            "High".to_string(),
            BeliefCategory::Temporal,
            "high".to_string(),
            BeliefEvidence::Temporal {
                event_kind: EventKind::AppOpened,
                peak_hour: 10,
                quiet_hours: vec![],
                distribution_skew: 1.0,
                sample_size: 100,
            },
            ts(0.0),
        );
        // Boost to established
        for i in 0..50 {
            high.confirm(ts(i as f64));
        }
        store.upsert(high);

        let low = AutonomousBelief::new(
            "Low".to_string(),
            BeliefCategory::Temporal,
            "low".to_string(),
            BeliefEvidence::Temporal {
                event_kind: EventKind::AppClosed,
                peak_hour: 15,
                quiet_hours: vec![],
                distribution_skew: 0.5,
                sample_size: 100,
            },
            ts(0.0),
        );
        store.upsert(low);

        assert_eq!(store.established().len(), 1);
        assert_eq!(store.candidates().len(), 1);
    }

    #[test]
    fn test_store_prune() {
        let mut store = BeliefStore::new();

        let mut dying = AutonomousBelief::new(
            "Dying".to_string(),
            BeliefCategory::Need,
            "dying".to_string(),
            BeliefEvidence::Need {
                query_hash: 42,
                repeat_count: 3,
            },
            ts(0.0),
        );
        // Contradict until dying
        for i in 0..30 {
            dying.contradict(ts(i as f64));
        }
        store.upsert(dying);

        let pruned = store.prune();
        assert_eq!(pruned, 1);
        assert_eq!(store.len(), 0);
    }

    // ── Formation Pipeline ──

    #[test]
    fn test_temporal_belief_formation() {
        let mut store = BeliefStore::new();
        let config = FlywheelConfig {
            min_temporal_observations: 10,
            ..Default::default()
        };

        // Build a histogram with strong peak at hour 10
        let mut histogram = CircadianHistogram::new();
        for _ in 0..20 {
            histogram.record(EventKind::AppOpened, 10.0 * 3600.0); // 10am
        }
        for _ in 0..2 {
            histogram.record(EventKind::AppOpened, 15.0 * 3600.0); // 3pm (low)
        }

        let mut result = FormationResult {
            new_beliefs: Vec::new(),
            confirmed: 0,
            contradicted: 0,
            pruned: 0,
            expired: 0,
        };
        detect_temporal_beliefs(&histogram, &mut store, &config, ts(0.0), &mut result);

        assert!(
            !result.new_beliefs.is_empty(),
            "Should detect temporal peak at hour 10",
        );
        assert_eq!(result.new_beliefs[0].category, BeliefCategory::Temporal);
    }

    #[test]
    fn test_preference_belief_formation() {
        let mut store = BeliefStore::new();
        let config = FlywheelConfig {
            min_preference_observations: 5,
            ..Default::default()
        };

        let mut buffer = EventBuffer::new(100);
        // Strong acceptance for "nudge"
        for i in 0..8 {
            buffer.push(SystemEvent::new(
                ts(i as f64),
                SystemEventData::SuggestionAccepted {
                    suggestion_id: i,
                    action_kind: "nudge".to_string(),
                    latency_ms: 500,
                },
            ));
        }
        // Strong rejection for "nudge" — wait, let's keep it simple
        for i in 0..2 {
            buffer.push(SystemEvent::new(
                ts(10.0 + i as f64),
                SystemEventData::SuggestionRejected {
                    suggestion_id: 100 + i,
                    action_kind: "nudge".to_string(),
                },
            ));
        }

        let mut result = FormationResult {
            new_beliefs: Vec::new(),
            confirmed: 0,
            contradicted: 0,
            pruned: 0,
            expired: 0,
        };
        detect_preference_beliefs(&buffer, &mut store, &config, ts(20.0), &mut result);

        assert!(
            !result.new_beliefs.is_empty(),
            "Should detect preference for 'nudge' (80% accept)",
        );
    }

    #[test]
    fn test_behavioral_belief_formation() {
        let mut store = BeliefStore::new();
        let config = FlywheelConfig {
            min_behavioral_transitions: 3,
            ..Default::default()
        };

        let mut buffer = EventBuffer::new(100);
        // Repeated: terminal (14) → music (20) sequence
        for i in 0..5 {
            buffer.push(SystemEvent::new(
                ts(i as f64 * 10.0),
                SystemEventData::AppSequence {
                    from_app: 14,
                    to_app: 20,
                    gap_ms: 5000,
                },
            ));
        }

        let mut result = FormationResult {
            new_beliefs: Vec::new(),
            confirmed: 0,
            contradicted: 0,
            pruned: 0,
            expired: 0,
        };
        detect_behavioral_beliefs(&buffer, &mut store, &config, ts(100.0), &mut result);

        assert!(
            !result.new_beliefs.is_empty(),
            "Should detect terminal→music behavioral pattern",
        );
        assert_eq!(result.new_beliefs[0].category, BeliefCategory::Behavioral);
    }

    #[test]
    fn test_need_belief_formation() {
        let mut store = BeliefStore::new();
        let config = FlywheelConfig::default();

        let mut buffer = EventBuffer::new(100);
        for i in 0..5 {
            buffer.push(SystemEvent::new(
                ts(i as f64),
                SystemEventData::QueryRepeated {
                    query_hash: 0xDEAD,
                    count: 1,
                },
            ));
        }

        let mut result = FormationResult {
            new_beliefs: Vec::new(),
            confirmed: 0,
            contradicted: 0,
            pruned: 0,
            expired: 0,
        };
        detect_need_beliefs(&buffer, &mut store, &config, ts(10.0), &mut result);

        assert!(
            !result.new_beliefs.is_empty(),
            "Should detect repeated query as unresolved need",
        );
    }

    #[test]
    fn test_system_belief_formation() {
        let mut store = BeliefStore::new();
        let config = FlywheelConfig {
            min_system_observations: 5,
            ..Default::default()
        };

        // The detector now reads the cumulative counters, not the buffer: a
        // ring window shrinking must not look like lost evidence.
        let mut state = ObserverState::new();
        state.tool_outcomes.insert("flaky_api".to_string(), (2, 10));

        let mut result = FormationResult {
            new_beliefs: Vec::new(),
            confirmed: 0,
            contradicted: 0,
            pruned: 0,
            expired: 0,
        };
        detect_system_beliefs(&state, &mut store, &config, ts(20.0), &mut result);

        assert!(
            !result.new_beliefs.is_empty(),
            "Should detect unreliable tool 'flaky_api'",
        );
        assert_eq!(result.new_beliefs[0].category, BeliefCategory::System);
    }

    // ── Full Pipeline ──

    #[test]
    fn test_full_formation_pipeline() {
        let mut buffer = EventBuffer::new(1000);
        let mut state = ObserverState::new();
        let mut store = BeliefStore::new();
        let config = FlywheelConfig {
            min_temporal_observations: 5,
            min_preference_observations: 3,
            min_behavioral_transitions: 2,
            ..Default::default()
        };

        // Seed the histogram with temporal data
        for _ in 0..10 {
            state.histogram.record(EventKind::AppOpened, 9.0 * 3600.0);
        }

        // Seed buffer with preference data
        for i in 0..5 {
            buffer.push(SystemEvent::new(
                ts(i as f64),
                SystemEventData::SuggestionAccepted {
                    suggestion_id: i,
                    action_kind: "whisper".to_string(),
                    latency_ms: 300,
                },
            ));
        }

        // Seed buffer with behavioral data
        for i in 0..3 {
            buffer.push(SystemEvent::new(
                ts(10.0 + i as f64),
                SystemEventData::AppSequence {
                    from_app: 12,
                    to_app: 15,
                    gap_ms: 2000,
                },
            ));
        }

        let result = form_beliefs(&buffer, &state, &mut store, &config, ts(20.0));

        assert!(
            !result.new_beliefs.is_empty(),
            "Full pipeline should produce beliefs",
        );
        assert!(store.len() > 0);
    }

    #[test]
    fn test_confirm_existing_belief() {
        let mut buffer = EventBuffer::new(100);
        let state = ObserverState::new();
        let mut store = BeliefStore::new();
        let config = FlywheelConfig {
            min_behavioral_transitions: 2,
            ..Default::default()
        };

        // First run: create belief
        for i in 0..3 {
            buffer.push(SystemEvent::new(
                ts(i as f64),
                SystemEventData::AppSequence {
                    from_app: 1,
                    to_app: 2,
                    gap_ms: 1000,
                },
            ));
        }
        let r1 = form_beliefs(&buffer, &state, &mut store, &config, ts(10.0));
        assert_eq!(r1.new_beliefs.len(), 1);

        // Second run over the SAME buffer: must not confirm. Re-observing
        // unchanged data is not new evidence, and the old contract let a caller
        // raise confidence just by running formation again.
        let before = store.find("behavioral:app_seq:1→2").unwrap().confidence;
        let r2 = form_beliefs(&buffer, &state, &mut store, &config, ts(20.0));
        assert_eq!(r2.new_beliefs.len(), 0);
        assert_eq!(r2.confirmed, 0, "same transitions, no confirmation");
        let belief = store.find("behavioral:app_seq:1→2").unwrap();
        assert!((belief.confidence - before).abs() < 1e-12);

        // More transitions of the same kind: that IS a confirmation.
        for i in 3..8 {
            buffer.push(SystemEvent::new(
                ts(i as f64),
                SystemEventData::AppSequence {
                    from_app: 1,
                    to_app: 2,
                    gap_ms: 1000,
                },
            ));
        }
        let r3 = form_beliefs(&buffer, &state, &mut store, &config, ts(30.0));
        assert!(r3.confirmed > 0, "a larger sample confirms");
        assert!(store.find("behavioral:app_seq:1→2").unwrap().confidence > before);
    }

    #[test]
    fn test_expire_old_candidates() {
        let mut store = BeliefStore::new();
        let config = FlywheelConfig {
            candidate_ttl_secs: 100.0, // 100 seconds for testing
            ..Default::default()
        };

        let belief = AutonomousBelief::new(
            "Old".to_string(),
            BeliefCategory::Need,
            "old".to_string(),
            BeliefEvidence::Need {
                query_hash: 1,
                repeat_count: 3,
            },
            ts(0.0),
        );
        store.upsert(belief);

        let expired = expire_old_candidates(&mut store, &config, ts(200.0));
        assert_eq!(expired, 1);
        assert!(store.is_empty());
    }

    #[test]
    fn test_enforce_max_beliefs() {
        let mut store = BeliefStore::new();
        let config = FlywheelConfig {
            max_beliefs: 3,
            ..Default::default()
        };

        for i in 0..5 {
            let mut b = AutonomousBelief::new(
                format!("Belief {}", i),
                BeliefCategory::Temporal,
                format!("b{}", i),
                BeliefEvidence::Temporal {
                    event_kind: EventKind::AppOpened,
                    peak_hour: i as u8,
                    quiet_hours: vec![],
                    distribution_skew: 1.0,
                    sample_size: 100,
                },
                ts(0.0),
            );
            b.confidence = 0.3 + (i as f64 * 0.1); // 0.3, 0.4, 0.5, 0.6, 0.7
            store.upsert(b);
        }

        enforce_max_beliefs(&mut store, &config);
        assert_eq!(store.len(), 3);

        // Lowest confidence beliefs should be evicted
        assert!(store.find("b0").is_none()); // 0.3
        assert!(store.find("b1").is_none()); // 0.4
        assert!(store.find("b4").is_some()); // 0.7 — kept
    }

    // ── Dedup Key ──

    #[test]
    fn test_belief_id_stability() {
        let id1 = compute_belief_id("temporal:app_opened:peak10");
        let id2 = compute_belief_id("temporal:app_opened:peak10");
        let id3 = compute_belief_id("temporal:app_opened:peak11");

        assert_eq!(id1, id2); // Same key → same ID
        assert_ne!(id1, id3); // Different key → different ID
    }
}

#[cfg(test)]
mod pattern_belief_tests {
    use super::*;

    fn obs(dedup: &str, evidence: u32, confidence: f64) -> PatternObservation {
        PatternObservation {
            pattern_id: format!("id-{dedup}"),
            pattern_type: "entity_bridge".to_string(),
            dedup_key: dedup.to_string(),
            description: format!("'{dedup}' bridges 3 domains"),
            confidence,
            strength: 0.8,
            evidence_count: evidence,
        }
    }

    /// The cycle this module is supposed to close: evidence growth confirms,
    /// shrinkage contradicts, re-observation does nothing, and a vanished
    /// pattern loses its support. No step may invent evidence.
    #[test]
    fn patterns_confirm_contradict_and_vanish() {
        let cfg = FlywheelConfig::default();
        let mut store = BeliefStore::new();

        // Below the evidence gate: no belief.
        let r = form_beliefs_from_patterns(&[obs("weak", 1, 0.9)], &mut store, &cfg, 100.0);
        assert!(r.new_beliefs.is_empty());

        // Above it: one belief at the measured confidence.
        let r = form_beliefs_from_patterns(&[obs("a", 20, 0.70)], &mut store, &cfg, 200.0);
        assert_eq!(r.new_beliefs.len(), 1);
        let b = store.find("pattern:a").expect("belief exists");
        assert_eq!(b.category, BeliefCategory::Pattern);
        assert!(
            (b.confidence - 0.70).abs() < 1e-9,
            "measured, not the 0.3 default"
        );
        assert_eq!(b.stage, BeliefStage::Established);
        let c_after_creation = b.confidence;

        // Same evidence again: nothing moves.
        let r = form_beliefs_from_patterns(&[obs("a", 20, 0.70)], &mut store, &cfg, 300.0);
        assert_eq!((r.confirmed, r.contradicted), (0, 0));
        let b = store.find("pattern:a").unwrap();
        assert!((b.confidence - c_after_creation).abs() < 1e-9);
        assert_eq!(b.confirming_observations, 1);

        // More evidence: confirmed.
        let r = form_beliefs_from_patterns(&[obs("a", 41, 0.70)], &mut store, &cfg, 400.0);
        assert_eq!(r.confirmed, 1);
        let b = store.find("pattern:a").unwrap();
        assert!(b.confidence > c_after_creation);
        assert_eq!(b.confirming_observations, 2);

        // Less evidence: contradicted, confidence decays.
        let before = store.find("pattern:a").unwrap().confidence;
        let r = form_beliefs_from_patterns(&[obs("a", 25, 0.70)], &mut store, &cfg, 500.0);
        assert_eq!(r.contradicted, 1);
        assert!(store.find("pattern:a").unwrap().confidence < before);

        // Pattern vanished from the live set: its belief loses support.
        let before = store.find("pattern:a").unwrap().confidence;
        let r = form_beliefs_from_patterns(&[], &mut store, &cfg, 600.0);
        assert_eq!(r.contradicted, 1);
        assert!(store.find("pattern:a").unwrap().confidence < before);
    }
}

#[cfg(test)]
mod observer_confirmation_tests {
    use super::*;

    fn empty_result() -> FormationResult {
        FormationResult {
            new_beliefs: Vec::new(),
            confirmed: 0,
            contradicted: 0,
            pruned: 0,
            expired: 0,
        }
    }

    fn sample(n: u32) -> impl FnOnce() -> AutonomousBelief {
        move || {
            AutonomousBelief::new(
                "Tool 'x' works reliably".to_string(),
                BeliefCategory::System,
                "system:tool_stability:x".to_string(),
                BeliefEvidence::System {
                    component: "x".to_string(),
                    success_rate: 0.99,
                    sample_size: n,
                },
                100.0,
            )
        }
    }

    /// The observer detectors used to call `confirm()` on every formation pass,
    /// so replaying an unchanged buffer raised confidence without a single new
    /// observation. Only a larger sample may confirm now.
    #[test]
    fn an_unchanged_sample_does_not_confirm() {
        let mut store = BeliefStore::new();
        let mut r = empty_result();
        let key = "system:tool_stability:x";

        upsert_or_confirm(&mut store, key, sample(10), 100.0, &mut r);
        assert_eq!(r.new_beliefs.len(), 1);
        let c0 = store.find(key).unwrap().confidence;

        // same sample, second pass
        upsert_or_confirm(&mut store, key, sample(10), 200.0, &mut r);
        assert_eq!(r.confirmed, 0, "re-observation is not confirmation");
        let b = store.find(key).unwrap();
        assert!((b.confidence - c0).abs() < 1e-12);
        assert_eq!(b.confirming_observations, 1);

        // larger sample
        upsert_or_confirm(&mut store, key, sample(20), 300.0, &mut r);
        assert_eq!(r.confirmed, 1);
        assert!(store.find(key).unwrap().confidence > c0);
        assert_eq!(store.find(key).unwrap().confirming_observations, 2);

        // smaller sample: contradiction, not confirmation
        let before = store.find(key).unwrap().confidence;
        upsert_or_confirm(&mut store, key, sample(5), 400.0, &mut r);
        assert_eq!(r.contradicted, 1);
        assert!(store.find(key).unwrap().confidence < before);
    }
}

#[cfg(test)]
mod lesson_belief_tests {
    use super::*;

    fn obs(kind: &str, ctx: &str, day: i64, verified: bool, n: i64) -> ExperienceObservation {
        ExperienceObservation {
            rid: format!("{ctx}-{day}-{n}"),
            kind: kind.to_string(),
            context_key: ctx.to_string(),
            origin: "test_run".to_string(),
            day,
            verified,
            description: "FTS5 does not match umlauts".to_string(),
        }
    }

    /// The distinction the whole path exists for: repetition inside one context
    /// is a sample, not an insight.
    #[test]
    fn one_context_is_not_an_insight() {
        let cfg = FlywheelConfig::default();
        let mut store = BeliefStore::new();
        let key = "experience:fts5|unicode";

        // Ten records, all from the same day and context.
        let same_day: Vec<_> = (0..10)
            .map(|n| obs("failure", "fts5|unicode", 100, true, n))
            .collect();
        let r = form_beliefs_from_experience(&same_day, &mut store, &cfg, 1_000.0);
        assert!(
            r.new_beliefs.is_empty(),
            "ten cases in one context are one observation, not an insight"
        );

        // One record from a second day: now it held across independent contexts.
        let mut two_days = same_day.clone();
        two_days.push(obs("failure", "fts5|unicode", 101, true, 99));
        let r = form_beliefs_from_experience(&two_days, &mut store, &cfg, 2_000.0);
        assert_eq!(r.new_beliefs.len(), 1);
        let belief = store.find(key).expect("belief exists");
        assert_eq!(belief.category, BeliefCategory::Experience);
        let c_after_create = belief.confidence;

        // Same day again: support grows, diversity does not → no confirmation.
        let mut more_same = two_days.clone();
        more_same.push(obs("failure", "fts5|unicode", 101, true, 98));
        let r = form_beliefs_from_experience(&more_same, &mut store, &cfg, 3_000.0);
        assert_eq!(
            r.confirmed, 0,
            "a bigger sample in one context is not confirmation"
        );
        assert!((store.find(key).unwrap().confidence - c_after_create).abs() < 1e-12);

        // A third independent day → confirmation.
        let mut three_days = more_same.clone();
        three_days.push(obs("failure", "fts5|unicode", 102, true, 97));
        let r = form_beliefs_from_experience(&three_days, &mut store, &cfg, 4_000.0);
        assert_eq!(r.confirmed, 1, "an independent context confirms");
        assert!(store.find(key).unwrap().confidence > c_after_create);
    }

    /// An unverified outcome cannot become an insight, however often it repeats.
    #[test]
    fn unverified_experiences_never_become_insights() {
        let cfg = FlywheelConfig::default();
        let mut store = BeliefStore::new();
        let unverified: Vec<_> = (0..5)
            .map(|n| obs("failure", "fts5|unicode", 100 + n, false, n))
            .collect();
        let r = form_beliefs_from_experience(&unverified, &mut store, &cfg, 1_000.0);
        assert!(r.new_beliefs.is_empty());
    }
}

#[cfg(test)]
mod applies_when_tests {
    use super::*;

    fn belief_with(evidence: BeliefEvidence) -> AutonomousBelief {
        AutonomousBelief::new(
            "irgendeine Aussage".to_string(),
            BeliefCategory::Experience,
            "k".to_string(),
            evidence,
            1.0,
        )
    }

    /// The condition must be derivable from evidence — and only where the
    /// evidence names a situation.
    #[test]
    fn only_evidence_that_names_a_situation_yields_a_condition() {
        let mut experience = belief_with(BeliefEvidence::Experience {
            kind: "failure".to_string(),
            context_key: "fts5|umlaut".to_string(),
            support: 4,
            independence: 2,
            counter_evidence: 0,
            origins: 1,
            verified: true,
        });
        experience.set_applies_when_from_evidence();
        assert_eq!(
            experience.applies_when.as_deref(),
            Some("Wenn es um fts5, umlaut geht")
        );
        assert!(experience.is_actionable());

        let mut system = belief_with(BeliefEvidence::System {
            component: "xr_recall".to_string(),
            success_rate: 0.0,
            sample_size: 10,
        });
        system.set_applies_when_from_evidence();
        assert_eq!(
            system.applies_when.as_deref(),
            Some("Wenn ich 'xr_recall' benutze")
        );
        assert!(system.is_actionable());

        // A habit names no situation and must never become a recommendation.
        let mut habit = belief_with(BeliefEvidence::ToolSequence {
            from_tool: "terminal".to_string(),
            to_tool: "read_file".to_string(),
            transition_count: 50,
            avg_gap_ms: 1000.0,
        });
        habit.set_applies_when_from_evidence();
        assert_eq!(habit.applies_when, None);
        assert!(!habit.is_actionable());

        // An unverified experience is not actionable either.
        let unverified = belief_with(BeliefEvidence::Experience {
            kind: "success".to_string(),
            context_key: "x".to_string(),
            support: 5,
            independence: 3,
            counter_evidence: 0,
            origins: 1,
            verified: false,
        });
        assert!(!unverified.is_actionable());
    }
}
