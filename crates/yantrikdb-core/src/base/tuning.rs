//! Runtime-tunable retrieval parameters.
//!
//! # Why these are not constants
//!
//! Every scoring bound in this engine was a compiled-in constant, which had
//! two costs that only became obvious once we tried to measure them.
//!
//! The cheap cost: testing one value meant a full rebuild (~90s) plus a wheel
//! install, so a five-point sweep was a ten-minute round trip and nobody ever
//! ran one. The constants were therefore never swept — they were guessed once
//! and inherited forever.
//!
//! The expensive cost: because no sweep existed, a *systematically wrong*
//! calibration survived indefinitely. Measured 2026-08-13 on 5,035 real
//! memories: the bounds are RAW-COSINE RATIOS, but this embedding space is
//! compressed (mean random-pair cosine 0.424 for potion-8M), so the top 100
//! results spanned only 1.286x. A budget documented as "reorders near-equals,
//! reverses at most a 30% relevance gap" could in practice move a record
//! across 120-252 ranks. Every constant was enforced exactly as written and
//! meant something entirely different from what its comment claimed.
//!
//! A constant you cannot sweep is a constant you cannot validate. These are
//! now runtime values with the previous constants as defaults, so a sweep is
//! an env var rather than a build.
//!
//! # Usage
//!
//! ```text
//! YANTRIKDB_POLICY_BUDGET=1.05 YANTRIKDB_GATE_TAU=0.45 <run the eval>
//! ```
//!
//! # Which knobs actually reach the recall path (audited 2026-08-15)
//!
//! WIRED: `novelty_weight`, the lane quotas, `fts_min_sim`, `cold_min_sim`,
//! `valence_min_sim`, `mmr_lambda`, and (via `normalized_weights` /
//! `policy_budget_ln`) the budget shares consumed by `agreement_mult` and
//! `graph_mult`.
//!
//! PARTLY WIRED, and the split matters when you sweep.
//!
//! Since the adaptive-weight fix, `adaptive_composite_score` reads the
//! `PW_*` shares (`pw_freshness`, `pw_importance`, `pw_graph`,
//! `pw_agreement`, `pw_usage`) and the budget (`policy_budget_ln()`) from
//! here, so `YANTRIKDB_PW_*` and `YANTRIKDB_POLICY_BUDGET` move the whole
//! composite — base score and late multipliers alike.
//!
//! Still NOT wired: `gate_tau` here loses to the LEARNED per-DB `gate_tau`
//! (feedback.rs), and `GATE_K` is a compiled const. Sweeping
//! `YANTRIKDB_GATE_TAU` on a store with learned weights present therefore
//! moves NOTHING — a fingerprint that stamps it is stamping configuration
//! the run did not use. `NamespaceProfile` has no production caller at
//! all. Wire before sweeping; this note is the guard against believing
//! such a sweep.
//!
//! Read once per process on first use. That is deliberate: retrieval must be
//! deterministic within a run, so a mid-run change cannot silently split a
//! measurement into two configurations. Tests that need a specific
//! configuration should construct [`Tuning`] directly rather than mutating
//! the environment.

use std::sync::OnceLock;

/// Which form of the selective-match rule runs (`YANTRIKDB_SELECTIVE_MATCH`).
/// See `engine/selective.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectiveMode {
    /// 0.30.0 scoring: the rule never runs. The rollback.
    Off,
    /// Score-unit lift toward `RHO x` the query's best score. Kept for
    /// experiments: it failed a label gate on bundled-64 stores.
    Lift,
    /// Cosine-unit floor through the composite, `RHO_F` 1.30. The default:
    /// it passed every recall gate on all three embedders measured.
    Floor,
}

impl SelectiveMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Lift => "lift",
            Self::Floor => "floor",
        }
    }

    /// `off` (or `0`, `false`, `no`) turns the rule off; `lift` and `floor`
    /// select that form; `on` (or `1`, `true`, `yes`) is the default form.
    /// Anything else, including unset or a typo, keeps the default, the same
    /// way every other switch here treats a typo: an unrecognised value never
    /// changes the shipped behaviour.
    fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("off" | "0" | "false" | "no") => Self::Off,
            Some("lift") => Self::Lift,
            Some("floor") => Self::Floor,
            _ => Self::DEFAULT,
        }
    }

    /// The shipped form: the floor.
    pub const DEFAULT: Self = Self::Floor;

    /// The pre-registered multiplier for each form: 1.05 for the lift, 1.30
    /// for the floor. Frozen on 2026-12-15 before any engine gate ran.
    pub fn default_rho(self) -> f64 {
        match self {
            Self::Floor => 1.30,
            _ => 1.05,
        }
    }
}

/// All runtime-tunable retrieval parameters, with the historical constants as
/// defaults so behaviour is unchanged unless something is explicitly set.
#[derive(Debug, Clone, PartialEq)]
pub struct Tuning {
    /// Total ratio the policy layer may apply, as a MULTIPLIER (not a log).
    /// `1.30` was the shipped default; the measurement above suggests it is
    /// far too generous for compressed spaces, which is exactly the sort of
    /// claim this knob exists to test.
    pub policy_budget: f64,

    /// Prior weights. Should sum to <= 1.0; the engine renormalizes if they
    /// do not, so a careless sweep degrades gracefully instead of silently
    /// widening the ceiling.
    pub pw_freshness: f64,
    pub pw_importance: f64,
    pub pw_graph: f64,
    pub pw_agreement: f64,
    pub pw_usage: f64,

    /// Importance-gate midpoint, in raw cosine. Measured to be badly
    /// miscalibrated: at `0.25` the gate is already 0.89 open at the
    /// RANDOM-PAIR similarity of this corpus (0.424), so importance is
    /// effectively ungated everywhere it matters.
    pub gate_tau: f64,
    /// Gate sharpness.
    pub gate_k: f64,

    /// Ceiling for an exploration lane's multiplicative lift.
    pub lane_lift_max: f64,

    /// Lane admission floors, all in raw cosine and all suspect for the same
    /// reason as `gate_tau`.
    pub fts_min_sim: f64,
    pub cold_min_sim: f64,
    pub valence_min_sim: f64,

    /// MMR relevance/diversity trade-off.
    pub mmr_lambda: f64,

    /// Candidate pool the opt-in rerank stage scores (`YANTRIKDB_RERANK_POOL`,
    /// default 50, clamped to 1..=200; never below the caller's `top_k`).
    /// Measured 2026-11-30 on a 10.7k-record production clone with
    /// ms-marco-MiniLM-L6: pool 50 lifted why/when probes 8/15 -> 12/15 at
    /// ~1.4 s/query on CPU, pool 100 reached 13/15 at ~2.6 s.
    pub rerank_pool: usize,
    /// Characters of each record's head sent to the reranker
    /// (`YANTRIKDB_RERANK_DOC_CHARS`, default 2000, about 512 tokens; clamped
    /// to 200..=20000). The model truncates again at its own window.
    pub rerank_doc_chars: usize,
    /// The rerank stage's timeline rule (`YANTRIKDB_RERANK_TIMELINE`, default
    /// on; `off`, `0`, `false` or `no` turns it off). When a reranked query
    /// asks for the current state ("now", "latest", "currently", ...), the
    /// first five results are put newest first. Measured 2026-12-02 on a
    /// blind 160-question holdout over a 10.7k-record production clone: on
    /// top of the cross-encoder it fixed 4 questions and broke none (17
    /// fired); on plain recall it changes nothing. See `engine::rerank`.
    pub rerank_timeline: bool,
    /// Experimental ranking for explicit changes to named plans.
    /// YANTRIKDB_PLAN_UPDATES=on enables it for present-day questions.
    pub plan_updates: bool,

    /// Override for the lexical lane's ADDITIVE boost, or negative to defer to
    /// the learned weight (the default).
    ///
    /// This is the one term deliberately left additive: an exact identifier or
    /// phrase can be genuinely relevant at low cosine, so lexical evidence
    /// should not be forced to multiply cosine. At the learned default of 0.31
    /// the boost reaches ~0.22 while the whole similarity contribution is
    /// `W_SIM * sim = 0.5 * 0.53 ~ 0.27`, and single probes show it reordering
    /// (one target at cosine rank 4 came back at recall rank 39 behind twelve
    /// `keyword_match` rows).
    ///
    /// The magnitude has since been checked, and it holds (2026-12-15, real
    /// engine, MiniLM-384, 200 labelled production questions; the full table
    /// is in engine/lexical.rs). Weight 0 lost 23% of the golds in the top-50
    /// pool, 16 of 108 top-5 passes, and took literal self-retrieval hit@1
    /// from 0.940 to 0.610. Weight 0.60 raised self hit@1 to 0.973 and cost
    /// 0.105 MRR@10 on the questions. 0.31 is the label optimum of that dose
    /// curve.
    pub keyword_boost_override: f64,

    // ── Lane slot quotas ────────────────────────────────────────────
    //
    // The maximum FRACTION of `top_k` any one lane may claim.
    //
    // # Why counts and not ratios
    //
    // Every other bound in this struct is a raw-cosine ratio, and that unit
    // is not portable: measured on 5,035 real memories, the whole top 100
    // spanned 1.286x, so a "1.30x budget" could reorder 120-252 records. A
    // quota is a COUNT. "At most 2 of 8 slots" means the same thing in a
    // compressed space as a spread one, in any embedder, at any dimension.
    // It is immune to the defect by construction.
    //
    // # Ceilings, never floors
    //
    // A quota caps a lane; it never guarantees it slots. A floor would force
    // mediocre records in whenever a lane had nothing good to offer, which
    // is a new failure mode rather than a fix for the old one.
    //
    // # What this bounds
    //
    // Measured demotions where the pipeline moved records the embedding had
    // already found: cosine rank 4 -> recall 42, 8 -> 89, 36 -> >100. A
    // record is demoted because something else floods the slots above it.
    // With per-lane ceilings the vector lane keeps its share and cannot be
    // crowded out, while the lanes that legitimately RESCUED other probes
    // (60 -> 4, 20 -> 9 in the same measurement) keep their best candidates.
    // A global constant cannot separate those two behaviours; a quota can.
    //
    // 1.0 = unlimited, which is today's behaviour and the default, so
    // enabling quotas is an explicit act rather than a silent change.
    pub quota_vector: f64,
    pub quota_lexical: f64,
    pub quota_claims: f64,
    pub quota_graph: f64,
    pub quota_exploration: f64,

    /// Weight on LEXICAL NOVELTY during selection: 0 = pure score order
    /// (today), 1 = pure set-cover. Applied only to the final selection, so
    /// candidate generation and filtering are untouched.
    ///
    /// # Why a second diversity mechanism when MMR exists
    ///
    /// MMR measures redundancy by EMBEDDING similarity at lambda 0.9, i.e.
    /// relevance is weighted 9:1 over diversity. In a compressed space that
    /// cannot work: on a real store the whole top-100 spanned 1.286x, so
    /// near-duplicates and genuinely distinct records are indistinguishable
    /// by cosine. Novelty measured on TEXT still separates them.
    ///
    /// # Measured
    ///
    /// On BEAM's breadth categories, greedily picking the chunk that adds the
    /// most new content words versus already-selected raised rubric coverage
    /// on event_ordering by +7.0 points (0.592 -> 0.661) at the same k, where
    /// chronological presentation gave +0.13, relation annotations +1.5 and
    /// temporal stratification +0.3. An oracle over the same pool reaches
    /// 0.965, so the content is retrieved and then discarded by selection.
    ///
    /// It is NOT universally good: multi_session_reasoning fell 1.6 points.
    /// Breadth questions want coverage; pointed ones want the best match.
    /// Hence a knob, defaulting to OFF.
    pub novelty_weight: f64,

    /// SQLite page cache per connection, in MiB (`YANTRIKDB_SQLITE_CACHE_MB`,
    /// default 64, clamped to 0..=65536; 0 leaves SQLite's own 2 MB default).
    /// Applied to the write connection and to every read-pool connection, so
    /// the worst case is five times this with the default pool of four.
    ///
    /// The engine never set it before, so the 2 MB default served stores of
    /// 75 MB to 1 GB. Measured 2026-12-14 on public LongMemEval-S stores:
    /// raising it made recall faster at every size tested (see the CHANGELOG
    /// for the split against `sqlite_mmap_mb`). It does not change results.
    pub sqlite_cache_mb: u64,
    /// SQLite memory-mapped I/O window per connection, in MiB
    /// (`YANTRIKDB_SQLITE_MMAP_MB`, clamped to 0..=65536; 0 turns mapping
    /// off). Mapped pages live in the OS page cache and are shared by every
    /// connection to the file, so this is address space, not five private
    /// copies. SQLite caps it at its compile-time maximum.
    ///
    /// Default 256 MiB, except **0 on Windows**. There a mapped file cannot
    /// be truncated while another connection maps it, so the VACUUM that
    /// erases freed pages (the oplog-seal migration, `engine/mod.rs`) left
    /// the file at its old length with the plaintext still in the tail:
    /// `encryption_canary::migration_erases_freed_pages_not_merely_live_rows`
    /// fails on Windows with mapping on and passes on Linux (checked under
    /// WSL2, 2026-12-14). An I/O error on a mapped page also surfaces as an
    /// access violation there rather than an error code.
    pub sqlite_mmap_mb: u64,

    /// Most records the importance fallback lane may score per recall
    /// (`YANTRIKDB_FALLBACK_CAP`, default 256; 0 turns the lane off),
    /// highest importance first, rid breaking ties. The lane exists for
    /// anchors: important records the vector pool missed. Uncapped, on a
    /// store where most records qualify, it scanned the whole store on
    /// every recall (2026-12 profile: 54 to 71% of recall time above 5,000
    /// records). Set a very large value to restore the uncapped lane.
    pub fallback_cap: usize,
    /// Above 5,000 records, admit to the importance fallback lane only
    /// records with importance STRICTLY above 0.5, the default importance
    /// (`YANTRIKDB_FALLBACK_STRICT`, default on). Off restores the old
    /// inclusive `>= 0.5`, under which every default-importance record
    /// qualified. Below 5,000 records the threshold stays `>= 0.7`.
    pub fallback_strict: bool,
    /// Largest namespace (eligible rows) the namespace lane scores
    /// exactly from RAM vectors when a scoped recall's vector pool comes
    /// back starved (`YANTRIKDB_NAMESPACE_LANE_MAX`, default 100,000; 0
    /// turns the lane off). See recall.rs Step 2.65 and #414.
    pub namespace_lane_max: usize,

    /// Deduplicate the phase 2.5 per-keyword anchor scan
    /// (`YANTRIKDB_PHASE25_DEDUP`, default on; `off`, `0`, `false`, `no`
    /// restores the pre-0.31 behaviour).
    ///
    /// The scan's "already seen" set was a snapshot taken before its
    /// per-group loop and never updated, and the FTS-sourced admission did
    /// not deduplicate either, so a record matching two anchor groups that
    /// the vector lane had not found was scored, and entered the pool,
    /// twice. On turns the seen-set into a running set and deduplicates the
    /// admission list. Results can change only on a query where such a
    /// duplicate existed (DESIGN 2026-12-15, 3.5.1; gated as arm D1, which
    /// changed no final result on any of the gate populations).
    pub phase25_dedup: bool,

    /// The selective-match rule (`YANTRIKDB_SELECTIVE_MATCH` = `off` | `lift`
    /// | `floor`, default `floor`). When the query's AND search over two or
    /// more user-typed keyword groups returns 1 to 4 records, those records
    /// (already candidates) move toward the front in proportion to their
    /// lexical strength. Score-only; at most four rows per query change.
    /// `off` restores 0.30.0 scoring at the next process start.
    pub selective_match: SelectiveMode,
    /// The rule's multiplier (`YANTRIKDB_SELECTIVE_MATCH_RHO`; unset or
    /// non-positive takes the mode's pre-registered default, 1.05 for `lift`
    /// and 1.30 for `floor`; values above 3.0 are clamped to 3.0, so a typo
    /// such as `130` cannot produce absurd scores). An experiment
    /// parameter, stamped in the fingerprint.
    pub selective_match_rho: f64,

    /// The person-name keyword filter (`YANTRIKDB_PERSON_FILTER`, default
    /// on; `off`, `0`, `false`, `no` turns it off).
    ///
    /// On is 0.30.0: when a query names a graph entity typed `person`, every
    /// word of that entity's name is dropped from the FTS keyword list. Off
    /// keeps the user's keyword list as typed. On the production store the
    /// `person` type is wrong about 96% of the time (product and project
    /// names typed by the two-word Title-Case rule and by heuristic relation
    /// claims), so the filter mostly removes content words. Turning it off
    /// cost literal lookups on bundled-64 stores, so it stays on. Group
    /// injection and the `has_person` graph factor are not affected.
    pub person_filter: bool,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            policy_budget: 1.30,
            pw_freshness: 0.22,
            pw_importance: 0.40,
            pw_graph: 0.13,
            pw_agreement: 0.13,
            pw_usage: 0.12,
            gate_tau: 0.25,
            gate_k: 12.0,
            lane_lift_max: 0.10,
            fts_min_sim: 0.05,
            cold_min_sim: 0.10,
            valence_min_sim: 0.02,
            mmr_lambda: 0.9,
            rerank_pool: 50,
            rerank_doc_chars: 2000,
            rerank_timeline: true,
            plan_updates: false,
            keyword_boost_override: -1.0,
            quota_vector: 1.0,
            quota_lexical: 1.0,
            quota_claims: 1.0,
            quota_graph: 1.0,
            quota_exploration: 1.0,
            novelty_weight: 0.0,
            sqlite_cache_mb: 64,
            sqlite_mmap_mb: if cfg!(windows) { 0 } else { 256 },
            fallback_cap: 256,
            fallback_strict: true,
            namespace_lane_max: 100_000,
            phase25_dedup: true,
            selective_match: SelectiveMode::DEFAULT,
            selective_match_rho: SelectiveMode::DEFAULT.default_rho(),
            person_filter: true,
        }
    }
}

/// An on/off switch: `off`, `0`, `false`, `no` (any case) is off; `on`,
/// `1`, `true`, `yes` is on; anything else, or unset, is `fallback`.
fn parse_switch(value: Option<&str>, fallback: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("off" | "0" | "false" | "no") => false,
        Some("on" | "1" | "true" | "yes") => true,
        _ => fallback,
    }
}

/// The selective-match multiplier from its environment value: unset or
/// non-positive takes the mode's default; anything above 3.0 is 3.0.
fn clamp_selective_rho(value: f64, mode: SelectiveMode) -> f64 {
    if value > 0.0 {
        value.min(3.0)
    } else {
        mode.default_rho()
    }
}

fn env_f64(key: &str, fallback: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(fallback)
}

impl Tuning {
    /// Read from `YANTRIKDB_*` environment variables, falling back to the
    /// shipped defaults. Non-numeric or non-finite values are ignored rather
    /// than fatal: a typo in a sweep script must not take retrieval down.
    pub fn from_env() -> Self {
        let d = Self::default();
        Self {
            policy_budget: env_f64("YANTRIKDB_POLICY_BUDGET", d.policy_budget).max(1.0),
            pw_freshness: env_f64("YANTRIKDB_PW_FRESHNESS", d.pw_freshness).max(0.0),
            pw_importance: env_f64("YANTRIKDB_PW_IMPORTANCE", d.pw_importance).max(0.0),
            pw_graph: env_f64("YANTRIKDB_PW_GRAPH", d.pw_graph).max(0.0),
            pw_agreement: env_f64("YANTRIKDB_PW_AGREEMENT", d.pw_agreement).max(0.0),
            pw_usage: env_f64("YANTRIKDB_PW_USAGE", d.pw_usage).max(0.0),
            gate_tau: env_f64("YANTRIKDB_GATE_TAU", d.gate_tau).clamp(0.0, 1.0),
            gate_k: env_f64("YANTRIKDB_GATE_K", d.gate_k).max(0.0),
            lane_lift_max: env_f64("YANTRIKDB_LANE_LIFT_MAX", d.lane_lift_max).max(0.0),
            fts_min_sim: env_f64("YANTRIKDB_FTS_MIN_SIM", d.fts_min_sim),
            cold_min_sim: env_f64("YANTRIKDB_COLD_MIN_SIM", d.cold_min_sim),
            valence_min_sim: env_f64("YANTRIKDB_VALENCE_MIN_SIM", d.valence_min_sim),
            mmr_lambda: env_f64("YANTRIKDB_MMR_LAMBDA", d.mmr_lambda).clamp(0.0, 1.0),
            rerank_pool: env_f64("YANTRIKDB_RERANK_POOL", d.rerank_pool as f64).clamp(1.0, 200.0)
                as usize,
            rerank_doc_chars: env_f64("YANTRIKDB_RERANK_DOC_CHARS", d.rerank_doc_chars as f64)
                .clamp(200.0, 20000.0) as usize,
            plan_updates: parse_switch(
                std::env::var("YANTRIKDB_PLAN_UPDATES").ok().as_deref(),
                d.plan_updates,
            ),
            rerank_timeline: parse_switch(
                std::env::var("YANTRIKDB_RERANK_TIMELINE").ok().as_deref(),
                d.rerank_timeline,
            ),
            keyword_boost_override: env_f64("YANTRIKDB_KEYWORD_BOOST", d.keyword_boost_override),
            quota_vector: env_f64("YANTRIKDB_QUOTA_VECTOR", d.quota_vector).clamp(0.0, 1.0),
            quota_lexical: env_f64("YANTRIKDB_QUOTA_LEXICAL", d.quota_lexical).clamp(0.0, 1.0),
            quota_claims: env_f64("YANTRIKDB_QUOTA_CLAIMS", d.quota_claims).clamp(0.0, 1.0),
            quota_graph: env_f64("YANTRIKDB_QUOTA_GRAPH", d.quota_graph).clamp(0.0, 1.0),
            quota_exploration: env_f64("YANTRIKDB_QUOTA_EXPLORATION", d.quota_exploration)
                .clamp(0.0, 1.0),
            novelty_weight: env_f64("YANTRIKDB_NOVELTY_WEIGHT", d.novelty_weight).clamp(0.0, 1.0),
            sqlite_cache_mb: env_f64("YANTRIKDB_SQLITE_CACHE_MB", d.sqlite_cache_mb as f64)
                .clamp(0.0, 65536.0) as u64,
            sqlite_mmap_mb: env_f64("YANTRIKDB_SQLITE_MMAP_MB", d.sqlite_mmap_mb as f64)
                .clamp(0.0, 65536.0) as u64,
            fallback_cap: env_f64("YANTRIKDB_FALLBACK_CAP", d.fallback_cap as f64).clamp(0.0, 1e12)
                as usize,
            fallback_strict: parse_switch(
                std::env::var("YANTRIKDB_FALLBACK_STRICT").ok().as_deref(),
                d.fallback_strict,
            ),
            namespace_lane_max: env_f64("YANTRIKDB_NAMESPACE_LANE_MAX", d.namespace_lane_max as f64)
                .clamp(0.0, 1e12) as usize,
            phase25_dedup: parse_switch(
                std::env::var("YANTRIKDB_PHASE25_DEDUP").ok().as_deref(),
                d.phase25_dedup,
            ),
            selective_match: SelectiveMode::parse(
                std::env::var("YANTRIKDB_SELECTIVE_MATCH").ok().as_deref(),
            ),
            selective_match_rho: {
                let mode = SelectiveMode::parse(
                    std::env::var("YANTRIKDB_SELECTIVE_MATCH").ok().as_deref(),
                );
                clamp_selective_rho(env_f64("YANTRIKDB_SELECTIVE_MATCH_RHO", -1.0), mode)
            },
            person_filter: parse_switch(
                std::env::var("YANTRIKDB_PERSON_FILTER").ok().as_deref(),
                d.person_filter,
            ),
        }
    }

    /// `ln(policy_budget)` — the exponent scale the policy layer applies.
    #[inline]
    pub fn policy_budget_ln(&self) -> f64 {
        self.policy_budget.max(1.0).ln()
    }

    /// Prior weights, renormalized to sum to at most 1.0.
    ///
    /// The shared-budget guarantee depends on this sum, so it is enforced
    /// here rather than trusted from the environment. A sweep that sets five
    /// weights to 1.0 each gets them scaled down, not a 5x ceiling.
    pub fn normalized_weights(&self) -> (f64, f64, f64, f64, f64) {
        let sum = self.pw_freshness
            + self.pw_importance
            + self.pw_graph
            + self.pw_agreement
            + self.pw_usage;
        let k = if sum > 1.0 { 1.0 / sum } else { 1.0 };
        (
            self.pw_freshness * k,
            self.pw_importance * k,
            self.pw_graph * k,
            self.pw_agreement * k,
            self.pw_usage * k,
        )
    }

    /// A stable one-line description, for stamping into run metadata so a
    /// result can never be separated from the configuration that produced it.
    pub fn fingerprint(&self) -> String {
        let (f, i, g, a, u) = self.normalized_weights();
        format!(
            "budget={:.3} w=[f{:.3},i{:.3},g{:.3},a{:.3},u{:.3}] gate=({:.3},{:.1}) \
             lane={:.3} floors=[fts{:.3},cold{:.3},val{:.3}] mmr={:.2} nov={:.3}              rerank=(pool{},chars{},timeline{}) fallback=(cap{},strict{}) nslane={}              kb={} quota=[v{:.3},l{:.3},c{:.3},g{:.3},e{:.3}] p25dedup={} selective=({},{:.3}) pfilter={}{}",
            self.policy_budget,
            f,
            i,
            g,
            a,
            u,
            self.gate_tau,
            self.gate_k,
            self.lane_lift_max,
            self.fts_min_sim,
            self.cold_min_sim,
            self.valence_min_sim,
            self.mmr_lambda,
            self.novelty_weight,
            self.rerank_pool,
            self.rerank_doc_chars,
            if self.rerank_timeline { "on" } else { "off" },
            self.fallback_cap,
            if self.fallback_strict { "on" } else { "off" },
            self.namespace_lane_max,
            // The keyword override, the lane quotas and the phase 2.5 dedup
            // all change results, and none was stamped before: a sweep of
            // any of them produced runs whose fingerprints were identical.
            if self.keyword_boost_override >= 0.0 {
                format!("{:.3}", self.keyword_boost_override)
            } else {
                "learned".to_string()
            },
            self.quota_vector,
            self.quota_lexical,
            self.quota_claims,
            self.quota_graph,
            self.quota_exploration,
            if self.phase25_dedup { "on" } else { "off" },
            self.selective_match.as_str(),
            self.selective_match_rho,
            if self.person_filter { "on" } else { "off" },
            if self.plan_updates { " plan_updates=on" } else { "" },
        )
    }
}

/// A named retrieval profile for a KIND of namespace.
///
/// # The gap this fills
///
/// `learned_weights` is declared `id INTEGER PRIMARY KEY CHECK (id = 1)` — one
/// global row. Every namespace in a database therefore shares one set of
/// ranking weights, even though a `code` namespace (identifiers, error
/// strings, exact phrases) and a `personal` namespace (paraphrase, sentiment)
/// want opposite behaviour. Packs already carry `recommended_top_k` and
/// `recommended_min_similarity` — per-corpus retrieval settings that travel
/// with the artifact — and we never gave the same courtesy to the user's own
/// namespaces.
///
/// Namespace is also the calibration level missing from the hierarchy
/// embedder -> store -> query: it is the best available proxy for "this is a
/// different kind of corpus" without needing per-query statistics.
///
/// # Shipped profiles, not learned ones
///
/// These are DEFAULTS, deliberately. Learning per-namespace weights would
/// split an already-starved label supply: production has 12 labelled episodes
/// against a gate of 20 for a SINGLE global weight set, so per-namespace
/// learning would make the scarcity worse, not better. Profiles are safe now;
/// learned per-namespace weights wait for the labelling pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamespaceProfile {
    /// Balanced — the shipped defaults.
    General,
    /// Identifiers, error strings, file paths. Exact match matters more than
    /// paraphrase, so the lexical lane gets a larger share of the slots.
    Code,
    /// Conversational memory: paraphrase-heavy, sentiment-bearing, and where
    /// recency genuinely signals what is true now.
    Personal,
    /// Reference material that does not go stale. Freshness is close to
    /// meaningless; corroboration across lanes matters more.
    Reference,
}

impl NamespaceProfile {
    /// Parse a profile name, case-insensitively. Unknown names fall back to
    /// `General` rather than failing: a typo in configuration must not take
    /// retrieval down.
    pub fn parse(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "code" => Self::Code,
            "personal" => Self::Personal,
            "reference" => Self::Reference,
            _ => Self::General,
        }
    }

    /// Apply this profile on top of a base tuning.
    ///
    /// Profiles adjust WEIGHTS and QUOTAS — never the eligibility filters, and
    /// never the budget ceiling. A namespace may express what it values; it
    /// may not buy itself a wider inversion budget than any other namespace.
    pub fn apply(self, base: &Tuning) -> Tuning {
        let mut t = base.clone();
        match self {
            Self::General => {}
            Self::Code => {
                // Exact tokens carry the meaning; freshness rarely does.
                t.pw_freshness = 0.10;
                t.pw_importance = 0.35;
                t.pw_agreement = 0.20;
                t.quota_lexical = 0.50;
                t.quota_exploration = 0.15;
            }
            Self::Personal => {
                // What is true NOW matters, and the exploration lanes exist
                // for exactly this kind of half-remembered recall.
                t.pw_freshness = 0.35;
                t.pw_importance = 0.35;
                t.quota_lexical = 0.25;
                t.quota_exploration = 0.35;
            }
            Self::Reference => {
                // Nothing goes stale; corroboration is the useful signal.
                t.pw_freshness = 0.05;
                t.pw_importance = 0.35;
                t.pw_agreement = 0.30;
                t.quota_exploration = 0.10;
            }
        }
        t
    }
}

static TUNING: OnceLock<Tuning> = OnceLock::new();

/// The process-wide tuning, read from the environment on first use.
#[inline]
pub fn tuning() -> &'static Tuning {
    TUNING.get_or_init(Tuning::from_env)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_shipped_constants() {
        let d = Tuning::default();
        assert_eq!(d.policy_budget, 1.30);
        assert_eq!(d.gate_tau, 0.25);
        assert_eq!(d.mmr_lambda, 0.9);
        // The partition invariant, now checked on the DEFAULTS rather than on
        // hand-listed constants that a future signal could forget to include.
        let (f, i, g, a, u) = d.normalized_weights();
        assert!(f + i + g + a + u <= 1.0 + 1e-12);
    }

    #[test]
    fn careless_weights_are_renormalized_not_obeyed() {
        // A sweep script setting every weight to 1.0 must not buy a 5x
        // ceiling — the shared-budget property is enforced by the engine,
        // not by the operator getting it right.
        let t = Tuning {
            pw_freshness: 1.0,
            pw_importance: 1.0,
            pw_graph: 1.0,
            pw_agreement: 1.0,
            pw_usage: 1.0,
            ..Tuning::default()
        };
        let (f, i, g, a, u) = t.normalized_weights();
        let sum = f + i + g + a + u;
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "weights must renormalize, got {sum}"
        );
    }

    #[test]
    fn a_budget_below_one_cannot_invert_the_multiplier() {
        // policy_budget < 1.0 would make exp(ln(x)) shrink scores and turn
        // every prior into a PENALTY — a plausible typo in a sweep.
        let t = Tuning {
            policy_budget: 0.5,
            ..Tuning::default()
        };
        assert!(t.policy_budget_ln() >= 0.0);
    }

    #[test]
    fn fingerprint_is_stable_and_descriptive() {
        let s = Tuning::default().fingerprint();
        assert!(s.contains("budget=1.300"));
        assert!(s.contains("gate=(0.250,12.0)"));
        assert!(s.contains("rerank=(pool50,chars2000,timelineon)"));
        assert!(s.contains("fallback=(cap256,stricton) nslane=100000"));
        assert!(s.contains("kb=learned"));
        assert!(s.contains("quota=[v1.000,l1.000,c1.000,g1.000,e1.000]"));
        assert!(s.contains("p25dedup=on"));
        assert!(s.contains("selective=(floor,1.300)"));
        assert!(s.contains("pfilter=on"));
    }

    #[test]
    fn every_result_changing_knob_moves_the_fingerprint() {
        let base = Tuning::default().fingerprint();
        let variants = [
            Tuning {
                plan_updates: true,
                ..Tuning::default()
            },
            Tuning {
                keyword_boost_override: 0.6,
                ..Tuning::default()
            },
            Tuning {
                quota_lexical: 0.5,
                ..Tuning::default()
            },
            Tuning {
                phase25_dedup: false,
                ..Tuning::default()
            },
            Tuning {
                selective_match: SelectiveMode::Off,
                ..Tuning::default()
            },
            Tuning {
                selective_match: SelectiveMode::Lift,
                ..Tuning::default()
            },
            Tuning {
                selective_match_rho: 1.05,
                ..Tuning::default()
            },
            Tuning {
                person_filter: false,
                ..Tuning::default()
            },
        ];
        for v in variants {
            assert_ne!(
                v.fingerprint(),
                base,
                "{v:?} left the fingerprint unchanged"
            );
        }
    }

    #[test]
    fn the_person_filter_defaults_on_and_parses_both_ways() {
        assert!(Tuning::default().person_filter);
        for off in ["off", "OFF", " 0 ", "false", "no"] {
            assert!(!parse_switch(Some(off), true), "{off:?} turns it off");
        }
        // A typo or an unset variable keeps the shipped behaviour (on).
        assert!(parse_switch(Some("of"), true));
        assert!(parse_switch(None, true));
        let off = Tuning {
            person_filter: false,
            ..Tuning::default()
        };
        assert!(off.fingerprint().contains("pfilter=off"));
    }

    #[test]
    fn the_selective_mode_defaults_to_the_floor_and_parses_off() {
        assert_eq!(SelectiveMode::parse(Some("lift")), SelectiveMode::Lift);
        assert_eq!(SelectiveMode::parse(Some(" FLOOR ")), SelectiveMode::Floor);
        for off in ["off", " OFF ", "0", "false", "No"] {
            assert_eq!(
                SelectiveMode::parse(Some(off)),
                SelectiveMode::Off,
                "{off:?} is the rollback"
            );
        }
        // Unset, `on` and a typo keep the shipped form.
        for keep in [
            None,
            Some("on"),
            Some("1"),
            Some("lfit"),
            Some("of"),
            Some(""),
        ] {
            assert_eq!(SelectiveMode::parse(keep), SelectiveMode::Floor, "{keep:?}");
        }
        assert_eq!(SelectiveMode::Lift.default_rho(), 1.05);
        assert_eq!(SelectiveMode::Floor.default_rho(), 1.30);
        let f = SelectiveMode::Floor;
        assert_eq!(clamp_selective_rho(-1.0, f), 1.30, "unset");
        assert_eq!(clamp_selective_rho(0.0, f), 1.30);
        assert_eq!(clamp_selective_rho(1.2, f), 1.2);
        assert_eq!(clamp_selective_rho(130.0, f), 3.0, "a typo is clamped");
        let d = Tuning::default();
        assert_eq!(d.selective_match, SelectiveMode::Floor);
        assert_eq!(d.selective_match_rho, 1.30);
        let off = Tuning {
            selective_match: SelectiveMode::Off,
            selective_match_rho: SelectiveMode::Off.default_rho(),
            ..Tuning::default()
        };
        assert!(off.fingerprint().contains("selective=(off,1.050)"));
    }

    #[test]
    fn the_timeline_switch_parses_both_ways_and_ignores_typos() {
        for off in ["off", "OFF", " 0 ", "false", "No"] {
            assert!(!parse_switch(Some(off), true), "{off:?} turns it off");
        }
        for on in ["on", "1", "TRUE", "yes"] {
            assert!(parse_switch(Some(on), false), "{on:?} turns it on");
        }
        // A typo or an unset variable keeps the shipped default.
        assert!(parse_switch(Some("of"), true));
        assert!(parse_switch(None, true));
        assert!(Tuning::default().rerank_timeline);
    }
}

#[cfg(test)]
mod namespace_profile_tests {
    use super::*;

    #[test]
    fn profiles_cannot_buy_a_wider_budget() {
        // A namespace may express WHAT IT VALUES. It may not grant itself a
        // larger inversion budget than any other namespace — otherwise
        // "profiles" become a back door around the one bound that keeps
        // priors honest.
        let base = Tuning::default();
        for p in [
            NamespaceProfile::General,
            NamespaceProfile::Code,
            NamespaceProfile::Personal,
            NamespaceProfile::Reference,
        ] {
            let t = p.apply(&base);
            assert_eq!(
                t.policy_budget, base.policy_budget,
                "{p:?} changed the budget ceiling"
            );
            let (f, i, g, a, u) = t.normalized_weights();
            assert!(
                f + i + g + a + u <= 1.0 + 1e-12,
                "{p:?} weights escape the partition"
            );
        }
    }

    #[test]
    fn profiles_cannot_touch_eligibility() {
        // Filters are a correctness boundary, not a preference. A profile
        // that could relax certainty_min or a lane floor would reintroduce
        // the filter-bypass class of bug through the front door.
        let base = Tuning::default();
        for p in [
            NamespaceProfile::Code,
            NamespaceProfile::Personal,
            NamespaceProfile::Reference,
        ] {
            let t = p.apply(&base);
            assert_eq!(t.fts_min_sim, base.fts_min_sim, "{p:?} moved a lane floor");
            assert_eq!(
                t.cold_min_sim, base.cold_min_sim,
                "{p:?} moved a lane floor"
            );
            assert_eq!(
                t.valence_min_sim, base.valence_min_sim,
                "{p:?} moved a lane floor"
            );
        }
    }

    #[test]
    fn profiles_differ_where_they_claim_to() {
        // A profile set that does not actually differentiate is decoration.
        let base = Tuning::default();
        let code = NamespaceProfile::Code.apply(&base);
        let personal = NamespaceProfile::Personal.apply(&base);
        assert!(
            code.quota_lexical > personal.quota_lexical,
            "code should give the lexical lane more slots than personal"
        );
        assert!(
            personal.pw_freshness > code.pw_freshness,
            "personal should weight recency more than code"
        );
        assert_eq!(NamespaceProfile::General.apply(&base), base);
    }

    #[test]
    fn an_unknown_profile_name_falls_back_rather_than_failing() {
        assert_eq!(NamespaceProfile::parse("cdoe"), NamespaceProfile::General);
        assert_eq!(NamespaceProfile::parse("  CODE "), NamespaceProfile::Code);
    }
}
