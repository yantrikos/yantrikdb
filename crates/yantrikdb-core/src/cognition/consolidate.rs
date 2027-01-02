use std::collections::{BTreeMap, HashMap, HashSet};

use rusqlite::OptionalExtension;

use crate::engine::YantrikDB;
use crate::error::Result;
use crate::serde_helpers::{deserialize_f32, serialize_f32};
use crate::types::*;

const CONSOLIDATION_SCAN_OFFSET_META: &str = "consolidation_scan_offset";
const CONSOLIDATION_SCAN_MULTIPLIER: usize = 20;
const CONSOLIDATION_SCAN_FLOOR: usize = 100;
const CONSOLIDATION_SCAN_CEILING: usize = 500;
const CONSOLIDATION_SCAN_OVERLAP: usize = 25;

/// Compute cosine similarity between two vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| x as f64 * y as f64)
        .sum();
    let norm_a: f64 = a
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    let norm_b: f64 = b
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    // Issue #62 (defense-in-depth port of the #60 hnsw fix): `== 0.0`
    // misses NaN (`NaN == 0.0` is false), so a NaN norm sailed through and
    // this function returned NaN — poisoning recall scores AND the
    // response-level confidence. `!(n > 0.0)` catches NaN, zero, and
    // negatives; a degenerate vector now degrades to 0.0 similarity
    // instead of propagating NaN.
    if !(norm_a > 0.0) || !(norm_b > 0.0) {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// A compression gist (`pre_compression=true`) must never be chosen as a
/// cluster's seed.
///
/// `on_pre_compress` writes a mixed-topic summary at `importance=0.75` — above
/// the ordinary baseline. Its entity set is the union of everything it
/// summarises, so it is embedding-close to almost every record in its
/// namespace and is never disjoint from any one topic it absorbed (the
/// entity-overlap guard above therefore cannot fire for it). As a SEED it
/// gathers unrelated records into one cluster, and because it also carries the
/// highest importance the consolidated record takes the gist's text as its
/// lead — the "consolidation magnet" in issue #253.
///
/// As a MEMBER it is ordinary: a gist that is not the earliest record still
/// joins the cluster a real record seeds. Only seed selection is filtered.
///
/// Keyed on the existing metadata tag, the same way `consolidated_from` is
/// filtered in [`find_consolidation_candidates_page`] — no schema change.
pub(crate) fn compression_gist_cannot_seed(m: &MemoryWithEmbedding) -> bool {
    m.metadata
        .get("pre_compression")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// The one documented consolidation opt-out: a record carrying
/// `metadata.consolidation = "never"` is excluded from the automatic
/// similarity scan, as both seed and member, so a high cosine score alone
/// can never retire it into a summary. There is deliberately no alias: no
/// `record_class` value and no `metadata.source` value opts a record out,
/// because `source` is the provenance mechanism axis and `record_class` is
/// caller vocabulary the engine does not interpret.
///
/// The opt-out governs the automatic scan only. The explicit entry points
/// ([`consolidate_cluster`], [`summarize_cluster`], [`record_synthesis`])
/// merge the rids they are handed: an explicit call is the caller's own
/// instruction, and it still merges an opted-out record.
fn consolidation_opted_out(m: &MemoryWithEmbedding) -> bool {
    m.metadata
        .get("consolidation")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|value| value.eq_ignore_ascii_case("never"))
}

/// Find clusters of related memories using greedy agglomerative approach.
///
/// Two memories can cluster together if:
///   - Embedding similarity >= sim_threshold
///   - Created within time_window_days of each other
///   - If `entities_by_rid` is Some AND both memories have non-empty entity sets,
///     they must share at least one entity. This guards against false merges
///     where two sentences are cosine-similar but refer to different entities
///     (e.g., "Alice is CEO" vs "Sarah is CTO" — same shape, different people).
///     When either memory has no entities the guard falls back to cosine-only
///     (no regression on memories predating entity extraction).
///   - A record may be ineligible to SEED a cluster while remaining eligible
///     to be a MEMBER of one. `seed_excluded` (when supplied) is consulted
///     only when a record is about to seed; it is never applied to the
///     candidate scan. See [`compression_gist_cannot_seed`] for the case that
///     motivates the distinction.
///   - Namespace is NOT one of the clustering criteria: this function will
///     cluster a mixed-namespace slice. Namespaces are tenant boundaries,
///     and the boundary is enforced where a consolidation is written —
///     `commit_consolidation` refuses a cluster whose members disagree on
///     namespace (issue #242). Callers must therefore group by namespace
///     before calling, as `find_consolidation_candidates_page` does; the
///     commit-time refusal is the backstop, not a licence to skip the
///     grouping.
pub fn find_clusters(
    memories: &[MemoryWithEmbedding],
    entities_by_rid: Option<&HashMap<String, HashSet<String>>>,
    sim_threshold: f64,
    time_window_days: f64,
    min_cluster_size: usize,
    max_cluster_size: usize,
    seed_excluded: Option<&dyn Fn(&MemoryWithEmbedding) -> bool>,
) -> Vec<Vec<usize>> {
    if memories.len() < min_cluster_size {
        return vec![];
    }

    // Sort by creation time (return indices)
    let mut indices: Vec<usize> = (0..memories.len()).collect();
    indices.sort_by(|&a, &b| memories[a].created_at.total_cmp(&memories[b].created_at));

    let mut used = HashSet::new();
    let mut clusters: Vec<Vec<usize>> = Vec::new();

    for (seed_pos, &i) in indices.iter().enumerate() {
        if used.contains(&i) {
            continue;
        }

        // Seed selection only. A record rejected here is NOT marked used, so it
        // stays eligible as a member of a cluster some other record seeds.
        if consolidation_opted_out(&memories[i])
            || seed_excluded.is_some_and(|pred| pred(&memories[i]))
        {
            continue;
        }

        let mut cluster = vec![i];
        used.insert(i);

        // Candidates are the records LATER in the time order — indexed by
        // POSITION, not by raw index value. The old `j <= i` compared the
        // memory-index values, so clustering depended on storage order:
        // on any corpus where created_at != insertion order (event-time,
        // historical import, replication) it silently under-clustered, and
        // mine_topic_clusters (rows fed DESC) returned ZERO clusters for
        // every distinct-timestamp input. `used` already prevents
        // re-seeding and cosine is symmetric, so position-after-seed is the
        // correct and complete candidate set.
        for &j in &indices[seed_pos + 1..] {
            if used.contains(&j) {
                continue;
            }
            if consolidation_opted_out(&memories[j]) {
                continue;
            }

            // Time proximity check
            let time_diff = (memories[j].created_at - memories[i].created_at).abs();
            if time_diff > time_window_days * 86400.0 {
                continue;
            }

            // Entity-overlap guard: if both memories have entities, require at
            // least one shared one. Skips the guard if either side is empty
            // (covers memories written before extraction existed).
            if let Some(emap) = entities_by_rid {
                let ei = emap.get(&memories[i].rid);
                let ej = emap.get(&memories[j].rid);
                if let (Some(a), Some(b)) = (ei, ej) {
                    if !a.is_empty() && !b.is_empty() && a.is_disjoint(b) {
                        continue;
                    }
                }
            }

            // Similarity check
            let sim = cosine_similarity(&memories[i].embedding, &memories[j].embedding);
            if sim >= sim_threshold {
                cluster.push(j);
                used.insert(j);

                if cluster.len() >= max_cluster_size {
                    break;
                }
            }
        }

        if cluster.len() >= min_cluster_size {
            clusters.push(cluster);
        }
    }

    clusters
}

/// Generate an extractive summary by selecting the most important memory
/// and combining key facts from the cluster.
pub fn extractive_summary(memories: &[MemoryWithEmbedding]) -> String {
    let mut ranked: Vec<&MemoryWithEmbedding> = memories.iter().collect();
    ranked.sort_by(|a, b| b.importance.total_cmp(&a.importance));

    let lead = &ranked[0].text;
    let additional: Vec<&str> = ranked[1..]
        .iter()
        .filter_map(|m| {
            let text = m.text.trim();
            if !text.is_empty() && text != lead.as_str() {
                Some(text)
            } else {
                None
            }
        })
        .collect();

    if additional.is_empty() {
        lead.clone()
    } else {
        let mut parts = vec![lead.as_str()];
        parts.extend(additional);
        parts.join(" | ")
    }
}

/// Consolidate an explicit cluster using CALLER-SUPPLIED text.
///
/// The default [`consolidate`] path writes [`extractive_summary`] (every
/// cluster text joined with `" | "`) carrying [`mean_embedding`] — the mean
/// of the members' vectors. Measured on BEAM (2026-08-11): that costs
/// accuracy, and the mechanism is EMBEDDING DILUTION rather than lost
/// content. Nothing is dropped — all N texts survive in the join — but N
/// precise vectors collapse into one average that matches no specific query
/// well, and when it does hit it drags N chunks of text into the answerer's
/// context budget.
///
/// This path exists so a caller can supply a real synthesis (e.g. from a
/// small local model) instead. The crucial difference is not the prose: it
/// is that the new memory is embedded FROM ITS OWN TEXT via the engine's
/// embedder, so the vector describes what the record actually says.
///
/// Bookkeeping is identical to [`consolidate`] — the same entity transfer,
/// `consolidation_members` CRDT rows, source marking, and oplog entry — so
/// the two paths cannot drift. The caller owns only the text.
///
/// `embedding`: `None` embeds `text` with the ENGINE's embedder. Callers
/// whose embedder lives outside the engine (the Python binding's
/// `set_embedder` path, where the engine itself has none) pass the vector
/// they computed for `text`. Either way the vector describes THIS TEXT —
/// that is the contract, and it is what distinguishes this path from the
/// cluster-mean default.
///
/// Refuses an empty cluster, unknown rids, and members already consolidated
/// (double-consolidating would orphan the first consolidation's members).
///
/// The `metadata.consolidation = "never"` opt-out does NOT apply here: it
/// governs the automatic similarity scan, and an explicit call naming the
/// rids is the caller's own instruction, so it still merges an opted-out
/// record.
pub fn consolidate_cluster(
    db: &YantrikDB,
    source_rids: &[String],
    text: &str,
    embedding: Option<&[f32]>,
) -> Result<serde_json::Value> {
    consolidate_cluster_with(db, source_rids, text, embedding.into())
}

/// [`consolidate_cluster`] with the vector's source named (see
/// [`SummaryVector`]).
pub fn consolidate_cluster_with(
    db: &YantrikDB,
    source_rids: &[String],
    text: &str,
    embedding: SummaryVector<'_>,
) -> Result<serde_json::Value> {
    if source_rids.is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "consolidate_cluster: source_rids is empty".into(),
        ));
    }
    if text.trim().is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "consolidate_cluster: text is empty — the caller owns the synthesis".into(),
        ));
    }
    if let SummaryVector::Explicit(v) = embedding {
        crate::validate::validate_embedding("consolidate_cluster", v, db.embedding_dim())?;
    }
    let members = load_cluster_members(db, source_rids)?;
    commit_consolidation(db, &members, text, embedding.into(), false, None, None)
}

/// Store a synthesis of `source_rids` BESIDE them, leaving every source live.
///
/// # Why this exists
///
/// `consolidate_cluster` retires its sources: it sets
/// `consolidation_status = 'consolidated'` (which the default recall filter
/// excludes) and multiplies their importance by 0.3. That is correct when the
/// synthesis is meant to REPLACE detail, and destructive when it is not.
///
/// Measured on BEAM 100k, the replacing form bought +18.8pp on abstention and
/// +16.8pp on temporal_reasoning — the two categories where noise hurts — and
/// cost -21.6 on summarization and -17.5 on preference_following, because the
/// verbatim detail those need had been hidden. Net -6.2pp, which is why the
/// whole mechanism was written off as churn rather than as mis-scoped.
///
/// # Why an ADDITIVE synthesis is worth storing at all
///
/// Reading BEAM's per-nugget judgments shows 26% of all lost points sit on
/// abstract topic labels — 'Initial project setup', 'Integration test
/// coverage' — and NONE of those strings occurs anywhere in 12.4M characters
/// of the stored conversations. They are abstractions over a span of turns,
/// not quotes. No retrieval policy can ever surface a phrase that was never
/// written; the abstraction has to be SYNTHESISED and stored. This is the
/// write-side half of that, and keeping the sources live is what separates it
/// from the version that already failed.
pub fn summarize_cluster(
    db: &YantrikDB,
    source_rids: &[String],
    text: &str,
    embedding: Option<&[f32]>,
) -> Result<serde_json::Value> {
    summarize_cluster_impl(db, source_rids, text, embedding.into(), None)
}

fn summarize_cluster_impl(
    db: &YantrikDB,
    source_rids: &[String],
    text: &str,
    embedding: SummaryVector<'_>,
    idempotency_key: Option<&str>,
) -> Result<serde_json::Value> {
    if source_rids.is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "summarize_cluster: source_rids is empty".into(),
        ));
    }
    if text.trim().is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "summarize_cluster: text is empty — the caller owns the synthesis".into(),
        ));
    }
    if let SummaryVector::Explicit(v) = embedding {
        crate::validate::validate_embedding("summarize_cluster", v, db.embedding_dim())?;
    }
    let members = load_cluster_members(db, source_rids)?;
    commit_consolidation(
        db,
        &members,
        text,
        embedding.into(),
        true,
        None,
        idempotency_key,
    )
}

struct SynthesisWrite<'a> {
    axis: &'a str,
    granularity: &'a str,
    metadata: &'a serde_json::Value,
    idempotency_key: &'a str,
}

fn build_synthesis_admission(
    db: &YantrikDB,
    cluster: &[MemoryWithEmbedding],
    write: &SynthesisWrite<'_>,
) -> Result<SynthesisAdmission> {
    let namespace = cluster
        .first()
        .map(|memory| memory.namespace.as_str())
        .unwrap_or("default");
    let conn = db.conn();
    let current_revision = |rid: &str| -> Result<i64> {
        Ok(conn.query_row(
            "SELECT COALESCE(MAX(revision_num), 0) FROM record_revisions WHERE rid = ?1",
            rusqlite::params![rid],
            |row| row.get(0),
        )?)
    };
    let mut closure: BTreeMap<String, SynthesisDependency> = BTreeMap::new();

    for direct in cluster {
        let state: Option<String> = conn.query_row(
            "SELECT synthesis_state FROM memories WHERE rid = ?1",
            rusqlite::params![&direct.rid],
            |row| row.get(0),
        )?;
        if state.as_deref().is_some_and(|state| state != "verified") {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "record_synthesis: direct source {} has synthesis_state {:?}",
                direct.rid, state
            )));
        }
        closure.insert(
            direct.rid.clone(),
            SynthesisDependency {
                source_rid: direct.rid.clone(),
                source_revision_num: current_revision(&direct.rid)?,
                is_direct: true,
            },
        );

        let inherited: Vec<SynthesisDependency> = {
            let mut stmt = conn.prepare(
                "SELECT source_rid, source_revision_num, namespace \
                 FROM synthesis_dependencies WHERE synthesis_rid = ?1 \
                 ORDER BY source_rid",
            )?;
            let rows = stmt.query_map(rusqlite::params![&direct.rid], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?;
            let mut dependencies = Vec::new();
            for row in rows {
                let (source_rid, source_revision_num, dependency_namespace) = row?;
                if dependency_namespace != namespace {
                    return Err(crate::error::YantrikDbError::InvalidInput(format!(
                        "record_synthesis: inherited source {source_rid} crosses namespace boundary"
                    )));
                }
                let (status, actual_namespace): (String, String) = conn.query_row(
                    "SELECT consolidation_status, namespace FROM memories WHERE rid = ?1",
                    rusqlite::params![&source_rid],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                let observed_revision = current_revision(&source_rid)?;
                if status != "active"
                    || actual_namespace != namespace
                    || observed_revision != source_revision_num
                {
                    return Err(crate::error::YantrikDbError::InvalidInput(format!(
                        "record_synthesis: inherited source {source_rid} is no longer valid"
                    )));
                }
                dependencies.push(SynthesisDependency {
                    source_rid,
                    source_revision_num,
                    is_direct: false,
                });
            }
            dependencies
        };
        if state.is_some() && inherited.is_empty() {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "record_synthesis: synthesized source {} has no authoritative dependencies",
                direct.rid
            )));
        }
        for dependency in inherited {
            closure
                .entry(dependency.source_rid.clone())
                .and_modify(|existing| {
                    existing.is_direct |= dependency.is_direct;
                })
                .or_insert(dependency);
        }
    }

    let dependencies: Vec<SynthesisDependency> = closure.into_values().collect();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"yantrikdb:synthesis-evidence:v1\0");
    for dependency in &dependencies {
        hasher.update(dependency.source_rid.as_bytes());
        hasher.update(b"\0");
        hasher.update(&dependency.source_revision_num.to_le_bytes());
    }
    Ok(SynthesisAdmission {
        axis: write.axis.to_string(),
        granularity: write.granularity.to_string(),
        logical_key: write.idempotency_key.to_string(),
        evidence_version: hasher.finalize().to_hex().to_string(),
        dependencies,
    })
}

/// Persist one query-independent synthesized item beside its evidence.
///
/// `axis` names the representation this item belongs to (for example
/// `asked`, `contributed`, `decided`, or `who_said`). Multiple axes may point
/// at the same evidence; recall chooses among them later. `granularity` is
/// either `atomic` or `rollup`, so fine children remain first-class even when
/// a coarser node is also stored.
///
/// The caller must provide a stable `idempotency_key` for the logical item.
/// A retry over identical evidence returns the original record and rejects a
/// changed model output. When the authoritative evidence set changes, the
/// engine writes a new generation and atomically supersedes the older logical
/// generation; syntheses depending on the retired generation are invalidated.
#[allow(clippy::too_many_arguments)]
pub fn record_synthesis(
    db: &YantrikDB,
    source_rids: &[String],
    text: &str,
    embedding: Option<&[f32]>,
    axis: &str,
    granularity: &str,
    metadata: &serde_json::Value,
    idempotency_key: &str,
) -> Result<serde_json::Value> {
    record_synthesis_with(
        db,
        source_rids,
        text,
        embedding.into(),
        axis,
        granularity,
        metadata,
        idempotency_key,
    )
}

/// [`record_synthesis`] with the vector's source named (see
/// [`SummaryVector`]).
#[allow(clippy::too_many_arguments)]
pub fn record_synthesis_with(
    db: &YantrikDB,
    source_rids: &[String],
    text: &str,
    embedding: SummaryVector<'_>,
    axis: &str,
    granularity: &str,
    metadata: &serde_json::Value,
    idempotency_key: &str,
) -> Result<serde_json::Value> {
    if source_rids.is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "record_synthesis: source_rids is empty".into(),
        ));
    }
    if text.trim().is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "record_synthesis: text is empty".into(),
        ));
    }
    let valid_axis = !axis.is_empty()
        && axis.len() <= 64
        && axis
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-');
    if !valid_axis {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "record_synthesis: axis must be 1-64 lowercase ASCII letters, digits, '_' or '-'"
                .into(),
        ));
    }
    if !matches!(granularity, "atomic" | "rollup") {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "record_synthesis: granularity must be 'atomic' or 'rollup'".into(),
        ));
    }
    if !metadata.is_object() && !metadata.is_null() {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "record_synthesis: metadata must be an object or null".into(),
        ));
    }
    if let SummaryVector::Explicit(v) = embedding {
        crate::validate::validate_embedding("record_synthesis", v, db.embedding_dim())?;
    }
    let mut canonical_rids = source_rids.to_vec();
    canonical_rids.sort();
    canonical_rids.dedup();
    let members = load_cluster_members(db, &canonical_rids)?;
    let write = SynthesisWrite {
        axis,
        granularity,
        metadata,
        idempotency_key,
    };
    commit_consolidation(
        db,
        &members,
        text,
        embedding.into(),
        true,
        Some(&write),
        None,
    )
}

/// The factor a REPLACING consolidation multiplies each source's importance
/// by. The demotion SQL in `commit_consolidation` and the replica's
/// `materialize_consolidate` apply it as a literal; this constant is what an
/// INFERRED restore divides by, and a test pins the two together.
pub const CONSOLIDATED_SOURCE_IMPORTANCE_FACTOR: f64 = 0.3;

/// Where a cluster write's (summary's) vector comes from.
#[derive(Clone, Copy)]
pub enum SummaryVector<'a> {
    /// The engine embeds the summary text with its own embedder.
    Engine,
    /// The caller supplied this vector. It is part of the write's
    /// idempotency payload: a keyed retry must pass the same bytes.
    Explicit(&'a [f32]),
    /// The caller's own embedder, called on the summary text only if the
    /// write goes ahead (an idempotent retry returns before it is called).
    /// Digested like [`SummaryVector::Engine`]: the vector is derived from
    /// the text, so a retry is judged on the text and fields the caller
    /// supplied, not on a recomputed vector an embedder may not reproduce
    /// bit for bit. For the Python binding's caller-attached embedder.
    FromText(&'a (dyn Fn(&str) -> Result<Vec<f32>> + Sync)),
}

impl<'a> From<Option<&'a [f32]>> for SummaryVector<'a> {
    fn from(v: Option<&'a [f32]>) -> Self {
        match v {
            Some(v) => SummaryVector::Explicit(v),
            None => SummaryVector::Engine,
        }
    }
}

/// [`summarize_cluster`] / [`summarize_cluster_with_key`] with the vector's
/// source named (see [`SummaryVector`]).
pub fn summarize_cluster_with(
    db: &YantrikDB,
    source_rids: &[String],
    text: &str,
    vector: SummaryVector<'_>,
    idempotency_key: Option<&str>,
) -> Result<serde_json::Value> {
    match idempotency_key {
        Some(key) => {
            if key.trim().is_empty() {
                return Err(crate::error::YantrikDbError::InvalidInput(
                    "summarize_cluster: idempotency_key is empty".into(),
                ));
            }
            let mut canonical = source_rids.to_vec();
            canonical.sort();
            canonical.dedup();
            summarize_cluster_impl(db, &canonical, text, vector, Some(key))
        }
        None => summarize_cluster_impl(db, source_rids, text, vector, None),
    }
}

/// [`summarize_cluster`] with a caller-supplied idempotency key (#291).
///
/// Without a key, two identical calls store two summaries. With one, a retry
/// returns the first summary's rid with `idempotent_replay: true`, and a call
/// that reuses the key with different text or a different source set is
/// rejected instead of silently writing a second record. The source list is
/// canonicalised (sorted, de-duplicated), so a retry may name the sources in
/// any order.
pub fn summarize_cluster_with_key(
    db: &YantrikDB,
    source_rids: &[String],
    text: &str,
    embedding: Option<&[f32]>,
    idempotency_key: &str,
) -> Result<serde_json::Value> {
    if idempotency_key.trim().is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(
            "summarize_cluster: idempotency_key is empty".into(),
        ));
    }
    let mut canonical = source_rids.to_vec();
    canonical.sort();
    canonical.dedup();
    summarize_cluster_impl(
        db,
        &canonical,
        text,
        embedding.into(),
        Some(idempotency_key),
    )
}

/// Undo a REPLACING consolidation: return its sources to recall (#291).
///
/// Every source that `summary_rid` retired (`consolidation_status =
/// 'consolidated'` and `consolidated_into = summary_rid`) goes back to
/// `active` with the importance it had before the demotion. The summary
/// itself is left in place, so the end state is exactly what
/// [`summarize_cluster`] would have written: the synthesis BESIDE its
/// sources. `forget()` the summary as well if it should go too.
/// Membership rows stay, because they are provenance and a set-union CRDT.
///
/// The importance comes from `consolidation_members.prior_importance`,
/// captured at demotion since schema v55. A member consolidated before v55
/// has no stored value. Restoring it would mean dividing its current
/// importance by [`CONSOLIDATED_SOURCE_IMPORTANCE_FACTOR`], which is wrong
/// whenever anything adjusted the importance in between. So the call refuses,
/// writing nothing, unless `allow_inferred` is set. Each restored source
/// reports `basis: "stored"` or `basis: "inferred"`.
///
/// Never touched: members that were forgotten (tombstoned: a restore must not
/// resurrect deleted content), members that are already active (an additive
/// summary, or a second restore call), members since consolidated into a
/// different summary, and members not present on this node. Each is reported
/// under `skipped` with its reason. A second call is therefore a no-op.
pub fn restore_from_consolidation(
    db: &YantrikDB,
    summary_rid: &str,
    allow_inferred: bool,
) -> Result<serde_json::Value> {
    use rusqlite::OptionalExtension;

    struct Member {
        rid: String,
        prior: Option<f64>,
        status: Option<String>,
        into: Option<String>,
        importance: Option<f64>,
    }

    let members: Vec<Member> = {
        let conn = db.conn();
        let exists: Option<String> = conn
            .query_row(
                "SELECT rid FROM memories WHERE rid = ?1",
                rusqlite::params![summary_rid],
                |row| row.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(crate::error::YantrikDbError::NotFound(format!(
                "restore_from_consolidation: no memory {summary_rid}"
            )));
        }
        let mut stmt = conn.prepare(
            "SELECT cm.source_rid, cm.prior_importance, m.consolidation_status, \
                    m.consolidated_into, m.importance \
             FROM consolidation_members cm \
             LEFT JOIN memories m ON m.rid = cm.source_rid \
             WHERE cm.consolidation_rid = ?1 \
             ORDER BY cm.source_rid",
        )?;
        let rows = stmt.query_map(rusqlite::params![summary_rid], |row| {
            Ok(Member {
                rid: row.get(0)?,
                prior: row.get(1)?,
                status: row.get(2)?,
                into: row.get(3)?,
                importance: row.get(4)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()?
    };
    if members.is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(format!(
            "restore_from_consolidation: {summary_rid} is not a consolidation \
             summary (it has no members)"
        )));
    }

    let mut plan: Vec<(String, f64, &'static str)> = Vec::new();
    let mut skipped: Vec<serde_json::Value> = Vec::new();
    let mut unknown: Vec<String> = Vec::new();
    for m in &members {
        let reason = match m.status.as_deref() {
            None => Some("not_present"),
            Some("tombstoned") => Some("forgotten"),
            Some("active") => Some("already_active"),
            Some("consolidated") if m.into.as_deref() != Some(summary_rid) => {
                Some("consolidated_elsewhere")
            }
            Some("consolidated") => None,
            Some(_) => Some("unexpected_status"),
        };
        if let Some(reason) = reason {
            skipped.push(serde_json::json!({"rid": m.rid, "reason": reason}));
            continue;
        }
        match (m.prior, m.importance) {
            (Some(prior), _) => plan.push((m.rid.clone(), prior, "stored")),
            (None, Some(current)) if allow_inferred => plan.push((
                m.rid.clone(),
                (current / CONSOLIDATED_SOURCE_IMPORTANCE_FACTOR).min(1.0),
                "inferred",
            )),
            _ => unknown.push(m.rid.clone()),
        }
    }
    if !unknown.is_empty() {
        return Err(crate::error::YantrikDbError::InvalidInput(format!(
            "restore_from_consolidation: {} of {} sources of {summary_rid} were \
             consolidated before their importance was recorded (schema < v55), \
             so their original value is unknown (first: {}). Nothing was \
             restored. Pass allow_inferred=true to restore them at current \
             importance / {} instead.",
            unknown.len(),
            members.len(),
            unknown[0],
            CONSOLIDATED_SOURCE_IMPORTANCE_FACTOR
        )));
    }

    if !plan.is_empty() {
        let ts = crate::time::now_secs();
        let conn = db.conn();
        let tx = conn.unchecked_transaction()?;
        // Keep only the sources this call actually restored: a concurrent
        // restore (detached since #271) may have planned the same ones, and
        // the guarded UPDATE changes each row once. The rest are reported
        // as already active, as a sequential second call reports them.
        let mut done = Vec::with_capacity(plan.len());
        for (rid, importance, basis) in std::mem::take(&mut plan) {
            let changed = tx.execute(
                "UPDATE memories \
                 SET consolidation_status = 'active', consolidated_into = NULL, \
                     importance = ?1, updated_at = ?2 \
                 WHERE rid = ?3 AND consolidation_status = 'consolidated' \
                   AND consolidated_into = ?4",
                rusqlite::params![importance, ts, rid, summary_rid],
            )?;
            if changed == 1 {
                done.push((rid, importance, basis));
            } else {
                skipped.push(serde_json::json!({"rid": rid, "reason": "already_active"}));
            }
        }
        plan = done;
        tx.commit()?;
        for (rid, importance, _) in &plan {
            db.cache_mark_restored(rid, *importance);
        }
    } // conn lock released before log_op

    let restored: Vec<serde_json::Value> = plan
        .iter()
        .map(|(rid, importance, basis)| {
            serde_json::json!({"rid": rid, "importance": importance, "basis": basis})
        })
        .collect();
    if !restored.is_empty() {
        // Replicas apply the SAME values (see `materialize_consolidation_restore`):
        // each node's own prior is not consulted on apply, so the restored
        // state converges even where a replica never captured a prior.
        db.log_op(
            "consolidation_restore",
            Some(summary_rid),
            &serde_json::json!({"summary_rid": summary_rid, "restored": restored}),
            None,
        )?;
    }
    // No edge retraction here: consolidation writes `DerivedFrom` lineage
    // edges (summary -> source), which carry no correctness claim and do
    // not demote a record in recall, so a restored source needs no unlink
    // to surface again — and the edge stays true (the summary WAS derived
    // from the source) after the restore.
    Ok(serde_json::json!({
        "summary_rid": summary_rid,
        "restored": restored,
        "skipped": skipped,
    }))
}

/// Load the named memories, refusing anything that would make the
/// consolidation incoherent. Shared by [`consolidate_cluster`].
fn load_cluster_members(
    db: &YantrikDB,
    source_rids: &[String],
) -> Result<Vec<MemoryWithEmbedding>> {
    let mut out = Vec::with_capacity(source_rids.len());
    for rid in source_rids {
        let row: Option<(String, String, f64, f64, f64, f64, String, String, String)> = {
            let conn = db.conn();
            conn.query_row(
                "SELECT type, text, created_at, importance, valence, half_life, \
                 metadata, namespace, consolidation_status \
                 FROM memories WHERE rid = ?1",
                rusqlite::params![rid],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                        r.get(8)?,
                    ))
                },
            )
            .optional()?
        };
        let (
            memory_type,
            stored_text,
            created_at,
            importance,
            valence,
            half_life,
            meta,
            ns,
            status,
        ) = row.ok_or_else(|| {
            crate::error::YantrikDbError::NotFound(format!(
                "consolidate_cluster: memory {rid} not found"
            ))
        })?;
        if status != "active" {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "consolidate_cluster: memory {rid} is '{status}', not active — \
                 consolidating it again would orphan the first consolidation's members"
            )));
        }
        // Namespaces are tenant boundaries. A cluster spanning two of them
        // would store its synthesis in the FIRST member's namespace — text
        // synthesized from tenant B's memories, readable by tenant A — and
        // (in the destructive form) retire records in a namespace the
        // caller never named. Refuse the incoherent input instead.
        if let Some(first) = out.first() {
            let first: &MemoryWithEmbedding = first;
            if first.namespace != ns {
                return Err(crate::error::YantrikDbError::InvalidInput(format!(
                    "consolidate_cluster: members span namespaces \
                     ('{}' vs '{}' at {rid}) — a cluster must be \
                     consolidated within one namespace",
                    first.namespace, ns
                )));
            }
        }
        out.push(MemoryWithEmbedding {
            rid: rid.clone(),
            memory_type,
            text: db.decrypt_text(&stored_text)?,
            embedding: Vec::new(), // unused on this path: the text is re-embedded
            created_at,
            importance,
            valence,
            half_life,
            last_access: created_at,
            metadata: serde_json::from_str(&db.decrypt_text(&meta)?)
                .unwrap_or_else(|_| serde_json::json!({})),
            namespace: ns,
        });
    }
    Ok(out)
}

/// Compute the mean embedding of a set of memories.
pub fn mean_embedding(memories: &[MemoryWithEmbedding]) -> Vec<f32> {
    let n = memories.len() as f32;
    let dim = memories[0].embedding.len();
    let mut result = vec![0.0f32; dim];
    for mem in memories {
        for (i, &v) in mem.embedding.iter().enumerate() {
            result[i] += v;
        }
    }
    result.iter_mut().for_each(|v| *v /= n);
    result
}

/// Meta key for a consolidation scan cursor.
///
/// `None` (store-wide) keeps the legacy bare key; `Some(ns)` — including
/// `Some("default")` — uses a per-namespace suffix because the bare key is an
/// offset into the all-namespace scan order and cannot be reused for one
/// namespace (#462).
fn consolidation_scan_offset_key(namespace: Option<&str>) -> std::borrow::Cow<'static, str> {
    match namespace {
        None => std::borrow::Cow::Borrowed(CONSOLIDATION_SCAN_OFFSET_META),
        Some(ns) => std::borrow::Cow::Owned(format!("{CONSOLIDATION_SCAN_OFFSET_META}:{ns}")),
    }
}

/// Find clusters of memories that are candidates for consolidation.
///
/// When `require_entity_overlap` is true, candidate pairs must share at least
/// one entity in `memory_entities` (or have no entities on either side). This
/// prevents cosine-only false merges across distinct named subjects.
pub fn find_consolidation_candidates(
    db: &YantrikDB,
    sim_threshold: f64,
    time_window_days: f64,
    min_cluster_size: usize,
    limit: usize,
    require_entity_overlap: bool,
) -> Result<Vec<Vec<MemoryWithEmbedding>>> {
    find_consolidation_candidates_page(
        db,
        None,
        sim_threshold,
        time_window_days,
        min_cluster_size,
        limit,
        0,
        require_entity_overlap,
    )
    .map(|(clusters, _)| clusters)
}

/// Scan one stable, time-ordered page of consolidation inputs.
///
/// `namespace` restricts the candidate query to one already-normalized
/// namespace when `Some`, or scans all namespaces when `None`.
/// `offset` belongs to the maintenance cursor, while `scan_limit` is the
/// number of new rows examined by this page. A small look-behind keeps
/// clusters that straddle adjacent pages discoverable without preventing the
/// cursor from moving through a large corpus.
#[allow(clippy::too_many_arguments)]
fn find_consolidation_candidates_page(
    db: &YantrikDB,
    namespace: Option<&str>,
    sim_threshold: f64,
    time_window_days: f64,
    min_cluster_size: usize,
    scan_limit: usize,
    offset: usize,
    require_entity_overlap: bool,
) -> Result<(Vec<Vec<MemoryWithEmbedding>>, usize)> {
    if scan_limit == 0 {
        return Ok((Vec::new(), 0));
    }

    let overlap = offset.min(CONSOLIDATION_SCAN_OVERLAP);
    let page_offset = offset - overlap;
    let page_limit = scan_limit.saturating_add(overlap);

    // Phase 1: query rows while holding the conn lock, then drop it.
    // Scope is explicit so the guard CANNOT live across the subsequent
    // calls to db.decrypt_text / db.decrypt_embedding in Phase 2. See
    // CONCURRENCY.md Rule 4: never hold db.conn() across a call taking
    // `&YantrikDB`. decrypt_text/decrypt_embedding don't currently take
    // db.conn(), but a future refactor could, and that silent deadlock
    // would be expensive to find.
    type RawRow = (
        String,
        String,
        String,
        Vec<u8>,
        f64,
        f64,
        f64,
        f64,
        f64,
        String,
        String,
    );
    let raw_rows: Vec<RawRow> = {
        let conn = db.conn();
        let map_row = |row: &rusqlite::Row<'_>| -> rusqlite::Result<RawRow> {
            Ok((
                row.get::<_, String>("rid")?,
                row.get::<_, String>("type")?,
                row.get::<_, String>("text")?,
                row.get::<_, Vec<u8>>("embedding")?,
                row.get::<_, f64>("created_at")?,
                row.get::<_, f64>("importance")?,
                row.get::<_, f64>("valence")?,
                row.get::<_, f64>("half_life")?,
                row.get::<_, f64>("last_access")?,
                row.get::<_, String>("metadata")?,
                row.get::<_, String>("namespace")?,
            ))
        };
        let collected: std::result::Result<Vec<RawRow>, _> = match namespace {
            Some(ns) => {
                let mut stmt = conn.prepare(
                    "SELECT rid, type, text, embedding, created_at, importance, valence, \
                     half_life, last_access, metadata, namespace \
                     FROM memories \
                     WHERE consolidation_status = 'active' \
                     AND storage_tier = 'hot' \
                     AND type IN ('episodic', 'semantic') \
                     AND embedding IS NOT NULL \
                     AND namespace = ?1 \
                     ORDER BY namespace ASC, created_at ASC, rid ASC \
                     LIMIT ?2 OFFSET ?3",
                )?;
                let mapped = stmt.query_map(
                    rusqlite::params![ns, page_limit as i64, page_offset as i64],
                    map_row,
                )?;
                mapped.collect()
            }
            None => {
                let mut stmt = conn.prepare(
                    "SELECT rid, type, text, embedding, created_at, importance, valence, \
                     half_life, last_access, metadata, namespace \
                     FROM memories \
                     WHERE consolidation_status = 'active' \
                     AND storage_tier = 'hot' \
                     AND type IN ('episodic', 'semantic') \
                     AND embedding IS NOT NULL \
                     ORDER BY namespace ASC, created_at ASC, rid ASC \
                     LIMIT ?1 OFFSET ?2",
                )?;
                let mapped = stmt.query_map(
                    rusqlite::params![page_limit as i64, page_offset as i64],
                    map_row,
                )?;
                mapped.collect()
            }
        };
        collected?
    }; // conn, stmt, mapped all dropped here before Phase 2
    let scanned_count = raw_rows.len();

    // Phase 2: decrypt. Safe to call `db.decrypt_*` now because no conn
    // guard is held.
    let memories: Vec<MemoryWithEmbedding> = raw_rows
        .into_iter()
        .map(
            |(
                rid,
                memory_type,
                stored_text,
                stored_emb,
                created_at,
                importance,
                valence,
                half_life,
                last_access,
                stored_meta,
                namespace,
            )| {
                let text = db.decrypt_text(&stored_text)?;
                let meta_str = db.decrypt_text(&stored_meta)?;
                let emb_blob = db.decrypt_embedding(&stored_emb)?;
                Ok(MemoryWithEmbedding {
                    rid,
                    memory_type,
                    text,
                    embedding: crate::compression::decode_embedding_blob(&emb_blob),
                    created_at,
                    importance,
                    valence,
                    half_life,
                    last_access,
                    metadata: serde_json::from_str(&meta_str)
                        .unwrap_or(serde_json::Value::Object(Default::default())),
                    namespace,
                })
            },
        )
        .collect::<Result<Vec<_>>>()?;

    // Derived summaries are OUTPUTS of consolidation, never inputs. A
    // summary is by construction similar to its own still-live sources, so
    // without this filter the next automatic (destructive) pass clusters
    // them together and retires summary AND sources — silently undoing the
    // additive `summarize_cluster` guarantee — and the additive pass
    // re-summarizes its own summaries into churn. Sources alone may still
    // cluster; that is ordinary consolidation.
    let memories: Vec<MemoryWithEmbedding> = memories
        .into_iter()
        .filter(|m| m.metadata.get("consolidated_from").is_none())
        .collect();

    // Load memory→entities map (single query) so the entity-overlap guard
    // can prune false-positive pairs before cosine clustering.
    let entities_by_rid: Option<HashMap<String, HashSet<String>>> = if require_entity_overlap {
        let rids: Vec<String> = memories.iter().map(|m| m.rid.clone()).collect();
        if rids.is_empty() {
            None
        } else {
            let conn = db.conn();
            let placeholders = vec!["?"; rids.len()].join(",");
            let sql = format!(
                "SELECT memory_rid, entity_name FROM memory_entities WHERE memory_rid IN ({})",
                placeholders
            );
            let mut stmt = conn.prepare(&sql)?;
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                rids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let rows = stmt
                .query_map(params_vec.as_slice(), |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let mut map: HashMap<String, HashSet<String>> = HashMap::new();
            for (rid, name) in rows {
                map.entry(rid).or_default().insert(name);
            }
            Some(map)
        }
    } else {
        None
    };

    // Group memories by namespace to prevent cross-namespace consolidation
    let mut by_namespace: HashMap<String, Vec<MemoryWithEmbedding>> = HashMap::new();
    for mem in memories {
        by_namespace
            .entry(mem.namespace.clone())
            .or_default()
            .push(mem);
    }

    let mut result: Vec<Vec<MemoryWithEmbedding>> = Vec::new();
    for (_ns, ns_memories) in by_namespace {
        let cluster_indices = find_clusters(
            &ns_memories,
            entities_by_rid.as_ref(),
            sim_threshold,
            time_window_days,
            min_cluster_size,
            10,
            // A compression gist must never be the cluster's seed (issue #253).
            Some(&compression_gist_cannot_seed),
        );
        for indices in cluster_indices {
            result.push(
                indices
                    .into_iter()
                    .map(|i| ns_memories[i].clone())
                    .collect(),
            );
        }
    }

    result.sort_by(|a, b| {
        let a = &a[0];
        let b = &b[0];
        a.namespace
            .cmp(&b.namespace)
            .then_with(|| a.created_at.total_cmp(&b.created_at))
            .then_with(|| a.rid.cmp(&b.rid))
    });

    Ok((result, scanned_count))
}

/// Run the full consolidation pipeline across all namespaces.
///
/// To restrict consolidation to a single namespace, use [`consolidate_in`].
pub fn consolidate(
    db: &YantrikDB,
    sim_threshold: f64,
    time_window_days: f64,
    min_cluster_size: usize,
    limit: usize,
    require_entity_overlap: bool,
    dry_run: bool,
) -> Result<Vec<serde_json::Value>> {
    consolidate_in(
        db,
        None,
        sim_threshold,
        time_window_days,
        min_cluster_size,
        limit,
        require_entity_overlap,
        dry_run,
    )
}

/// Run the consolidation pipeline, optionally scoped to a single namespace (#462).
///
/// When `namespace` is `Some(ns)`, `ns` is passed through
/// `normalize_namespace` (so `""` / whitespace targets `"default"`, never the
/// whole store). Candidate scanning, eligible-row counting, and the durable
/// scan-offset cursor (`consolidation_scan_offset:{ns}`) are all scoped to
/// that namespace so a tenant pass neither processes foreign namespaces nor
/// perturbs the store-wide `consolidation_scan_offset` cursor.
///
/// When `namespace` is `None`, behaviour is store-wide and uses the bare
/// `consolidation_scan_offset` cursor.
#[allow(clippy::too_many_arguments)]
pub fn consolidate_in(
    db: &YantrikDB,
    namespace: Option<&str>,
    sim_threshold: f64,
    time_window_days: f64,
    min_cluster_size: usize,
    limit: usize,
    require_entity_overlap: bool,
    dry_run: bool,
) -> Result<Vec<serde_json::Value>> {
    if limit == 0 {
        return Ok(Vec::new());
    }

    let namespace = namespace.map(crate::engine::normalize_namespace);
    let offset_key = consolidation_scan_offset_key(namespace);

    // `limit` remains the maximum number of consolidations this call may
    // commit. Candidate discovery gets a wider bounded window so the default
    // limit of five can actually find pairs, and a durable offset prevents
    // every think() call from examining the same first five rows forever.
    let scan_limit = limit
        .saturating_mul(CONSOLIDATION_SCAN_MULTIPLIER)
        .clamp(CONSOLIDATION_SCAN_FLOOR, CONSOLIDATION_SCAN_CEILING);
    let (offset, eligible_count): (usize, usize) = {
        let conn = db.conn();
        let stored_offset = conn
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                [offset_key.as_ref()],
                |row| row.get::<_, String>(0),
            )
            .optional()?
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let count = match namespace {
            Some(ns) => conn.query_row(
                "SELECT COUNT(*) FROM memories \
                 WHERE consolidation_status = 'active' \
                 AND storage_tier = 'hot' \
                 AND type IN ('episodic', 'semantic') \
                 AND embedding IS NOT NULL \
                 AND namespace = ?1",
                [ns],
                |row| row.get::<_, i64>(0),
            )? as usize,
            None => conn.query_row(
                "SELECT COUNT(*) FROM memories \
                 WHERE consolidation_status = 'active' \
                 AND storage_tier = 'hot' \
                 AND type IN ('episodic', 'semantic') \
                 AND embedding IS NOT NULL",
                [],
                |row| row.get::<_, i64>(0),
            )? as usize,
        };
        (stored_offset.min(count), count)
    };

    let (mut clusters, _scanned_count) = find_consolidation_candidates_page(
        db,
        namespace,
        sim_threshold,
        time_window_days,
        min_cluster_size,
        scan_limit,
        offset,
        require_entity_overlap,
    )?;
    clusters.truncate(limit);

    if dry_run {
        return Ok(clusters
            .iter()
            .map(|cluster| {
                serde_json::json!({
                    "cluster_size": cluster.len(),
                    "texts": cluster.iter().map(|m| m.text.clone()).collect::<Vec<_>>(),
                    "preview_summary": extractive_summary(cluster),
                    "source_rids": cluster.iter().map(|m| m.rid.clone()).collect::<Vec<_>>(),
                })
            })
            .collect());
    }

    let mut results = Vec::new();
    for cluster in &clusters {
        // The default path keeps its historical behaviour: extractive join
        // carrying the cluster's MEAN embedding. `consolidate_cluster` is the
        // opt-in alternative for callers supplying their own synthesis.
        let summary_text = extractive_summary(cluster);
        let mean_emb = mean_embedding(cluster);
        results.push(commit_consolidation(
            db,
            cluster,
            &summary_text,
            ClusterVector::Explicit(mean_emb),
            false,
            None,
            None,
        )?);
    }

    let next_offset = if offset.saturating_add(scan_limit) >= eligible_count {
        0
    } else {
        offset + scan_limit
    };
    db.conn().execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
        rusqlite::params![offset_key.as_ref(), next_offset.to_string()],
    )?;

    Ok(results)
}

/// Write one consolidated memory for `cluster` and retire its members.
///
/// THE single place consolidation bookkeeping lives, so the default
/// (extractive + mean-embedding) and caller-supplied paths cannot drift:
/// entity transfer, `consolidation_members` CRDT rows, source marking with
/// importance decay, scoring-cache invalidation, and the oplog entry.
///
/// `embedding`: `Some(v)` uses the caller's vector (the default path passes
/// the cluster mean, preserving historical behaviour). `None` embeds
/// `summary_text` with the engine's embedder — which is the point of the
/// caller-supplied path, since a vector derived from the actual text
/// retrieves for what the record says rather than for a cluster average.
/// [`SummaryVector`], owned where the vector is (the default consolidate
/// pass computes a mean vector it owns).
enum ClusterVector<'a> {
    Engine,
    Explicit(Vec<f32>),
    FromText(&'a (dyn Fn(&str) -> Result<Vec<f32>> + Sync)),
}

impl<'a> From<SummaryVector<'a>> for ClusterVector<'a> {
    fn from(v: SummaryVector<'a>) -> Self {
        match v {
            SummaryVector::Engine => ClusterVector::Engine,
            SummaryVector::Explicit(v) => ClusterVector::Explicit(v.to_vec()),
            SummaryVector::FromText(f) => ClusterVector::FromText(f),
        }
    }
}

impl From<Option<Vec<f32>>> for ClusterVector<'_> {
    fn from(v: Option<Vec<f32>>) -> Self {
        match v {
            Some(v) => ClusterVector::Explicit(v),
            None => ClusterVector::Engine,
        }
    }
}

fn commit_consolidation(
    db: &YantrikDB,
    cluster: &[MemoryWithEmbedding],
    summary_text: &str,
    embedding: ClusterVector<'_>,
    // ADDITIVE mode keeps the sources fully live: the synthesis is stored
    // beside them rather than over them. See `summarize_cluster`.
    additive: bool,
    synthesis: Option<&SynthesisWrite<'_>>,
    // #291: a caller-supplied key for `summarize_cluster_with_key`. A typed
    // synthesis derives its own key from its admission and never passes one.
    caller_key: Option<&str>,
) -> Result<serde_json::Value> {
    // Namespaces are tenant boundaries, and this is the single place a
    // consolidation is written — every path that commits one funnels
    // through here. The candidate scan groups by namespace and
    // `load_cluster_members` refuses a mixed rid list, but the invariant
    // belongs at the chokepoint too (issue #242): a caller that builds
    // its cluster any other way must not be able to store one tenant's
    // synthesis in another tenant's namespace, retiring records it never
    // named. Without this check the consolidated record silently takes
    // the FIRST member's namespace.
    if let Some(first) = cluster.first() {
        if let Some(other) = cluster.iter().find(|m| m.namespace != first.namespace) {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "commit_consolidation: members span namespaces \
                 ('{}' vs '{}' at {}) — a cluster must be \
                 consolidated within one namespace",
                first.namespace, other.namespace, other.rid
            )));
        }
    }

    let ts = crate::time::now_secs();
    {
        let source_rids: Vec<String> = cluster.iter().map(|m| m.rid.clone()).collect();

        // 3. Aggregate importance
        let max_importance = cluster.iter().map(|m| m.importance).fold(0.0f64, f64::max);
        let consolidated_importance = (max_importance * 1.1).min(1.0);

        // Mean valence
        let mean_valence: f64 =
            cluster.iter().map(|m| m.valence).sum::<f64>() / cluster.len() as f64;

        // Longer half-life for consolidated memories
        let max_half_life = cluster.iter().map(|m| m.half_life).fold(0.0f64, f64::max);
        let consolidated_half_life = max_half_life * 1.5;

        let cluster_namespace = cluster
            .first()
            .map(|m| m.namespace.as_str())
            .unwrap_or("default");

        let admission = synthesis
            .map(|write| build_synthesis_admission(db, cluster, write))
            .transpose()?;
        let effective_idempotency_key = admission
            .as_ref()
            .map(|admission| {
                format!(
                    "{}:evidence-v1:{}",
                    admission.logical_key, admission.evidence_version
                )
            })
            .or_else(|| caller_key.map(|key| format!("summarize-v1:{key}")));

        // Availability time is the newest evidence member. The synthesis
        // must not appear in recall_as_of before all evidence it depends on
        // existed. First mention is a separate clock in metadata; collapsing
        // the two either leaks future evidence or misorders the item.
        let cluster_span_end = cluster
            .iter()
            .map(|m| m.created_at)
            .fold(f64::NEG_INFINITY, f64::max);
        let (first_mention_at, evidence_span_end_at, evidence_ids) =
            if let Some(admission) = &admission {
                let conn = db.conn();
                let mut first = f64::INFINITY;
                let mut last = f64::NEG_INFINITY;
                let mut ids = Vec::with_capacity(admission.dependencies.len());
                for dependency in &admission.dependencies {
                    let (created_at, synthesis_state): (f64, Option<String>) = conn.query_row(
                        "SELECT created_at, synthesis_state FROM memories WHERE rid = ?1",
                        rusqlite::params![&dependency.source_rid],
                        |row| Ok((row.get(0)?, row.get(1)?)),
                    )?;
                    first = first.min(created_at);
                    last = last.max(created_at);
                    if synthesis_state.is_none() {
                        ids.push(dependency.source_rid.clone());
                    }
                }
                (first, last, ids)
            } else {
                let first = cluster
                    .iter()
                    .map(|m| {
                        m.metadata
                            .get("first_mention_at")
                            .and_then(serde_json::Value::as_f64)
                            .filter(|v| v.is_finite())
                            .unwrap_or(m.created_at)
                    })
                    .fold(f64::INFINITY, f64::min);
                let last = cluster
                    .iter()
                    .map(|m| {
                        m.metadata
                            .get("evidence_span_end_at")
                            .and_then(serde_json::Value::as_f64)
                            .filter(|v| v.is_finite())
                            .unwrap_or(m.created_at)
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut ids: Vec<String> = cluster.iter().map(|m| m.rid.clone()).collect();
                ids.sort();
                ids.dedup();
                (first, last, ids)
            };
        let span_end = if admission.is_some() {
            evidence_span_end_at
        } else {
            cluster_span_end
        };
        let summary_created_at = span_end.is_finite().then_some(span_end);

        // Caller metadata is additive. Reserved provenance and clock fields
        // are engine-owned so a synthesis cannot claim evidence it was not
        // actually linked to or move its first-mention/availability clocks.
        let mut meta = synthesis
            .map(|s| s.metadata.clone())
            .filter(serde_json::Value::is_object)
            .unwrap_or_else(|| serde_json::json!({}));
        let meta_obj = meta
            .as_object_mut()
            .expect("record_synthesis normalized metadata to an object");
        let source_provenance: Vec<serde_json::Value> = source_rids
            .iter()
            .map(|source_rid| {
                let source: String = db.conn().query_row(
                    "SELECT source FROM memories WHERE rid = ?1",
                    rusqlite::params![source_rid],
                    |row| row.get(0),
                )?;
                Ok(serde_json::json!({"rid": source_rid, "source": source}))
            })
            .collect::<Result<Vec<_>>>()?;
        meta_obj.insert(
            "source_provenance".into(),
            serde_json::json!(source_provenance),
        );
        meta_obj.insert("consolidated_from".into(), serde_json::json!(source_rids));
        meta_obj.insert("evidence_ids".into(), serde_json::json!(evidence_ids));
        meta_obj.insert("cluster_size".into(), serde_json::json!(cluster.len()));
        meta_obj.insert(
            "first_mention_at".into(),
            serde_json::json!(first_mention_at),
        );
        meta_obj.insert(
            "evidence_span_end_at".into(),
            serde_json::json!(evidence_span_end_at),
        );
        if let Some(s) = synthesis {
            meta_obj.insert(
                "synthesis_kind".into(),
                serde_json::json!("multi_axis_item"),
            );
            meta_obj.insert("synthesis_axis".into(), serde_json::json!(s.axis));
            meta_obj.insert("granularity".into(), serde_json::json!(s.granularity));
            meta_obj.insert("synthesis_version".into(), serde_json::json!(1));
            meta_obj.insert("synthesis_available_at".into(), serde_json::json!(span_end));
            let admission = admission
                .as_ref()
                .expect("synthesis write always builds an admission descriptor");
            meta_obj.insert(
                "synthesis_logical_key".into(),
                serde_json::json!(admission.logical_key),
            );
            meta_obj.insert(
                "synthesis_evidence_version".into(),
                serde_json::json!(admission.evidence_version),
            );
        } else {
            // Legacy unkeyed consolidation keeps its maintenance timestamp.
            // Keyed synthesis omits wall time because metadata participates in
            // the idempotency digest and must be byte-stable across retries.
            // A caller-keyed summary omits it for the same reason.
            if caller_key.is_none() {
                meta_obj.insert("consolidation_time".into(), serde_json::json!(ts));
            }
        }

        let idempotency_key = effective_idempotency_key.as_deref();
        let preexisting: Option<(String, String)> = if let Some(key) = idempotency_key {
            db.conn()
                .query_row(
                    "SELECT rid, source FROM memories \
                     WHERE origin_actor = ?1 AND namespace = ?2 \
                       AND idempotency_key = ?3 LIMIT 1",
                    rusqlite::params![db.actor_id(), cluster_namespace, key],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?
        } else {
            None
        };
        // #388: every row a consolidation writes holds the consolidating
        // caller's text (often an LLM's), never a user turn, so it is stamped
        // `inference`. Typed syntheses always were; plain summaries used to be
        // `user`, which let a summary pass as something the user said.
        // A retry of a keyed write replays the source its stored row carries:
        // the source is part of the idempotency digest, so a summary keyed
        // before this change (stored `user`) would otherwise turn an honest
        // retry into an IdempotencyConflict. Stored rows are not migrated.
        let record_source: &str = match &preexisting {
            Some((_, stored_source)) => stored_source.as_str(),
            None => "inference",
        };
        let preexisting_rid: Option<String> = preexisting.as_ref().map(|(rid, _)| rid.clone());

        // The vector the FromText embedder produced for the summary text
        // (the longest text it is asked to embed; chunk windows are
        // shorter), kept for the oplog's embedding hash below.
        let from_text_vector: parking_lot::Mutex<(usize, Option<Vec<f32>>)> =
            parking_lot::Mutex::new((0, None));
        let consolidated_rid = match &embedding {
            ClusterVector::FromText(embed) => {
                let capturing = |t: &str| -> Result<Vec<f32>> {
                    let v = embed(t)?;
                    let mut kept = from_text_vector.lock();
                    if t.len() >= kept.0 {
                        *kept = (t.len(), Some(v.clone()));
                    }
                    Ok(v)
                };
                db.record_text_embedded_by_sync_only(
                    summary_text,
                    "semantic",
                    consolidated_importance,
                    mean_valence,
                    consolidated_half_life,
                    &meta,
                    cluster_namespace,
                    0.8,
                    "general",
                    record_source,
                    None,
                    idempotency_key,
                    summary_created_at,
                    admission.as_ref(),
                    crate::payload_digest::PayloadVariant::Consolidation,
                    &capturing,
                )?
            }
            ClusterVector::Explicit(emb) => db.record_with_idempotency_sync_only(
                summary_text,
                "semantic",
                consolidated_importance,
                mean_valence,
                consolidated_half_life,
                &meta,
                emb,
                cluster_namespace,
                0.8,
                "general",
                record_source,
                None,
                idempotency_key,
                summary_created_at,
                admission.as_ref(),
                crate::payload_digest::PayloadVariant::Consolidation,
            )?,
            // Engine-embedded: the vector comes from the synthesis itself.
            ClusterVector::Engine => db.record_text_with_idempotency_sync_only(
                summary_text,
                "semantic",
                consolidated_importance,
                mean_valence,
                consolidated_half_life,
                &meta,
                cluster_namespace,
                0.8,
                "general",
                record_source,
                None,
                idempotency_key,
                summary_created_at,
                admission.as_ref(),
                crate::payload_digest::PayloadVariant::Consolidation,
            )?,
        };

        // The record call above is still required on a retry: it verifies the
        // canonical payload digest and rejects a changed model output under
        // the same logical key. Once that succeeds, every remaining side
        // effect was already committed by the first attempt.
        if let Some(existing) = preexisting_rid {
            debug_assert_eq!(existing, consolidated_rid);
            return Ok(serde_json::json!({
                "consolidated_rid": consolidated_rid,
                "source_rids": source_rids,
                "evidence_ids": evidence_ids,
                "cluster_size": cluster.len(),
                "summary": summary_text,
                "importance": consolidated_importance,
                "embedded_from_text": !matches!(embedding, ClusterVector::Explicit(_)),
                "first_mention_at": first_mention_at,
                "evidence_span_end_at": evidence_span_end_at,
                "synthesis_logical_key": admission.as_ref().map(|a| &a.logical_key),
                "synthesis_evidence_version": admission.as_ref().map(|a| &a.evidence_version),
                "idempotent_replay": true,
            }));
        }

        // 5. Transfer entity relationships
        let mut all_entities = std::collections::HashSet::new();
        for mem in cluster {
            let edges = db.get_edges(&mem.rid)?;
            for edge in &edges {
                all_entities.insert(edge.src.clone());
                all_entities.insert(edge.dst.clone());
                if edge.src == mem.rid {
                    db.relate(&consolidated_rid, &edge.dst, &edge.rel_type, edge.weight)?;
                } else if edge.dst == mem.rid {
                    db.relate(&edge.src, &consolidated_rid, &edge.rel_type, edge.weight)?;
                }
            }
        }

        // 6. Insert consolidation_members (set-union CRDT), write the
        // lineage edges, and mark sources
        {
            let conn = db.conn();
            let hlc_ts = db.tick_hlc();
            let hlc_bytes = hlc_ts.to_bytes().to_vec();
            let actor_id = db.actor_id().to_string();

            for source_rid in &source_rids {
                // Lineage edge (summary -> source), destructive mode only.
                // `DerivedFrom`, never `Supersedes`: a summary is not a
                // newer value of its sources, so it must not pass the
                // single-successor gate (a source already superseded by
                // another record failed the whole commit here, after the
                // summary row had landed, and every retry added another
                // orphan summary) and must not demote the source in
                // recall. Written through the internal link path, on this
                // same connection, in the same pass as the membership row
                // below: no `caller_used` ranking labels, no gate, and the
                // edge commits with the membership it belongs to.
                // `consolidation_members` and `metadata.consolidated_from`
                // carry the same lineage for readers that do not walk
                // edges.
                if !additive {
                    db.link_on(
                        &conn,
                        &consolidated_rid,
                        &RecordLink {
                            target_rid: source_rid.clone(),
                            link_type: LinkType::DerivedFrom,
                        },
                    )?;
                }
                conn.execute(
                    "INSERT OR IGNORE INTO consolidation_members \
                     (consolidation_rid, source_rid, hlc, actor_id) \
                     VALUES (?1, ?2, ?3, ?4)",
                    rusqlite::params![consolidated_rid, source_rid, hlc_bytes, actor_id],
                )?;

                // ADDITIVE mode stops here: membership is recorded for
                // provenance, but the source keeps its status and its
                // importance. Marking it 'consolidated' would remove it from
                // every default recall (the filter admits only 'active'
                // unless include_consolidated), and the 0.3x importance
                // demotes it even when it is included. That pair is what made
                // consolidation destructive: measured on BEAM it bought
                // +18.8pp on abstention and +16.8pp on temporal_reasoning
                // while costing -21.6 on summarization and -17.5 on
                // preference_following, because the verbatim detail those
                // categories need had been hidden.
                if additive {
                    continue;
                }
                // #291: record the value the demotion below replaces, on the
                // membership row, BEFORE the update. Without it a restore
                // could only divide by 0.3 and hope nothing else had touched
                // the importance since. `IS NULL` keeps a re-applied
                // consolidation from overwriting the first capture with an
                // already-demoted value.
                conn.execute(
                    "UPDATE consolidation_members \
                     SET prior_importance = \
                         (SELECT importance FROM memories WHERE rid = ?2) \
                     WHERE consolidation_rid = ?1 AND source_rid = ?2 \
                       AND prior_importance IS NULL",
                    rusqlite::params![consolidated_rid, source_rid],
                )?;
                conn.execute(
                    "UPDATE memories \
                     SET consolidation_status = 'consolidated', \
                         consolidated_into = ?1, \
                         updated_at = ?2, \
                         importance = importance * 0.3 \
                     WHERE rid = ?3",
                    rusqlite::params![consolidated_rid, ts, source_rid],
                )?;
                // Update scoring cache: mark as consolidated, reduce importance
                db.cache_mark_consolidated(source_rid, 0.3);
            }
        } // conn lock released before log_op

        // 7. Log the operation
        let logged_emb = match &embedding {
            ClusterVector::Explicit(v) => v.clone(),
            ClusterVector::FromText(_) => from_text_vector.lock().1.clone().unwrap_or_default(),
            // Engine-embedded path: hash the stored vector so the oplog entry
            // still identifies what was written.
            ClusterVector::Engine => db.embed(summary_text).unwrap_or_default(),
        };
        let emb_hash = blake3::hash(&serialize_f32(&logged_emb))
            .as_bytes()
            .to_vec();
        db.log_op(
            "consolidate",
            Some(&consolidated_rid),
            &serde_json::json!({
                "consolidated_rid": consolidated_rid,
                "source_rids": source_rids,
                "cluster_size": cluster.len(),
                "text": summary_text,
                "importance": consolidated_importance,
                "valence": mean_valence,
                "half_life": consolidated_half_life,
                "metadata": meta,
                "idempotency_key": idempotency_key,
                "synthesis": admission,
                "additive": additive,
                "record_source": record_source,
                "summary_preview": &summary_text[..summary_text.floor_char_boundary(200)],
            }),
            Some(&emb_hash),
        )?;

        Ok(serde_json::json!({
            "consolidated_rid": consolidated_rid,
            "source_rids": source_rids,
            "evidence_ids": evidence_ids,
            "cluster_size": cluster.len(),
            "summary": summary_text,
            "importance": consolidated_importance,
            "entities_linked": all_entities.len(),
            "embedded_from_text": !matches!(embedding, ClusterVector::Explicit(_)),
            "first_mention_at": first_mention_at,
            "evidence_span_end_at": evidence_span_end_at,
            "idempotent_replay": false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// find_clusters must cluster by POSITION in the time order, not by raw
    /// index value. Before 2026-08-15 the `j <= i` pair-filter compared
    /// index VALUES, so on a corpus where created_at != insertion order
    /// (here: reverse) every cluster collapsed to a singleton — the bug
    /// that made mine_topic_clusters return zero topics for real data.
    #[test]
    fn clusters_by_time_position_not_index_value() {
        // Five identical embeddings (all similar), created_at DESCENDING by
        // index — the reverse permutation that fired the bug.
        let emb = vec![1.0f32, 0.0, 0.0, 0.0];
        let mems: Vec<MemoryWithEmbedding> = (0..5)
            .map(|i| MemoryWithEmbedding {
                rid: format!("m{i}"),
                memory_type: "episodic".to_string(),
                text: format!("note {i}"),
                embedding: emb.clone(),
                created_at: 500.0 - i as f64 * 100.0,
                importance: 0.5,
                valence: 0.0,
                half_life: 604800.0,
                last_access: 0.0,
                metadata: serde_json::Value::Null,
                namespace: "default".to_string(),
            })
            .collect();
        let clusters = find_clusters(&mems, None, 0.9, f64::MAX, 2, 100, None);
        // All five are mutually similar and within the window → ONE cluster
        // of all five. The bug produced five singletons (returned as none,
        // since min_cluster_size=2).
        assert_eq!(clusters.len(), 1, "expected one cluster, got {clusters:?}");
        assert_eq!(clusters[0].len(), 5, "all five records must cluster");
    }

    use super::*;

    #[test]
    fn cosine_similarity_guards_nan_and_zero_norms() {
        // Issue #62 defect B: the pre-#60 `== 0.0` guard let NaN norms
        // through and returned NaN. Degenerate vectors must degrade to a
        // finite 0.0 similarity instead.
        let nan_vec = vec![f32::NAN, 1.0, 0.0];
        let finite = vec![1.0f32, 0.0, 0.0];
        let zero = vec![0.0f32, 0.0, 0.0];

        let s = cosine_similarity(&nan_vec, &finite);
        assert!(s.is_finite(), "NaN vector must not yield NaN similarity");
        assert_eq!(s, 0.0);
        assert_eq!(cosine_similarity(&finite, &nan_vec), 0.0);
        assert_eq!(cosine_similarity(&zero, &finite), 0.0);
        assert!((cosine_similarity(&finite, &finite) - 1.0).abs() < 1e-9);
    }

    fn make_mem(
        rid: &str,
        text: &str,
        embedding: Vec<f32>,
        created_at: f64,
        importance: f64,
    ) -> MemoryWithEmbedding {
        MemoryWithEmbedding {
            rid: rid.to_string(),
            memory_type: "episodic".to_string(),
            text: text.to_string(),
            embedding,
            created_at,
            importance,
            valence: 0.0,
            half_life: 604800.0,
            last_access: created_at,
            metadata: serde_json::json!({}),
            namespace: "default".to_string(),
        }
    }

    fn make_mem_with_meta(
        rid: &str,
        text: &str,
        embedding: Vec<f32>,
        created_at: f64,
        importance: f64,
        metadata: serde_json::Value,
    ) -> MemoryWithEmbedding {
        MemoryWithEmbedding {
            metadata,
            ..make_mem(rid, text, embedding, created_at, importance)
        }
    }

    #[test]
    fn consolidation_never_records_do_not_cluster_on_cosine_similarity_alone() {
        let vec = vec![1.0f32, 0.0, 0.0, 0.0];
        let mems = vec![
            make_mem_with_meta(
                "opted-out-a",
                "A record that must never be similarity-consolidated",
                vec.clone(),
                1.0,
                0.8,
                serde_json::json!({"consolidation": "never"}),
            ),
            make_mem_with_meta(
                "opted-out-b",
                "Another opted-out record with the same wording",
                vec.clone(),
                2.0,
                0.8,
                serde_json::json!({"consolidation": "never"}),
            ),
        ];
        assert_eq!(
            cosine_similarity(&mems[0].embedding, &mems[1].embedding),
            1.0
        );
        assert!(find_clusters(&mems, None, 0.9, 7.0, 2, 10, None).is_empty());

        // No alias: neither a `record_class` value nor
        // `metadata.source == "correction"` opts a record out. Those keys
        // are caller vocabulary and the provenance mechanism axis; the
        // engine interprets only `metadata.consolidation`.
        let alias_mems = vec![
            make_mem_with_meta(
                "ruling-a",
                "A governance ruling with the standard house wording",
                vec.clone(),
                1.0,
                0.8,
                serde_json::json!({"record_class": "ruling"}),
            ),
            make_mem_with_meta(
                "ruling-b",
                "A different governance ruling with the same standard house wording",
                vec,
                2.0,
                0.8,
                serde_json::json!({"source": "correction"}),
            ),
        ];
        assert!(
            !find_clusters(&alias_mems, None, 0.9, 7.0, 2, 10, None).is_empty(),
            "record_class/source must not act as a consolidation opt-out"
        );
    }

    /// Issue #253. A compression gist (`pre_compression=true`) is written at
    /// `importance=0.75` and is a union of everything it summarises, so it is
    /// embedding-close to almost every record in its namespace. When it is the
    /// EARLIEST record in the window it becomes the cluster seed and absorbs
    /// unrelated records — and because it also holds the highest importance, the
    /// consolidated record takes the gist's text as its lead.
    ///
    /// The gist must stay eligible as a cluster MEMBER but must never be the
    /// SEED. This test fails without `seed_excluded`.
    #[test]
    fn test_find_clusters_pre_compression_gist_is_never_the_seed() {
        let now = 1_000_000.0;
        // The magnet: earliest, highest importance, similar to both facts.
        let gist = make_mem_with_meta(
            "gist",
            "[compression-summary, 50 turns] intent: ...",
            vec![1.0, 0.0, 0.0, 0.0],
            now,
            0.75,
            serde_json::json!({"pre_compression": true, "source": "compression_summary"}),
        );
        // Two records on unrelated topics that are similar to each other (so
        // they legitimately cluster) and, like everything else, to the gist.
        let fact1 = make_mem(
            "fact1",
            "Bitwarden BSM details",
            vec![0.95, 0.05, 0.0, 0.0],
            now + 100.0,
            0.6,
        );
        let fact2 = make_mem(
            "fact2",
            "DPI community tools",
            vec![0.90, 0.10, 0.0, 0.0],
            now + 200.0,
            0.6,
        );
        let mems = vec![gist, fact1, fact2];

        // Baseline: the magnet reproduces. The gist seeds and absorbs both.
        let today = find_clusters(&mems, None, 0.9, 7.0, 2, 10, None);
        assert_eq!(today.len(), 1, "baseline: the magnet must reproduce");
        assert_eq!(
            today[0][0], 0,
            "baseline: the gist is the seed (cluster[0] is always the seed)"
        );

        // With the exclusion: the facts still cluster, the gist does not seed.
        let fixed = find_clusters(
            &mems,
            None,
            0.9,
            7.0,
            2,
            10,
            Some(&compression_gist_cannot_seed),
        );
        assert_eq!(fixed.len(), 1, "the two facts still cluster on their own");
        assert_eq!(
            fixed[0],
            vec![1, 2],
            "facts cluster together, gist is not the seed"
        );
    }

    /// The exclusion is SEED-ONLY. A gist that is not the earliest record must
    /// still be able to join the cluster a real record seeds — a full filter
    /// (excluding gists from the candidate scan as well) would fail here.
    #[test]
    fn test_find_clusters_pre_compression_gist_can_still_be_a_member() {
        let now = 1_000_000.0;
        let fact1 = make_mem(
            "fact1",
            "Bitwarden BSM details",
            vec![0.95, 0.05, 0.0, 0.0],
            now,
            0.6,
        );
        let fact2 = make_mem(
            "fact2",
            "DPI community tools",
            vec![0.90, 0.10, 0.0, 0.0],
            now + 100.0,
            0.6,
        );
        // The gist is the NEWEST record here, so it is a candidate member.
        let gist = make_mem_with_meta(
            "gist",
            "[compression-summary, 50 turns] intent: ...",
            vec![1.0, 0.0, 0.0, 0.0],
            now + 200.0,
            0.75,
            serde_json::json!({"pre_compression": true}),
        );
        let mems = vec![fact1, fact2, gist];

        let clusters = find_clusters(
            &mems,
            None,
            0.9,
            7.0,
            2,
            10,
            Some(&compression_gist_cannot_seed),
        );
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0][0], 0, "a real record still seeds");
        assert!(
            clusters[0].contains(&2),
            "the gist remains eligible as a member: {clusters:?}"
        );
    }

    fn vec_seed(seed: f32, dim: usize) -> Vec<f32> {
        let raw: Vec<f32> = (0..dim)
            .map(|i| (seed * (i as f32 + 1.0) * 1.7).sin() + (seed * (i as f32 + 2.0) * 0.3).cos())
            .collect();
        let norm: f32 = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        raw.iter().map(|x| x / norm).collect()
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let v = vec_seed(1.0, 8);
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let b = vec![0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(cosine_similarity(&a, &b).abs() < 1e-6);
    }

    #[test]
    fn test_find_clusters_basic() {
        let now = 1000000.0;
        let mems = vec![
            make_mem("a", "t1", vec_seed(1.0, 8), now, 0.5),
            make_mem("b", "t2", vec_seed(1.05, 8), now + 100.0, 0.5),
            make_mem("c", "t3", vec_seed(10.0, 8), now + 200.0, 0.5),
        ];

        let clusters = find_clusters(&mems, None, 0.9, 7.0, 2, 10, None);
        assert_eq!(clusters.len(), 1);
        assert!(clusters[0].contains(&0)); // "a"
        assert!(clusters[0].contains(&1)); // "b"
    }

    #[test]
    fn test_find_clusters_entity_overlap_blocks_false_merge() {
        // Regression: cosine-similar memories referring to different entities
        // should NOT cluster when entity-overlap guard is active.
        let now = 1000000.0;
        let mems = vec![
            make_mem("a", "Alice is CEO", vec_seed(1.0, 8), now, 0.5),
            make_mem("b", "Sarah is CTO", vec_seed(1.02, 8), now + 100.0, 0.5),
        ];
        let mut entities: HashMap<String, HashSet<String>> = HashMap::new();
        entities.insert(
            "a".to_string(),
            ["Alice"].iter().map(|s| s.to_string()).collect(),
        );
        entities.insert(
            "b".to_string(),
            ["Sarah"].iter().map(|s| s.to_string()).collect(),
        );

        // Without guard: would cluster (high cosine).
        let unguarded = find_clusters(&mems, None, 0.9, 7.0, 2, 10, None);
        assert_eq!(unguarded.len(), 1, "cosine-only should merge");

        // With guard: should NOT cluster (disjoint entities).
        let guarded = find_clusters(&mems, Some(&entities), 0.9, 7.0, 2, 10, None);
        assert_eq!(guarded.len(), 0, "entity-overlap guard should block merge");
    }

    #[test]
    fn test_find_clusters_entity_overlap_allows_shared_entity() {
        let now = 1000000.0;
        let mems = vec![
            make_mem("a", "Alice is CEO", vec_seed(1.0, 8), now, 0.5),
            make_mem(
                "b",
                "Acme's CEO is Alice",
                vec_seed(1.02, 8),
                now + 100.0,
                0.5,
            ),
        ];
        let mut entities: HashMap<String, HashSet<String>> = HashMap::new();
        entities.insert(
            "a".to_string(),
            ["Alice"].iter().map(|s| s.to_string()).collect(),
        );
        entities.insert(
            "b".to_string(),
            ["Alice", "Acme"].iter().map(|s| s.to_string()).collect(),
        );

        let guarded = find_clusters(&mems, Some(&entities), 0.9, 7.0, 2, 10, None);
        assert_eq!(guarded.len(), 1, "shared entity should allow merge");
    }

    #[test]
    fn test_find_clusters_entity_overlap_falls_back_when_empty() {
        // Memories without extracted entities should still cluster by cosine
        // alone (no regression on memories predating entity extraction).
        let now = 1000000.0;
        let mems = vec![
            make_mem("a", "t1", vec_seed(1.0, 8), now, 0.5),
            make_mem("b", "t2", vec_seed(1.05, 8), now + 100.0, 0.5),
        ];
        let entities: HashMap<String, HashSet<String>> = HashMap::new();
        let clusters = find_clusters(&mems, Some(&entities), 0.9, 7.0, 2, 10, None);
        assert_eq!(
            clusters.len(),
            1,
            "empty entity map falls back to cosine-only"
        );
    }

    #[test]
    fn test_extractive_summary_single() {
        let mems = vec![make_mem("a", "The cat sat", vec_seed(1.0, 8), 0.0, 0.5)];
        assert_eq!(extractive_summary(&mems), "The cat sat");
    }

    #[test]
    fn test_extractive_summary_multi() {
        let mems = vec![
            make_mem("a", "Low importance", vec_seed(1.0, 8), 0.0, 0.1),
            make_mem("b", "High importance lead", vec_seed(2.0, 8), 0.0, 0.9),
        ];
        let summary = extractive_summary(&mems);
        assert!(summary.starts_with("High importance lead"));
    }

    #[test]
    fn test_mean_embedding() {
        let mems = vec![
            make_mem("a", "t1", vec![1.0, 2.0, 3.0], 0.0, 0.5),
            make_mem("b", "t2", vec![3.0, 4.0, 5.0], 0.0, 0.5),
        ];
        let mean = mean_embedding(&mems);
        assert_eq!(mean, vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn bounded_consolidation_advances_past_an_unproductive_first_page() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let embedding = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let ten_days = 10.0 * 86400.0;

        // The first 100 records are too far apart to cluster. The only valid
        // pair is beyond that page, reproducing the starvation caused by the
        // old unordered `LIMIT 5` query.
        for i in 0..102 {
            let created_at = if i == 101 {
                100.0 * ten_days + 1.0
            } else {
                i as f64 * ten_days
            };
            db.record_with_idempotency(
                &format!("memory {i}"),
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &embedding,
                "default",
                0.8,
                "general",
                "user",
                None,
                None,
                Some(created_at),
            )
            .unwrap();
        }

        let first = consolidate(&db, 0.99, 7.0, 2, 1, false, false).unwrap();
        assert!(
            first.is_empty(),
            "the first page intentionally has no cluster"
        );
        let cursor: String = db
            .conn()
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                [CONSOLIDATION_SCAN_OFFSET_META],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(cursor, "100", "a real pass advances the scan cursor");

        let preview = consolidate(&db, 0.99, 7.0, 2, 1, false, true).unwrap();
        assert_eq!(preview.len(), 1, "the second page exposes the distant pair");
        let cursor_after_preview: String = db
            .conn()
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                [CONSOLIDATION_SCAN_OFFSET_META],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            cursor_after_preview, "100",
            "dry-run preview must not consume the page"
        );

        let second = consolidate(&db, 0.99, 7.0, 2, 1, false, false).unwrap();
        assert_eq!(second.len(), 1);
        let wrapped: String = db
            .conn()
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                [CONSOLIDATION_SCAN_OFFSET_META],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(wrapped, "0", "the cursor wraps after reaching the tail");
    }

    fn seed_in_namespace(db: &YantrikDB, text: &str, namespace: &str, emb: &[f32]) -> String {
        db.record(
            text,
            "semantic",
            0.7,
            0.0,
            604800.0,
            &serde_json::json!({}),
            emb,
            namespace,
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap()
    }

    /// Issue #242: the namespace invariant must hold at the chokepoint
    /// itself, not only in the callers that happen to guard it. The
    /// candidate scan groups by namespace and `load_cluster_members`
    /// refuses a mixed rid list, but `commit_consolidation` — the single
    /// place a consolidation is written — took the FIRST member's
    /// namespace and committed. Any caller reaching it with a mixed
    /// cluster (a future path, or one that builds its members without
    /// `load_cluster_members`) stored one tenant's synthesis in another
    /// tenant's namespace and retired the other tenant's records.
    ///
    /// The seeded rows are real, so the unguarded path would fully
    /// succeed: this test fails without the chokepoint check.
    #[test]
    fn test_commit_consolidation_rejects_cross_namespace_cluster() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let emb = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let rid_a = seed_in_namespace(&db, "alice mail server runs postfix", "alice", &emb);
        let rid_b = seed_in_namespace(&db, "bob mail server runs postfix", "bob", &emb);

        let members = vec![
            MemoryWithEmbedding {
                namespace: "alice".to_string(),
                ..make_mem(
                    &rid_a,
                    "alice mail server runs postfix",
                    emb.clone(),
                    100.0,
                    0.7,
                )
            },
            MemoryWithEmbedding {
                namespace: "bob".to_string(),
                ..make_mem(
                    &rid_b,
                    "bob mail server runs postfix",
                    emb.clone(),
                    101.0,
                    0.7,
                )
            },
        ];

        let err = commit_consolidation(
            &db,
            &members,
            "merged summary",
            Some(emb.clone()).into(),
            false,
            None,
            None,
        )
        .expect_err("a cross-namespace cluster must be refused at commit time");
        assert!(
            err.to_string().contains("namespace"),
            "the refusal must name the boundary it protects: {err}"
        );

        // The refusal happens before any write: both sources stay active
        // and no consolidated record exists.
        for rid in [&rid_a, &rid_b] {
            let m = db.get_memory(rid).unwrap().unwrap();
            assert_eq!(m.consolidation_status, "active");
        }
        let conn = db.conn();
        let total: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
            .unwrap();
        assert_eq!(total, 2, "no consolidated record may be written");
    }

    /// The control: the chokepoint check must not be "achieved" by
    /// refusing consolidation outright — a single-namespace cluster
    /// committed directly still goes through, into that namespace.
    #[test]
    fn test_commit_consolidation_same_namespace_still_commits() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let emb = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let rid_a = seed_in_namespace(&db, "alice mail server runs postfix", "alice", &emb);
        let rid_b = seed_in_namespace(&db, "alice backup runs nightly", "alice", &emb);

        let members = vec![
            MemoryWithEmbedding {
                namespace: "alice".to_string(),
                ..make_mem(
                    &rid_a,
                    "alice mail server runs postfix",
                    emb.clone(),
                    100.0,
                    0.7,
                )
            },
            MemoryWithEmbedding {
                namespace: "alice".to_string(),
                ..make_mem(&rid_b, "alice backup runs nightly", emb.clone(), 101.0, 0.7)
            },
        ];

        let out = commit_consolidation(
            &db,
            &members,
            "alice mail summary",
            Some(emb.clone()).into(),
            false,
            None,
            None,
        )
        .unwrap();
        let new_rid = out["consolidated_rid"].as_str().expect("consolidated rid");
        let m = db.get_memory(new_rid).unwrap().unwrap();
        assert_eq!(m.namespace, "alice");
    }

    /// Issue #242, the composition the ticket actually worries about:
    /// `find_clusters` never looks at `namespace`, so the `think()`-driven
    /// path is one caller-side grouping away from handing the commit a
    /// mixed cluster. The test above builds that cluster by hand; this
    /// one produces it the way the production path would — a
    /// mixed-namespace slice straight into `find_clusters` — and asserts
    /// the refusal still happens at commit time, with nothing written.
    #[test]
    fn test_find_clusters_mixed_namespace_slice_is_refused_at_commit() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let emb = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let rid_a = seed_in_namespace(&db, "alice mail server runs postfix", "alice", &emb);
        let rid_b = seed_in_namespace(&db, "bob mail server runs postfix", "bob", &emb);

        let mems = vec![
            MemoryWithEmbedding {
                namespace: "alice".to_string(),
                ..make_mem(
                    &rid_a,
                    "alice mail server runs postfix",
                    emb.clone(),
                    100.0,
                    0.7,
                )
            },
            MemoryWithEmbedding {
                namespace: "bob".to_string(),
                ..make_mem(
                    &rid_b,
                    "bob mail server runs postfix",
                    emb.clone(),
                    101.0,
                    0.7,
                )
            },
        ];

        // find_clusters is namespace-blind by design (see its doc):
        // identical embeddings inside the time window cluster together
        // across the tenant boundary. If a future change gives
        // find_clusters its own namespace guard, this assertion is the
        // one to revisit — the commit refusal below must hold either way.
        let clusters = find_clusters(&mems, None, 0.9, 7.0, 2, 10, None);
        assert_eq!(clusters.len(), 1, "the mixed slice must cluster as one");
        let members: Vec<MemoryWithEmbedding> =
            clusters[0].iter().map(|&idx| mems[idx].clone()).collect();
        assert_eq!(members.len(), 2);

        let err = commit_consolidation(
            &db,
            &members,
            "merged summary",
            Some(emb.clone()).into(),
            false,
            None,
            None,
        )
        .expect_err(
            "a cluster produced from a mixed-namespace slice must be refused at commit time",
        );
        assert!(
            err.to_string().contains("namespace"),
            "the refusal must name the boundary it protects: {err}"
        );

        // The refusal happens before any write: both sources stay active
        // and no consolidated record exists.
        for rid in [&rid_a, &rid_b] {
            let m = db.get_memory(rid).unwrap().unwrap();
            assert_eq!(m.consolidation_status, "active");
        }
        let conn = db.conn();
        let total: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
            .unwrap();
        assert_eq!(total, 2, "no consolidated record may be written");
    }
}

#[cfg(test)]
mod additive_summary_tests {
    use crate::YantrikDB;

    fn seed(db: &YantrikDB, texts: &[&str]) -> Vec<String> {
        texts
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let mut v = vec![0.0f32; 8];
                v[i % 8] = 1.0;
                db.record_with_idempotency(
                    t,
                    "episodic",
                    0.8,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &v,
                    "default",
                    0.8,
                    "work",
                    "user",
                    None,
                    None,
                    None,
                )
                .unwrap()
            })
            .collect()
    }

    /// THE POINT OF THE WHOLE THING. `consolidate_cluster` retires its
    /// sources; `summarize_cluster` must not. If the sources stop being
    /// 'active' the default recall filter drops them, which is exactly what
    /// cost -21.6pp on summarization and -17.5pp on preference_following.
    #[test]
    fn additive_summary_leaves_every_source_live() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(
            &db,
            &["set up the database schema", "configured the local server"],
        );
        super::summarize_cluster(&db, &rids, "Initial project setup", Some(&vec![0.5f32; 8]))
            .unwrap();
        for r in &rids {
            let m = db.get_memory(r).unwrap().unwrap();
            assert_eq!(m.consolidation_status, "active", "source {r} was retired");
            assert!((m.importance - 0.8).abs() < 1e-6, "source {r} was demoted");
        }
    }

    /// A derived summary must never become a clustering INPUT: it is
    /// similar to its own live sources by construction, so the automatic
    /// (destructive) pass would cluster them together and retire summary
    /// AND sources — undoing the additive guarantee silently. Sources
    /// alone staying clusterable is ordinary consolidation and fine.
    #[test]
    fn derived_summaries_are_never_clustering_inputs() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Identical embeddings so the pair is a guaranteed cluster.
        let rids = seed(
            &db,
            &["set up the database schema", "configured the local server"],
        );
        super::summarize_cluster(&db, &rids, "Initial project setup", Some(&vec![0.5f32; 8]))
            .unwrap();
        let clusters =
            super::find_consolidation_candidates(&db, 0.0, f64::MAX, 2, 100, false).unwrap();
        for cluster in &clusters {
            for m in cluster {
                assert!(
                    m.metadata.get("consolidated_from").is_none(),
                    "summary {} offered as a clustering input",
                    m.rid
                );
            }
        }
    }

    /// The contrast case: the replacing form still retires sources, so the
    /// two behaviours cannot silently converge.
    #[test]
    fn replacing_consolidation_still_retires_sources() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(
            &db,
            &["set up the database schema", "configured the local server"],
        );
        super::consolidate_cluster(&db, &rids, "Initial project setup", Some(&vec![0.5f32; 8]))
            .unwrap();
        let m = db.get_memory(&rids[0]).unwrap().unwrap();
        assert_eq!(m.consolidation_status, "consolidated");
        assert!(m.importance < 0.8);
    }

    /// The synthesis must be a first-class, retrievable memory — an
    /// abstraction nobody can retrieve is the problem this exists to fix.
    #[test]
    fn the_abstraction_itself_is_stored_and_findable() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(
            &db,
            &["set up the database schema", "configured the local server"],
        );
        let out =
            super::summarize_cluster(&db, &rids, "Initial project setup", Some(&vec![0.5f32; 8]))
                .unwrap();
        let new_rid = out["consolidated_rid"]
            .as_str()
            .or_else(|| out["rid"].as_str())
            .expect("summary rid in result");
        let m = db.get_memory(new_rid).unwrap().unwrap();
        assert_eq!(m.text, "Initial project setup");
        assert_eq!(m.consolidation_status, "active");
    }
}

#[cfg(test)]
mod restore_tests {
    //! #291: a replacing consolidation must be reversible from stored data,
    //! and the additive entry point must be safe to retry.
    use super::CONSOLIDATED_SOURCE_IMPORTANCE_FACTOR as FACTOR;
    use crate::YantrikDB;

    fn seed(db: &YantrikDB, items: &[(&str, f64)]) -> Vec<String> {
        items
            .iter()
            .enumerate()
            .map(|(i, (t, imp))| {
                let mut v = vec![0.0f32; 8];
                v[i % 8] = 1.0;
                db.record_with_idempotency(
                    t,
                    "episodic",
                    *imp,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &v,
                    "default",
                    0.8,
                    "work",
                    "user",
                    None,
                    None,
                    None,
                )
                .unwrap()
            })
            .collect()
    }

    fn prior(db: &YantrikDB, summary: &str, source: &str) -> Option<f64> {
        db.conn()
            .query_row(
                "SELECT prior_importance FROM consolidation_members \
                 WHERE consolidation_rid = ?1 AND source_rid = ?2",
                rusqlite::params![summary, source],
                |row| row.get(0),
            )
            .unwrap()
    }

    /// The rids a DEFAULT recall (consolidated excluded) returns for `emb`.
    fn recalled(db: &YantrikDB, emb: &[f32]) -> Vec<String> {
        db.recall(
            emb, 20, None, None, false, false, None, true, None, None, None, None, None, false,
            None, None,
        )
        .unwrap()
        .into_iter()
        .map(|r| r.rid)
        .collect()
    }

    fn consolidated(db: &YantrikDB, rids: &[String]) -> String {
        let out = super::consolidate_cluster(db, rids, "merged synthesis", Some(&vec![0.5f32; 8]))
            .unwrap();
        out["consolidated_rid"].as_str().unwrap().to_string()
    }

    #[test]
    fn replacing_consolidation_records_the_value_it_demotes() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(&db, &[("alpha fact", 0.65), ("beta fact", 0.5)]);
        let summary = consolidated(&db, &rids);
        for (rid, original) in rids.iter().zip([0.65, 0.5]) {
            assert_eq!(prior(&db, &summary, rid), Some(original));
            let m = db.get_memory(rid).unwrap().unwrap();
            assert_eq!(m.consolidation_status, "consolidated");
            // Pins the SQL literal to the constant an inferred restore uses.
            assert!((m.importance - original * FACTOR).abs() < 1e-9);
        }
    }

    #[test]
    fn restore_returns_sources_to_recall_at_their_stored_importance() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(&db, &[("alpha fact", 0.65), ("beta fact", 0.5)]);
        let mut probe = vec![0.0f32; 8];
        probe[0] = 1.0;
        let summary = consolidated(&db, &rids);
        assert!(
            !recalled(&db, &probe).contains(&rids[0]),
            "precondition: a consolidated source is not a default recall candidate"
        );

        let out = super::restore_from_consolidation(&db, &summary, false).unwrap();
        assert_eq!(out["restored"].as_array().unwrap().len(), 2);
        for (rid, original) in rids.iter().zip([0.65, 0.5]) {
            let m = db.get_memory(rid).unwrap().unwrap();
            assert_eq!(m.consolidation_status, "active");
            assert_eq!(m.consolidated_into, None);
            assert!(
                (m.importance - original).abs() < 1e-12,
                "{rid}: {}",
                m.importance
            );
        }
        // The use, not just the rows: the source is a recall candidate again,
        // and the summary is still there beside it.
        let hits = recalled(&db, &probe);
        assert!(
            hits.contains(&rids[0]),
            "restored source missing from recall: {hits:?}"
        );
        assert_eq!(
            db.get_memory(&summary)
                .unwrap()
                .unwrap()
                .consolidation_status,
            "active"
        );

        // A second call restores nothing and changes nothing.
        let again = super::restore_from_consolidation(&db, &summary, false).unwrap();
        assert!(again["restored"].as_array().unwrap().is_empty());
        assert!(again["skipped"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["reason"] == "already_active"));
    }

    /// Two restores at once report (and replicate) each source once. The
    /// UPDATE was already guarded, but both calls reported, cache-marked and
    /// logged every planned source; restore runs with the GIL released
    /// (#271), so both could plan the same sources.
    #[test]
    fn concurrent_restores_report_each_source_once() {
        for trial in 0..20 {
            let db = YantrikDB::new(":memory:", 8).unwrap();
            let rids = seed(
                &db,
                &[
                    ("alpha fact", 0.65),
                    ("beta fact", 0.5),
                    ("gamma fact", 0.6),
                    ("delta fact", 0.55),
                ],
            );
            let summary = consolidated(&db, &rids);
            let barrier = std::sync::Barrier::new(3);
            let restored: usize = std::thread::scope(|s| {
                let handles: Vec<_> = (0..3)
                    .map(|_| {
                        s.spawn(|| {
                            barrier.wait();
                            super::restore_from_consolidation(&db, &summary, false).unwrap()
                                ["restored"]
                                .as_array()
                                .unwrap()
                                .len()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            });
            assert_eq!(
                restored,
                rids.len(),
                "trial {trial}: sources reported restored"
            );
            let logged: i64 = db
                .conn()
                .query_row(
                    "SELECT COUNT(*) FROM oplog WHERE op_type = 'consolidation_restore'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert!(logged >= 1, "trial {trial}");
            let entries: usize = {
                let conn = db.conn();
                let mut stmt = conn
                    .prepare("SELECT payload FROM oplog WHERE op_type = 'consolidation_restore'")
                    .unwrap();
                let rows: Vec<String> = stmt
                    .query_map([], |r| r.get(0))
                    .unwrap()
                    .collect::<std::result::Result<_, _>>()
                    .unwrap();
                rows.iter()
                    .map(|p| {
                        let v: serde_json::Value = serde_json::from_str(p).unwrap();
                        v["restored"].as_array().map(|a| a.len()).unwrap_or(0)
                    })
                    .sum()
            };
            assert_eq!(
                entries,
                rids.len(),
                "trial {trial}: sources replicated as restored"
            );
        }
    }

    #[test]
    fn restore_refuses_an_unknown_base_unless_inference_is_allowed() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(&db, &[("alpha fact", 0.6), ("beta fact", 0.5)]);
        let summary = consolidated(&db, &rids);
        // A pre-v55 consolidation: the membership rows carry no prior.
        db.conn()
            .execute(
                "UPDATE consolidation_members SET prior_importance = NULL",
                [],
            )
            .unwrap();

        let err = super::restore_from_consolidation(&db, &summary, false).unwrap_err();
        assert!(err.to_string().contains("allow_inferred"), "{err}");
        for rid in &rids {
            assert_eq!(
                db.get_memory(rid).unwrap().unwrap().consolidation_status,
                "consolidated",
                "a refused restore must write nothing"
            );
        }

        let out = super::restore_from_consolidation(&db, &summary, true).unwrap();
        for entry in out["restored"].as_array().unwrap() {
            assert_eq!(entry["basis"], "inferred");
        }
        let m = db.get_memory(&rids[0]).unwrap().unwrap();
        assert!((m.importance - 0.6).abs() < 1e-9, "{}", m.importance);
    }

    #[test]
    fn restore_never_resurrects_a_forgotten_source() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(&db, &[("alpha fact", 0.6), ("beta fact", 0.5)]);
        let summary = consolidated(&db, &rids);
        // With its text kept: an erase undoes the summary by itself.
        assert!(db.forget_keep_text(&rids[1], None).unwrap());

        let out = super::restore_from_consolidation(&db, &summary, false).unwrap();
        let restored: Vec<&str> = out["restored"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["rid"].as_str().unwrap())
            .collect();
        assert_eq!(restored, vec![rids[0].as_str()]);
        assert_eq!(out["skipped"][0]["reason"], "forgotten");
        assert_eq!(
            db.get_memory(&rids[1])
                .unwrap()
                .unwrap()
                .consolidation_status,
            "tombstoned"
        );
    }

    #[test]
    fn additive_members_record_no_prior_and_restore_is_a_no_op() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(&db, &[("alpha fact", 0.6), ("beta fact", 0.5)]);
        let out = super::summarize_cluster(&db, &rids, "topic", Some(&vec![0.5f32; 8])).unwrap();
        let summary = out["consolidated_rid"].as_str().unwrap();
        for rid in &rids {
            assert_eq!(prior(&db, summary, rid), None);
        }
        let out = super::restore_from_consolidation(&db, summary, false).unwrap();
        assert!(out["restored"].as_array().unwrap().is_empty());
    }

    #[test]
    fn restore_rejects_a_record_that_is_not_a_summary() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(&db, &[("alpha fact", 0.6)]);
        assert!(super::restore_from_consolidation(&db, &rids[0], false).is_err());
        assert!(super::restore_from_consolidation(&db, "no-such-rid", false).is_err());
    }

    #[test]
    fn keyed_summary_replays_instead_of_duplicating() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rids = seed(&db, &[("alpha fact", 0.6), ("beta fact", 0.5)]);
        let emb = vec![0.5f32; 8];
        let first =
            super::summarize_cluster_with_key(&db, &rids, "topic", Some(&emb), "k1").unwrap();
        assert_eq!(first["idempotent_replay"], false);
        // Same key, sources named in the other order: the same record.
        let reversed: Vec<String> = rids.iter().rev().cloned().collect();
        let second =
            super::summarize_cluster_with_key(&db, &reversed, "topic", Some(&emb), "k1").unwrap();
        assert_eq!(second["idempotent_replay"], true);
        assert_eq!(second["consolidated_rid"], first["consolidated_rid"]);
        let summaries: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(DISTINCT consolidation_rid) FROM consolidation_members",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(summaries, 1);
        // Same key, different text: refused, not a second record.
        assert!(
            super::summarize_cluster_with_key(&db, &rids, "other topic", Some(&emb), "k1").is_err()
        );
        // The unkeyed form keeps its documented behaviour.
        let unkeyed = super::summarize_cluster(&db, &rids, "topic", Some(&emb)).unwrap();
        assert_ne!(unkeyed["consolidated_rid"], first["consolidated_rid"]);
    }
}
