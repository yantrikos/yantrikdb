//! Pattern mining across memories.
//!
//! Rule-based pattern detection using existing data (embeddings, timestamps,
//! entities, valence). No ML dependencies. Five mining algorithms:
//! co-occurrence, temporal clusters, valence trends, topic clusters, entity hubs.

use rusqlite::{params, OptionalExtension};

use crate::consolidate::{compression_gist_cannot_seed, find_clusters};
use crate::engine::YantrikDB;
use crate::error::Result;
use crate::types::{MemoryWithEmbedding, Pattern, PatternConfig, PatternMiningResult};

fn now() -> f64 {
    crate::time::now_secs()
}

/// Internal raw pattern before persistence.
#[derive(Clone)]
struct RawPattern {
    pattern_type: String,
    confidence: f64,
    description: String,
    evidence_rids: Vec<String>,
    entity_names: Vec<String>,
    context: serde_json::Value,
    dedup_key: String,
}

// ── Mining algorithms ──

/// Upper bound of Belegstellen attached to one `entity_bridge` pattern.
const ENTITY_BRIDGE_EVIDENCE_CAP: i64 = 64;

/// Up to `cap` memory rids that mention `entity`, plus the true count.
///
/// Shared by the entity-based miners: the mention table already holds the link
/// between an entity and the memories behind it, so a pattern that cannot name
/// at least some of them is a statistic without a source. The count is
/// reported separately because the list is capped: a pattern with 300 mentions
/// whose first 64 are sampled must still be able to grow, and losing one of
/// those 64 must not look like a new observation.
fn evidence_for_entity(
    conn: &rusqlite::Connection,
    entity: &str,
    cap: i64,
) -> Result<(Vec<String>, i64)> {
    // Evidence must come from ONE namespace. Pattern triggers carry
    // `evidence_rids` as `source_rids`, and `drop_cross_namespace_triggers`
    // discards any trigger whose rids resolve to different namespaces - so
    // evidence spanning two stores would silently delete the pattern's
    // trigger.
    //
    // The namespace is chosen in Rust, not in SQL. Asking the planner for a
    // correlated `GROUP BY namespace ORDER BY COUNT(*) DESC` here cost
    // minutes on the 48k corpus (py-spy: `whereLoopAddBtreeIndex` /
    // `whereScanNext`). This form is one flat join and a counter.
    let mut stmt = conn.prepare(
        "SELECT DISTINCT m.rid, m.namespace FROM memory_entities me \
         JOIN memories m ON m.rid = me.memory_rid \
         WHERE me.entity_name = ?1 AND m.consolidation_status = 'active'",
    )?;
    let rows: Vec<(String, String)> = stmt
        .query_map(params![entity], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(sample_from_dominant_namespace(rows, cap))
}

/// Up to `cap` rids that mention BOTH entities, plus the true count.
///
/// Empty is a legitimate answer: a co-occurrence derived from `edges` is a
/// statement about the relation graph, and not every edge target is a memory.
/// The caller keeps the pattern but carries no evidence for it — which is
/// exactly what keeps it out of the belief layer.
fn evidence_for_pair(
    conn: &rusqlite::Connection,
    a: &str,
    b: &str,
    cap: i64,
) -> Result<(Vec<String>, i64)> {
    let mut stmt = conn.prepare(
        "SELECT DISTINCT m.rid, m.namespace FROM memory_entities x \
         JOIN memory_entities y \
           ON y.memory_rid = x.memory_rid AND y.entity_name = ?2 \
         JOIN memories m ON m.rid = x.memory_rid \
         WHERE x.entity_name = ?1 AND m.consolidation_status = 'active'",
    )?;
    let rows: Vec<(String, String)> = stmt
        .query_map(params![a, b], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(sample_from_dominant_namespace(rows, cap))
}

/// The capped sample and its true size, both from the namespace that mentions
/// the entity (or pair) most often.
///
/// The sample is what a reader is shown; the count is what confirmation is
/// decided on. Returning both from one place keeps them on the same slice of
/// the store — a count taken store-wide while the sample came from one
/// namespace would let another store's growth confirm a pattern that carries
/// no evidence from there.
///
/// Deterministic on purpose: ties break on the namespace name, so two runs
/// over the same store return the same evidence and the same `dedup_key`
/// rather than alternating between equally represented namespaces.
fn sample_from_dominant_namespace(rows: Vec<(String, String)>, cap: i64) -> (Vec<String>, i64) {
    use std::collections::HashMap;
    let mut per_ns: HashMap<&str, usize> = HashMap::new();
    for (_, ns) in &rows {
        *per_ns.entry(ns.as_str()).or_default() += 1;
    }
    // Owned so the borrow ends before `rows` is consumed below.
    let dominant = per_ns
        .iter()
        .max_by(|(ns_a, count_a), (ns_b, count_b)| {
            count_a.cmp(count_b).then_with(|| ns_b.cmp(ns_a))
        })
        .map(|(ns, _)| ns.to_string());
    let Some(dominant) = dominant else {
        return (Vec::new(), 0);
    };
    // Counted before the cap: this is the number of observations, not the
    // number of rids we can afford to list.
    let count = rows.iter().filter(|(_, ns)| *ns == dominant).count() as i64;
    let mut rids: Vec<String> = rows
        .into_iter()
        .filter(|(_, ns)| *ns == dominant)
        .map(|(rid, _)| rid)
        .collect();
    rids.sort();
    rids.reverse();
    rids.truncate(cap.max(0) as usize);
    (rids, count)
}

/// Find entity pairs that co-occur in memories via shared edge targets.
fn mine_co_occurrence(db: &YantrikDB, config: &PatternConfig) -> Result<Vec<RawPattern>> {
    let conn = db.conn();
    // Find entity pairs connected to the same memory rids
    let mut stmt = conn.prepare(
        "SELECT e1.src, e2.src, COUNT(DISTINCT e1.dst) as shared \
         FROM edges e1 \
         JOIN edges e2 ON e1.dst = e2.dst AND e1.src < e2.src \
         WHERE e1.tombstoned = 0 AND e2.tombstoned = 0 \
         GROUP BY e1.src, e2.src \
         HAVING shared >= ?1 \
         ORDER BY shared DESC \
         LIMIT 20",
    )?;

    let mut patterns = Vec::new();
    let rows = stmt.query_map(params![config.co_occurrence_min_count as i64], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, i64>(2)?,
        ))
    })?;

    for row in rows {
        let (entity_a, entity_b, shared_count) = row?;
        // Support saturates in the number of shared connections: `shared/10.0`
        // hit 1.0 at ten and said nothing above it.
        let confidence = 1.0 - (-(shared_count as f64) / 5.0).exp();
        let (evidence_rids, mentions) =
            evidence_for_pair(&conn, &entity_a, &entity_b, ENTITY_BRIDGE_EVIDENCE_CAP)?;
        let mut key_parts = vec![entity_a.clone(), entity_b.clone()];
        key_parts.sort();

        patterns.push(RawPattern {
            pattern_type: "co_occurrence".to_string(),
            confidence,
            description: format!(
                "'{}' and '{}' frequently appear together ({shared_count} shared connections)",
                entity_label(db, &conn, &entity_a),
                entity_label(db, &conn, &entity_b),
            ),
            evidence_rids,
            entity_names: vec![entity_a, entity_b],
            context: serde_json::json!({
                "shared_count": shared_count,
                // The true count of memories that mention both entities: the
                // evidence list is capped, so confirmation cannot be read off
                // it. `shared_count` is the edge overlap, a different number.
                "mentions": mentions,
            }),
            dedup_key: format!("co_occurrence:{}", key_parts.join(",")),
        });
    }

    Ok(patterns)
}

/// A one-line label for a pattern description.
///
/// `entity_names` stores names, but `relate()` puts record ids there too. When
/// the name resolves to a memory, the description shows a short text snippet
/// (what a human reads); otherwise the name stands as written. The rid stays in
/// `entity_names` and `context` either way — this changes the prose only.
fn entity_label(db: &YantrikDB, conn: &rusqlite::Connection, name: &str) -> String {
    if !crate::knowledge::graph::is_uuid_shaped(name) {
        return name.to_string();
    }
    // Only ACTIVE rows. `forget()` does not scrub the text — it sets
    // `consolidation_status = 'tombstoned'` and leaves the content in place —
    // so an unfiltered read would print a forgotten record's text into a
    // pattern description, which defeats the forget.
    let stored: Option<String> = conn
        .query_row(
            "SELECT text FROM memories WHERE rid = ?1 AND consolidation_status = 'active'",
            rusqlite::params![name],
            |row| row.get(0),
        )
        .ok();
    let Some(stored) = stored else {
        return name.to_string();
    };
    // `memories.text` is ciphertext at rest when a key is set. Never print the
    // stored bytes; a failed decryption is not worth aborting a mining pass.
    let Ok(text) = db.decrypt_text(&stored) else {
        return name.to_string();
    };
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let snippet: String = flat.chars().take(80).collect();
    if flat.chars().count() > 80 {
        format!("{snippet}…")
    } else {
        snippet
    }
}

/// Detect memories clustering around specific times of week.
fn mine_temporal_clusters(db: &YantrikDB, config: &PatternConfig) -> Result<Vec<RawPattern>> {
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT rid, created_at, valence FROM memories \
         WHERE type = 'episodic' AND consolidation_status = 'active'",
    )?;

    let rows: Vec<(String, f64, f64)> = stmt
        .query_map([], |row| {
            Ok((
                row.get::<_, String>("rid")?,
                row.get::<_, f64>("created_at")?,
                row.get::<_, f64>("valence")?,
            ))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    if rows.len() < config.temporal_cluster_min_events * 3 {
        return Ok(vec![]);
    }

    // Build hour-of-week histogram (168 buckets)
    let mut buckets: Vec<Vec<(String, f64)>> = (0..168).map(|_| Vec::new()).collect();
    for (rid, created_at, valence) in &rows {
        // `created_at` is caller-supplied on the import path, and a float-to-int
        // cast saturates: negative and NaN become 0, which would silently place an
        // invalid timestamp in bucket 0 (Thursday 00:00). Skip those records
        // instead of labelling them with a weekday that an input never had.
        if !created_at.is_finite() || *created_at < 0.0 {
            continue;
        }
        let secs = *created_at as u64;
        // Epoch-based hour of week. The bucket is anchored at the Unix epoch, so
        // bucket 0 is Thursday 00:00 UTC; `day_names` below is Monday-first and
        // the label is derived with `day_of_week_utc` rather than by a local
        // offset constant.
        let hour_of_week = ((secs / 3600) % 168) as usize;
        buckets[hour_of_week].push((rid.clone(), *valence));
    }

    let counts: Vec<f64> = buckets.iter().map(|b| b.len() as f64).collect();
    let mean = counts.iter().sum::<f64>() / 168.0;
    if mean == 0.0 {
        return Ok(vec![]);
    }
    let variance = counts.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / 168.0;
    let stddev = variance.sqrt();
    let threshold = mean + 2.0 * stddev;

    let day_names = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];
    let mut patterns = Vec::new();

    for (hour, bucket) in buckets.iter().enumerate() {
        if (bucket.len() as f64) > threshold && bucket.len() >= config.temporal_cluster_min_events {
            // Derive the weekday from the bucket's own instant with the project's
            // canonical UTC helper (cognition/temporal.rs), instead of keeping a
            // local epoch-offset constant beside two other copies of the same rule.
            let bucket_ts = (hour as f64) * 3600.0;
            let day = day_names[crate::cognition::temporal::day_of_week_utc(bucket_ts)];
            let hour_of_day = hour % 24;
            let label = format!("{day} {hour_of_day}:00");

            let mean_valence: f64 =
                bucket.iter().map(|(_, v)| v).sum::<f64>() / bucket.len() as f64;
            let rids: Vec<String> = bucket.iter().map(|(r, _)| r.clone()).collect();

            let mut description =
                format!("Memories cluster around {label} ({} events)", bucket.len());
            // Was a hardcoded 0.3 mirroring (and ignoring) the config knob
            // of the same value — a sweep of it measured nothing.
            if mean_valence.abs() > config.valence_trend_delta_threshold {
                let tone = if mean_valence > 0.0 {
                    "positive"
                } else {
                    "negative"
                };
                description.push_str(&format!(" with {tone} emotional tone"));
            }

            patterns.push(RawPattern {
                pattern_type: "temporal_cluster".to_string(),
                confidence: ((bucket.len() as f64 - mean) / (bucket.len() as f64)).min(1.0),
                description,
                evidence_rids: rids,
                entity_names: vec![],
                context: serde_json::json!({
                    "hour_of_week": hour,
                    "label": label,
                    "event_count": bucket.len(),
                    "mean_valence": mean_valence,
                    // #343 review: the true count, so this miner's rows do not
                    // fall into the legacy branch on every rediscovery. Its
                    // evidence is the full bucket, not a capped sample.
                    "mentions": bucket.len(),
                }),
                dedup_key: format!("temporal_cluster:{hour}"),
            });
        }
    }

    Ok(patterns)
}

/// Detect shifts in emotional valence over time.
fn mine_valence_trends(db: &YantrikDB, _config: &PatternConfig) -> Result<Vec<RawPattern>> {
    let ts = now();
    let conn = db.conn();

    // Weekly buckets over the last 5 weeks
    let mut weeks: Vec<Vec<(String, f64)>> = vec![Vec::new(); 5];
    let mut stmt = conn.prepare(
        "SELECT rid, valence, created_at FROM memories \
         WHERE consolidation_status = 'active' \
         AND created_at > ?1 \
         ORDER BY created_at",
    )?;

    let cutoff = ts - 86400.0 * 35.0; // 5 weeks
    let rows = stmt.query_map(params![cutoff], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, f64>(1)?,
            row.get::<_, f64>(2)?,
        ))
    })?;

    for row in rows {
        let (rid, valence, created_at) = row?;
        let age_days = (ts - created_at) / 86400.0;
        let week_idx = (age_days / 7.0) as usize;
        if week_idx < 5 {
            weeks[week_idx].push((rid, valence));
        }
    }

    let mut patterns = Vec::new();

    // Need at least 3 data points in recent and baseline
    let recent: Vec<(String, f64)> = weeks[0].iter().chain(weeks[1].iter()).cloned().collect();
    let baseline: Vec<(String, f64)> = weeks[2]
        .iter()
        .chain(weeks[3].iter())
        .chain(weeks[4].iter())
        .cloned()
        .collect();

    if recent.len() >= 3 && baseline.len() >= 3 {
        let recent_avg = recent.iter().map(|(_, v)| v).sum::<f64>() / recent.len() as f64;
        let baseline_avg = baseline.iter().map(|(_, v)| v).sum::<f64>() / baseline.len() as f64;
        let delta = recent_avg - baseline_avg;

        if delta.abs() > 0.3 {
            let direction = if delta > 0.0 { "positive" } else { "negative" };
            // Effect size and sample size are two different supports: a large
            // shift on four memories is not the same finding as on four hundred.
            let effect = 1.0 - (-delta.abs() / 0.5).exp();
            let support = 1.0 - (-(recent.len().min(baseline.len()) as f64) / 20.0).exp();
            let evidence_rids: Vec<String> = recent
                .iter()
                .take(ENTITY_BRIDGE_EVIDENCE_CAP as usize)
                .map(|(r, _)| r.clone())
                .collect();

            patterns.push(RawPattern {
                pattern_type: "valence_trend".to_string(),
                confidence: (effect * support).clamp(0.0, 0.99),
                description: format!(
                    "Emotional tone has shifted {direction} by {:.2} over recent weeks",
                    delta.abs()
                ),
                evidence_rids,
                entity_names: vec![],
                context: serde_json::json!({
                    "recent_avg": recent_avg,
                    "baseline_avg": baseline_avg,
                    "delta": delta,
                    "direction": direction,
                    "recent_n": recent.len(),
                    "baseline_n": baseline.len(),
                    // The sample is capped; this is the count a later run
                    // compares against. Without it `grew` fell back to the
                    // sample, where forgetting one memory looked like a new
                    // observation.
                    "mentions": recent.len(),
                }),
                dedup_key: format!("valence_trend:{direction}"),
            });
        }
    }

    Ok(patterns)
}

/// Detect recurring topic groups using existing clustering infrastructure.
fn mine_topic_clusters(db: &YantrikDB, config: &PatternConfig) -> Result<Vec<RawPattern>> {
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT rid, type, text, embedding, created_at, importance, valence, \
         half_life, last_access, metadata, namespace \
         FROM memories \
         WHERE consolidation_status = 'active' \
         AND embedding IS NOT NULL \
         ORDER BY created_at DESC \
         LIMIT 200",
    )?;

    let raw_rows: Vec<(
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
    )> = stmt
        .query_map([], |row| {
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
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    // Decrypt text, embedding, and metadata if encrypted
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

    if memories.len() < 5 {
        return Ok(vec![]);
    }

    let cluster_indices = find_clusters(
        &memories,
        None, // pattern mining is topic-level, not entity-gated
        config.topic_cluster_sim_threshold,
        config.topic_cluster_time_window_days,
        5,  // min cluster size for a "recurring topic"
        20, // max cluster size
        // Same bug class as consolidation (issue #253): a compression gist
        // seeding a topic cluster would mint a "recurring topic" whose text is
        // a summary of everything nearby.
        Some(&compression_gist_cannot_seed),
    );

    let mut patterns = Vec::new();
    let max_size = cluster_indices.iter().map(|c| c.len()).max().unwrap_or(1);

    for indices in cluster_indices {
        if indices.len() < 5 {
            continue;
        }

        // Check that cluster spans more than 7 days
        let min_ts = indices
            .iter()
            .map(|&i| memories[i].created_at)
            .fold(f64::INFINITY, f64::min);
        let max_ts = indices
            .iter()
            .map(|&i| memories[i].created_at)
            .fold(f64::NEG_INFINITY, f64::max);
        let span_days = (max_ts - min_ts) / 86400.0;
        if span_days < 7.0 {
            continue;
        }

        // Simple extractive summary: pick the highest-importance text
        let mut best_idx = indices[0];
        for &idx in &indices[1..] {
            if memories[idx].importance > memories[best_idx].importance {
                best_idx = idx;
            }
        }
        let summary = memories[best_idx].text.clone();
        let rids: Vec<String> = indices.iter().map(|&i| memories[i].rid.clone()).collect();

        let confidence = indices.len() as f64 / max_size as f64;

        let mut sorted_rids = rids.clone();
        sorted_rids.sort();

        patterns.push(RawPattern {
            pattern_type: "topic_cluster".to_string(),
            confidence,
            description: format!(
                "Recurring topic ({} memories over {span_days:.0} days): {summary}",
                indices.len()
            ),
            evidence_rids: rids,
            entity_names: vec![],
            context: serde_json::json!({
                "cluster_size": indices.len(),
                // #343 review: the cluster's member count is its true count;
                // without it every rediscovery took the legacy branch.
                "mentions": indices.len(),
                "span_days": span_days,
                "summary": summary,
            }),
            dedup_key: format!("topic_cluster:{}", sorted_rids.join(",")),
        });
    }

    Ok(patterns)
}

// ── Which names may carry a single-entity pattern (#324) ──

/// Tokens that never carry an `entity_bridge` or `entity_hub` pattern in any
/// store, unless the store exempts them with `keep`.
///
/// The bar for an entry — all four must hold:
/// 1. today's admission ([`crate::graph::admit_entity`]) admits it; a name
///    admission refuses is already refused below and does not belong here;
/// 2. it is a medium or a literal, never a subject: a data format used as a
///    common noun, a generic plumbing noun, a language literal, or a stream
///    or argument name. Products, organisations, people, models, libraries,
///    hardware and anything with an owner or a version fail this test;
/// 3. it was measured as junk in at least two stores, or it belongs to a
///    class (literals, streams, argument names) that cannot name a subject;
/// 4. it is a single token, stored lowercase.
///
/// A wrong entry silently hides a real pattern in every store, and nobody can
/// see what was never mined; a missing entry costs one setter call in one
/// store. So the list stays short, and store-specific noise goes in `add`.
///
/// Evidence (2026-12-07): `api` and `json` were bridges in the #324 reporter's
/// store and are top bridge candidates (17 and 15 domains) in ours; `url` was
/// a bridge in the reporter's store. The rest are literal, stream and argument
/// names.
pub const BUILTIN_PATTERN_ENTITY_STOPWORDS: &[&str] = &[
    "api",
    "args",
    "false",
    "json",
    "kwargs",
    "nil",
    "none",
    "null",
    "stderr",
    "stdin",
    "stdout",
    "true",
    "undefined",
    "url",
];

/// `meta` key holding the store's own list: `{"add": [...], "keep": [...]}`.
pub(crate) const PATTERN_ENTITY_STOPWORDS_META: &str = "pattern_entity_stopwords";
/// Longest entry, in chars. An entity name is at most
/// [`crate::graph::ENTITY_MAX_CHARS`]; this leaves room for older rows.
pub(crate) const STOPWORD_MAX_CHARS: usize = 64;
/// Most entries across `add` and `keep` together.
pub(crate) const STOPWORD_MAX_ENTRIES: usize = 2000;

/// How a name is compared against the list: trimmed, inner whitespace
/// collapsed, lowercased. Entity linkage is already case-insensitive, so
/// `Url`, `URL` and `url` are one token to the miners.
pub(crate) fn normalize_stopword(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Validate and normalise one side of the store list.
pub(crate) fn validate_stopwords(side: &str, raw: &[String]) -> Result<Vec<String>> {
    let mut out = std::collections::BTreeSet::new();
    for entry in raw {
        let norm = normalize_stopword(entry);
        if norm.is_empty() {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "pattern entity stopwords: empty entry in `{side}`"
            )));
        }
        if !norm.chars().any(|c| c.is_alphabetic()) {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "pattern entity stopwords: {entry:?} in `{side}` has no letter; \
                 names without one never carry a pattern anyway"
            )));
        }
        if norm.chars().count() > STOPWORD_MAX_CHARS {
            return Err(crate::error::YantrikDbError::InvalidInput(format!(
                "pattern entity stopwords: {entry:?} in `{side}` is longer than \
                 {STOPWORD_MAX_CHARS} characters"
            )));
        }
        out.insert(norm);
    }
    Ok(out.into_iter().collect())
}

/// The store's list as stored, without the built-in default. An absent key
/// means both sides are empty. A malformed value is an error: falling back to
/// the default would quietly bring back patterns the store had retired.
pub(crate) fn read_store_stopwords(
    conn: &rusqlite::Connection,
) -> Result<(Vec<String>, Vec<String>)> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key = ?1",
            params![PATTERN_ENTITY_STOPWORDS_META],
            |r| r.get(0),
        )
        .optional()?;
    let Some(raw) = raw else {
        return Ok((Vec::new(), Vec::new()));
    };
    #[derive(serde::Deserialize)]
    struct Stored {
        #[serde(default)]
        add: Vec<String>,
        #[serde(default)]
        keep: Vec<String>,
    }
    let stored: Stored = serde_json::from_str(&raw).map_err(|e| {
        crate::error::YantrikDbError::InvalidInput(format!(
            "meta.{PATTERN_ENTITY_STOPWORDS_META} is not {{\"add\": [...], \"keep\": [...]}}: {e}"
        ))
    })?;
    Ok((
        validate_stopwords("add", &stored.add)?,
        validate_stopwords("keep", &stored.keep)?,
    ))
}

/// Effective list: (built-in ∪ `add`) − `keep`.
pub(crate) fn effective_stopwords(
    add: &[String],
    keep: &[String],
) -> std::collections::BTreeSet<String> {
    let keep: std::collections::BTreeSet<&str> = keep.iter().map(String::as_str).collect();
    BUILTIN_PATTERN_ENTITY_STOPWORDS
        .iter()
        .map(|s| s.to_string())
        .chain(add.iter().cloned())
        .filter(|s| !keep.contains(s.as_str()))
        .collect()
}

fn load_effective_stopwords(
    conn: &rusqlite::Connection,
) -> Result<std::collections::BTreeSet<String>> {
    let (add, keep) = read_store_stopwords(conn)?;
    Ok(effective_stopwords(&add, &keep))
}

/// Why `name` may not carry an `entity_bridge` or `entity_hub` pattern, or
/// `None` if it may. One rule for the miners and for retirement, so the two
/// cannot drift apart. The entity itself, its links, claims and recall
/// behaviour are untouched: this only decides what a pattern may be built on.
///
/// Admission here is [`crate::graph::admit_entity`] without the store's case
/// statistics. With them (`admit_entity_with`), a store that writes its own
/// product names in lowercase loses those names: on a 9.5k-record store the
/// statistic refused `YantrikDB`, `YantrikOS`, `Ubuntu` and `npm` among 92 of
/// 1,616 bridge candidates, while plain admission refused only bare numbers.
fn pattern_entity_refusal(
    name: &str,
    stopwords: &std::collections::BTreeSet<String>,
) -> Option<&'static str> {
    if crate::knowledge::graph::is_uuid_shaped(name) {
        return Some("record_id");
    }
    if !crate::knowledge::graph::admit_entity(name) {
        return Some("inadmissible");
    }
    if stopwords.contains(&normalize_stopword(name)) {
        return Some("stopword");
    }
    None
}

/// Retire active bridge and hub patterns whose entity the rule now refuses:
/// status `stale`, with `retired_reason` and `retired_at` in the context.
/// Nothing is deleted, and evidence and counters stay as they were.
///
/// `stale` and not a status of its own: a stale row comes back as the same row
/// when the miner finds it again ([`upsert_pattern`]), so taking a token off
/// the list (or adding it to `keep`) restores the pattern with its history.
/// Runs on every mining pass, so it also covers a changed list and a pattern
/// replicated in from a peer. Like expiry, it writes no oplog entry.
fn retire_refused_entity_patterns(db: &YantrikDB, ts: f64) -> Result<usize> {
    let conn = db.conn();
    let stopwords = load_effective_stopwords(&conn)?;
    let rows: Vec<(String, String)> = {
        let mut stmt = conn.prepare(
            "SELECT pattern_id, entity_names FROM patterns \
             WHERE status = 'active' AND pattern_type IN ('entity_bridge', 'entity_hub')",
        )?;
        let collected = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        collected
    };
    let mut retired = 0;
    for (pattern_id, names_json) in rows {
        let names: Vec<String> = serde_json::from_str(&names_json).unwrap_or_default();
        let Some(reason) = names
            .first()
            .and_then(|n| pattern_entity_refusal(n, &stopwords))
        else {
            continue;
        };
        retired += conn.execute(
            "UPDATE patterns SET status = 'stale', \
             context = json_set(context, '$.retired_reason', ?2, '$.retired_at', ?3) \
             WHERE pattern_id = ?1 AND status = 'active'",
            params![pattern_id, reason, ts],
        )?;
    }
    Ok(retired)
}

/// Detect high-degree entity hubs in the knowledge graph.
fn mine_entity_hubs(db: &YantrikDB, config: &PatternConfig) -> Result<Vec<RawPattern>> {
    /// Hubs reported per run.
    const MAX_HUBS: usize = 10;

    let conn = db.conn();
    let stopwords = load_effective_stopwords(&conn)?;
    // No SQL limit: refused names are skipped below, and a `LIMIT 10` here let
    // them use up the ten slots, so a store with three junk hubs on top got
    // seven real ones. The entity name breaks degree ties, so the same store
    // always yields the same ten.
    let mut stmt = conn.prepare(
        "SELECT src, COUNT(*) as degree \
         FROM edges WHERE tombstoned = 0 \
         GROUP BY src HAVING degree >= ?1 \
         ORDER BY degree DESC, src ASC",
    )?;

    let rows: Vec<(String, i64)> = stmt
        .query_map(params![config.entity_hub_min_degree as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut patterns = Vec::new();

    for (entity, degree) in rows {
        if patterns.len() >= MAX_HUBS {
            break;
        }
        // A record id from `relate()`, a name today's admission refuses, or a
        // generic token (`JSON`, `API`) is not a hub (#324). Skipping it here
        // keeps the pattern honest without touching the entity store.
        if pattern_entity_refusal(&entity, &stopwords).is_some() {
            continue;
        }
        // Absolute, saturating: `degree / max_degree` made the top hub exactly
        // 1.0 whatever its degree, and every other hub a fraction of it.
        let confidence = 1.0 - (-(degree as f64) / 10.0).exp();
        let (evidence_rids, mentions) =
            evidence_for_entity(&conn, &entity, ENTITY_BRIDGE_EVIDENCE_CAP)?;

        patterns.push(RawPattern {
            pattern_type: "entity_hub".to_string(),
            confidence,
            description: format!("'{entity}' is a central entity with {degree} connections"),
            evidence_rids,
            entity_names: vec![entity.clone()],
            context: serde_json::json!({
                "entity": entity,
                "degree": degree,
                // Distinct active memories mentioning the entity — not
                // `degree`, which counts graph edges and is not an observation
                // count the evidence can be compared against.
                "mentions": mentions,
            }),
            dedup_key: format!("entity_hub:{entity}"),
        });
    }

    Ok(patterns)
}

// ── Cross-domain mining (V13) ──

/// Find similar memories across different domains using the HNSW index.
fn mine_cross_domain_patterns(db: &YantrikDB, config: &PatternConfig) -> Result<Vec<RawPattern>> {
    let conn = db.conn();

    // Get distinct active domains
    let mut stmt = conn.prepare(
        "SELECT DISTINCT domain FROM memories \
         WHERE consolidation_status = 'active' AND domain != 'general'",
    )?;
    let domains: Vec<String> = stmt
        .query_map([], |row| row.get(0))?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    if domains.len() < 2 {
        return Ok(vec![]);
    }

    // Compute co-occurrence rates between domain pairs for surprise scoring
    let total_memories: f64 = conn.query_row(
        "SELECT COUNT(*) FROM memories WHERE consolidation_status = 'active'",
        [],
        |row| row.get::<_, i64>(0),
    )? as f64;

    let mut domain_counts: std::collections::HashMap<String, f64> =
        std::collections::HashMap::new();
    for d in &domains {
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE consolidation_status = 'active' AND domain = ?1",
            params![d],
            |row| row.get(0),
        )?;
        domain_counts.insert(d.clone(), count as f64);
    }

    // Per domain, select candidates: 50% by importance, 30% by recency, 20% random
    let m = config.cross_domain_candidates_per_domain;
    let mut candidates: Vec<(String, String, Vec<f32>)> = Vec::new(); // (rid, domain, embedding)

    for domain in &domains {
        let imp_limit = (m * 50 / 100).max(1);
        let rec_limit = (m * 30 / 100).max(1);
        let rand_limit = m.saturating_sub(imp_limit + rec_limit).max(1);

        // By importance
        let mut stmt = conn.prepare(
            "SELECT rid, embedding FROM memories \
             WHERE consolidation_status = 'active' AND domain = ?1 AND embedding IS NOT NULL \
             ORDER BY importance DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![domain, imp_limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        for row in rows {
            let (rid, emb_blob) = row?;
            let emb_blob = db.decrypt_embedding(&emb_blob)?;
            candidates.push((
                rid,
                domain.clone(),
                crate::compression::decode_embedding_blob(&emb_blob),
            ));
        }

        // By recency
        let mut stmt = conn.prepare(
            "SELECT rid, embedding FROM memories \
             WHERE consolidation_status = 'active' AND domain = ?1 AND embedding IS NOT NULL \
             ORDER BY created_at DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![domain, rec_limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        for row in rows {
            let (rid, emb_blob) = row?;
            let emb_blob = db.decrypt_embedding(&emb_blob)?;
            candidates.push((
                rid,
                domain.clone(),
                crate::compression::decode_embedding_blob(&emb_blob),
            ));
        }

        // Random sample
        let mut stmt = conn.prepare(
            "SELECT rid, embedding FROM memories \
             WHERE consolidation_status = 'active' AND domain = ?1 AND embedding IS NOT NULL \
             ORDER BY RANDOM() LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![domain, rand_limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        for row in rows {
            let (rid, emb_blob) = row?;
            let emb_blob = db.decrypt_embedding(&emb_blob)?;
            candidates.push((
                rid,
                domain.clone(),
                crate::compression::decode_embedding_blob(&emb_blob),
            ));
        }
    }

    // Deduplicate candidates by rid
    let mut seen = std::collections::HashSet::new();
    candidates.retain(|(rid, _, _)| seen.insert(rid.clone()));

    // For each candidate, query HNSW for K=10 global neighbors (DeltaIndex merges cold + delta)
    let mut patterns = Vec::new();
    let mut pair_counts: std::collections::HashMap<(String, String), usize> =
        std::collections::HashMap::new();

    // Build rid→domain lookup
    let mut rid_domain: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for (rid, domain, _) in &candidates {
        rid_domain.insert(rid.clone(), domain.clone());
    }

    // Also need domain for neighbors not in candidates
    // We'll query from DB as needed

    // **Issue #41 brainstorm-4 §1.** Snapshot SearchState once for the
    // pattern-detection scan so every neighbor query within this scan
    // hits the same generation-anchored index.
    let state = db.search_state.load_full();
    for (rid_a, domain_a, embedding) in &candidates {
        let neighbors = match state.vec_index.search(embedding, 10) {
            Ok(n) => n,
            Err(_) => continue,
        };

        for (rid_b, similarity) in neighbors {
            if &rid_b == rid_a || similarity < config.cross_domain_sim_threshold {
                continue;
            }

            // Get domain of neighbor
            let domain_b = if let Some(d) = rid_domain.get(&rid_b) {
                d.clone()
            } else {
                match conn.query_row(
                    "SELECT domain FROM memories WHERE rid = ?1",
                    params![rid_b],
                    |row| row.get::<_, String>(0),
                ) {
                    Ok(d) => d,
                    Err(_) => continue,
                }
            };

            // Must be different domain
            if &domain_b == domain_a || domain_b == "general" {
                continue;
            }

            // Domain pair key (sorted for symmetry)
            let pair = if domain_a < &domain_b {
                (domain_a.clone(), domain_b.clone())
            } else {
                (domain_b.clone(), domain_a.clone())
            };

            // Cap per domain pair
            let count = pair_counts.entry(pair.clone()).or_insert(0);
            if *count >= config.cross_domain_max_per_pair {
                continue;
            }

            // Compute domain surprise
            let count_a = domain_counts.get(domain_a).copied().unwrap_or(1.0);
            let count_b = domain_counts.get(&domain_b).copied().unwrap_or(1.0);
            let co_occurrence_rate = (count_a * count_b) / (total_memories * total_memories);
            let domain_surprise = 1.0 - co_occurrence_rate.min(1.0);

            // Check shared entities for entity_support
            let shared_entities: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM memory_entities me1 \
                 JOIN memory_entities me2 ON me1.entity_name = me2.entity_name \
                 WHERE me1.memory_rid = ?1 AND me2.memory_rid = ?2",
                    params![rid_a, rid_b],
                    |row| row.get(0),
                )
                .unwrap_or(0);
            let entity_support = 1.0 + 0.5 * shared_entities as f64;

            let score = similarity as f64 * domain_surprise * entity_support;

            // Dedup key (sorted rids)
            let dedup = if rid_a < &rid_b {
                format!("cross_domain:{rid_a}:{rid_b}")
            } else {
                format!("cross_domain:{rid_b}:{rid_a}")
            };

            *count += 1;

            patterns.push(RawPattern {
                pattern_type: "cross_domain".to_string(),
                confidence: score.min(1.0),
                description: format!(
                    "Cross-domain connection between {domain_a} and {domain_b} (sim={similarity:.2}, surprise={domain_surprise:.2})"
                ),
                evidence_rids: vec![rid_a.clone(), rid_b.clone()],
                entity_names: vec![],
                context: serde_json::json!({
                    "domain_a": domain_a,
                    "domain_b": domain_b,
                    "similarity": similarity,
                    "domain_surprise": domain_surprise,
                    "entity_support": entity_support,
                    "score": score,
                    // #343 review: a cross-domain pattern is a statement about
                    // exactly one pair — that is its true count.
                    "mentions": 2,
                }),
                dedup_key: dedup,
            });
        }
    }

    // Sort by score descending, keep top results
    patterns.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    patterns.truncate(config.max_patterns);

    Ok(patterns)
}

/// Detect entities that bridge multiple domains.
///
/// Three properties, each measured on the full corpus (28.11.2026):
///
/// * **Evidence** — the candidate query already joins the memories behind the
///   mentions, so their rids are collected instead of discarded
///   (`evidence_rids: vec![]` left 20 of 20 patterns evidence-free).
/// * **Confidence** — `balance × support`, both bounded to [0, 1], instead of
///   `bridge_score / 5.0` clipped at 1.0. The clipped form saturated: every one
///   of the twenty patterns read exactly 1.000000, so the number ranked nothing.
/// * **Selection** — deterministic order (confidence, then entity), known
///   candidates skipped, limit `entity_bridge_max`. The old form sorted on a
///   saturated score and truncated while iterating a `HashMap`, so each run drew
///   a different ten of 4,816 candidates and `occurrence_count` stayed at 1.
fn mine_entity_bridges(db: &YantrikDB, config: &PatternConfig) -> Result<Vec<RawPattern>> {
    /// Mention count at which the support term reaches ~63 %.
    const SUPPORT_SCALE: f64 = 20.0;

    let conn = db.conn();
    let stopwords = load_effective_stopwords(&conn)?;

    let mut stmt = conn.prepare(
        "SELECT me.entity_name, m.domain, COUNT(*) as cnt \
         FROM memory_entities me \
         JOIN memories m ON m.rid = me.memory_rid \
         WHERE m.consolidation_status = 'active' AND m.domain != 'general' \
         GROUP BY me.entity_name, m.domain \
         HAVING cnt >= ?1",
    )?;

    let total_active: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM memories WHERE consolidation_status = 'active'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);

    let min_mentions = config.entity_bridge_min_mentions_per_domain as i64;
    let rows: Vec<(String, String, i64)> = stmt
        .query_map(params![min_mentions], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut entity_domains: std::collections::HashMap<String, Vec<(String, i64)>> =
        std::collections::HashMap::new();
    for (entity, domain, count) in rows {
        entity_domains
            .entry(entity)
            .or_default()
            .push((domain, count));
    }

    let min_domains = config.entity_bridge_min_domains;

    // Candidates already stored, as dedup keys: a run must advance through the
    // pool instead of resampling it.
    // `last_seen` decides which known candidates get the confirmation slots:
    // the oldest first. That is the rotation — without it the same top-N are
    // re-confirmed every run, the rest freeze, `expire_stale_patterns` retires
    // them after 30 days and the next run reports them as newly discovered.
    // Rotating costs one read here; touching every candidate cost an UPDATE
    // per pattern per run.
    let known: std::collections::HashMap<String, f64> = {
        let mut stmt = conn.prepare(
            "SELECT json_extract(context, '$.dedup_key'), \
                    COALESCE(json_extract(context, '$.last_seen'), last_confirmed) \
             FROM patterns WHERE pattern_type = 'entity_bridge' AND status = 'active'",
        )?;
        let collected: std::collections::HashMap<String, f64> = stmt
            .query_map([], |row| {
                Ok((row.get::<_, Option<String>>(0)?, row.get::<_, f64>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .filter_map(|(k, ts)| k.map(|k| (k, ts)))
            .collect();
        collected
    };

    let mut evidence_stmt = conn.prepare(
        "SELECT DISTINCT m.rid, m.namespace FROM memory_entities me \
         JOIN memories m ON m.rid = me.memory_rid \
         WHERE me.entity_name = ?1 AND m.consolidation_status = 'active' \
           AND m.domain != 'general'",
    )?;

    let mut patterns = Vec::new();

    for (entity, domain_counts) in &entity_domains {
        // Refused before scoring and selection, so a refused token never takes
        // a new-pattern or confirmation slot from a real bridge (#324).
        if pattern_entity_refusal(entity, &stopwords).is_some() {
            continue;
        }
        if domain_counts.len() < min_domains {
            continue;
        }

        let k = domain_counts.len() as f64;
        let total_mentions: i64 = domain_counts.iter().map(|(_, c)| c).sum();
        let total = total_mentions as f64;

        // Balance: how evenly the mentions spread over the domains they touch,
        // normalised by the maximum entropy ln(k). 1.0 = even; near 0 = one
        // domain dominates and the "bridge" is an artefact of the threshold.
        let entropy: f64 = domain_counts
            .iter()
            .map(|(_, c)| {
                let p = *c as f64 / total;
                if p > 0.0 {
                    -p * p.ln()
                } else {
                    0.0
                }
            })
            .sum();
        let balance = if k > 1.0 {
            (entropy / k.ln()).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Breadth: a bridge over four domains is a stronger claim than one over
        // two, and the old form could not express that. k=2 → 0.63, k=4 → 0.95.
        let breadth = 1.0 - (-(k - 1.0)).exp();

        // Support: saturating in the number of mentions, so 3+3 mentions are
        // not worth as much as 100+100. SUPPORT_SCALE = 20 → 6 mentions ≈ 0.26.
        let support = 1.0 - (-total / SUPPORT_SCALE).exp();

        // A pattern is an observation, not a certainty: the product is capped
        // below 1.0. The old `min(1.0)` clip turned 20 of 20 patterns into
        // exactly 1.000000 and destroyed every ranking decision downstream.
        // Commonness: the term the old formula had and the first version of
        // this one dropped. `balance` rewards spread across domains, which a
        // ubiquitous token reaches easily; without a frequency term the top of
        // the list fills with generic words ("Url", "BUILD"). The ratio is
        // bounded to [0,1]: ~1 for a rare entity, ~0.4 for one mentioned in
        // 1.4 % of the corpus, so it damps without flipping the ranking.
        let idf = if total_active > 0 {
            ((1.0 + total_active as f64 / (1.0 + total_mentions as f64)).ln()
                / (1.0 + total_active as f64).ln())
            .clamp(0.0, 1.0)
        } else {
            1.0
        };
        let confidence = (balance * support * breadth * idf).clamp(0.0, 0.99);
        if confidence < config.entity_bridge_min_confidence {
            continue;
        }

        let domains_detail: Vec<serde_json::Value> = domain_counts
            .iter()
            .map(|(d, c)| serde_json::json!({"domain": d, "count": c}))
            .collect();

        patterns.push(RawPattern {
            pattern_type: "entity_bridge".to_string(),
            confidence,
            description: format!(
                "'{entity}' bridges {} domains ({total_mentions} mentions, balance {balance:.2})",
                domain_counts.len()
            ),
            evidence_rids: Vec::new(),
            entity_names: vec![entity.clone()],
            context: serde_json::json!({
                "domains": domains_detail,
                "balance": balance,
                "support": support,
                "breadth": breadth,
                // The true count, which the capped evidence list cannot show.
                // Confirmation is decided on this number, not on the sample:
                // rids beyond the cap never enter the list, and losing one of
                // the sampled 64 would otherwise look like new evidence.
                "mentions": total_mentions,
                "idf": idf,
            }),
            dedup_key: format!("entity_bridge:{entity}"),
        });
    }

    // Deterministic: the saturated score made every comparison a tie, and the
    // tie-break used to be HashMap iteration order.
    patterns.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.entity_names[0].cmp(&b.entity_names[0]))
    });

    // Evidence is read only for the patterns that survive selection. Doing it
    // inside the scoring loop cost one query per candidate — on the full corpus
    // that is 4,816 queries against `memory_entities` and the run never finished.
    //
    // The budget is split on purpose: most slots walk the pool (new candidates),
    // a fifth re-emits known ones. Without the second part a pattern is never
    // seen twice while 933 candidates are above the threshold, so
    // `occurrence_count` stays 1 and nothing is ever confirmed.
    let limit = config.entity_bridge_max.max(1);
    let confirm_slots = (limit / 5).max(1).min(limit);
    let new_slots = limit.saturating_sub(confirm_slots).max(1);

    let mut out: Vec<RawPattern> = Vec::with_capacity(limit);
    let mut skipped_for_no_evidence = 0usize;

    for mut pattern in patterns
        .iter()
        .filter(|p| !known.contains_key(&p.dedup_key))
        .cloned()
    {
        if out.len() >= new_slots {
            break;
        }
        if fill_entity_evidence(&mut pattern, &mut evidence_stmt)? {
            out.push(pattern);
        } else {
            skipped_for_no_evidence += 1;
        }
    }

    let mut known_candidates: Vec<&RawPattern> = patterns
        .iter()
        .filter(|p| known.contains_key(&p.dedup_key))
        .collect();
    // Oldest observation first: every known candidate comes up in turn.
    known_candidates.sort_by(|a, b| {
        let ta = known.get(&a.dedup_key).copied().unwrap_or(0.0);
        let tb = known.get(&b.dedup_key).copied().unwrap_or(0.0);
        ta.total_cmp(&tb)
    });

    // Every candidate here was re-derived from the current store, so it was
    // observed in this run whether or not it received a confirmation slot.
    // Rotation by slot alone is not enough at scale: with K known bridges and
    // five slots per run, a pattern is re-observed every K/5 runs, which with a
    // few hundred bridges is longer than the staleness window — it expires,
    // leaves `known`, and the next run reports it as newly discovered.
    let observed_this_run: Vec<String> = known_candidates
        .iter()
        .map(|p| p.dedup_key.clone())
        .collect();

    for mut pattern in known_candidates.into_iter().cloned() {
        if out.len() >= new_slots + confirm_slots {
            break;
        }
        if fill_entity_evidence(&mut pattern, &mut evidence_stmt)? {
            out.push(pattern);
        }
    }

    if skipped_for_no_evidence > 0 {
        tracing::debug!(
            skipped = skipped_for_no_evidence,
            "entity_bridge: candidates skipped, no readable evidence"
        );
    }

    // One statement, not one UPDATE per pattern: that was the cost that made
    // slot rotation look like the only option.
    if !observed_this_run.is_empty() {
        conn.execute(
            "UPDATE patterns SET context = json_set(context, '$.last_seen', ?1) \
             WHERE pattern_type = 'entity_bridge' AND status = 'active' \
               AND json_extract(context, '$.dedup_key') IN (SELECT value FROM json_each(?2))",
            params![
                crate::time::now_secs(),
                serde_json::to_string(&observed_this_run)?
            ],
        )?;
    }

    Ok(out)
}

/// Attach up to `ENTITY_BRIDGE_EVIDENCE_CAP` belegstellen to one pattern.
///
/// The sample is drawn from the dominant namespace like every other miner's:
/// a bridge whose evidence resolves to two namespaces loses its trigger to
/// `drop_cross_namespace_triggers`, and the stored list is what a later run
/// compares against.
///
/// Returns false when no rid is readable: a bridge whose evidence cannot be
/// named is not a finding, and the caller skips it instead of persisting an
/// unbacked claim.
fn fill_entity_evidence(
    pattern: &mut RawPattern,
    stmt: &mut rusqlite::Statement<'_>,
) -> Result<bool> {
    let entity = pattern.entity_names[0].clone();
    let rows: Vec<(String, String)> = stmt
        .query_map(params![entity], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let (rids, count) = sample_from_dominant_namespace(rows, ENTITY_BRIDGE_EVIDENCE_CAP);
    if rids.is_empty() {
        return Ok(false);
    }
    pattern.context["evidence_count"] = serde_json::json!(rids.len());
    // `context.mentions` stays the store-wide sum the score is built from;
    // this is the count on the slice the evidence was drawn from, and it is
    // the one that says whether the listed evidence itself grew.
    pattern.context["evidence_mentions"] = serde_json::json!(count);
    pattern.evidence_rids = rids;
    Ok(true)
}

// ── Pattern persistence ──

/// Keep `evidence_rids` and the `pattern_evidence` table identical.
///
/// The two used to drift: the JSON column was rewritten while rows were only
/// ever inserted, so a reader of one saw evidence the other did not.
fn sync_evidence(conn: &rusqlite::Connection, pattern_id: &str, rids: &[String]) -> Result<()> {
    conn.execute(
        "UPDATE patterns SET evidence_rids = ?1 WHERE pattern_id = ?2",
        params![serde_json::to_string(rids)?, pattern_id],
    )?;
    conn.execute(
        "DELETE FROM pattern_evidence WHERE pattern_id = ?1 AND rid NOT IN (SELECT value FROM json_each(?2))",
        params![pattern_id, serde_json::to_string(rids)?],
    )?;
    for rid in rids {
        conn.execute(
            "INSERT OR IGNORE INTO pattern_evidence (pattern_id, rid) VALUES (?1, ?2)",
            params![pattern_id, rid],
        )?;
    }
    Ok(())
}

/// Upsert a pattern: insert new or update existing (by dedup_key via pattern_type + entities/rids).
fn upsert_pattern(db: &YantrikDB, raw: &RawPattern, ts: f64) -> Result<bool> {
    let conn = db.conn();

    // Existing pattern? Read the evidence it already carries. A re-run over the
    // SAME evidence is not a confirmation — the previous form treated it as one
    // (`MAX(confidence)` plus `occurrence_count + 1` on every run) and thereby
    // manufactured conviction without a single new observation.
    //
    // The lookup matches the key in ANY status (#324). It used to see only
    // active rows, so a pattern that had aged to `stale` was invisible here and
    // the next run that found it inserted a second row under the same key —
    // every expiry cycle added one more. Stores written before this fix can
    // already hold several rows per key; the order makes the choice among them
    // deterministic, preferring the row in use (active), then the one with the
    // most recent evidence.
    //
    // A read error is an error, not "no pattern": treating it as absence is
    // what inserts a duplicate.
    let existing: Option<(String, i64, f64, String, String, String)> = conn
        .query_row(
            "SELECT pattern_id, occurrence_count, confidence, evidence_rids, context, status \
             FROM patterns \
             WHERE pattern_type = ?1 \
             AND json_extract(context, '$.dedup_key') = ?2 \
             ORDER BY (status = 'active') DESC, last_confirmed DESC, pattern_id ASC \
             LIMIT 1",
            params![raw.pattern_type, raw.dedup_key],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                ))
            },
        )
        .optional()?;

    if let Some((pattern_id, count, prev_conf, prev_evidence_json, prev_context_json, status)) =
        existing
    {
        // A stale pattern that a miner finds again is observed again: it comes
        // back as the same row, keeping its id, history and counters. Reviving
        // is not a confirmation — the evidence comparison below decides whether
        // confidence moves, exactly as for an active row.
        //
        // Only `stale` is revived. Expiry is the one transition the engine
        // makes on its own; any other status was set deliberately, and a
        // re-observation must not undo it. Such a row is still matched, so it
        // is never shadowed by a fresh duplicate either.
        // A row retired by the entity rule carries its reason; once the miner
        // finds it again the reason no longer holds, so it goes.
        if status == "stale" {
            conn.execute(
                "UPDATE patterns SET status = 'active', \
                 context = json_set( \
                   json_remove(context, '$.retired_reason', '$.retired_at'), \
                   '$.last_seen', ?1, '$.revived_count', \
                   COALESCE(json_extract(context, '$.revived_count'), 0) + 1) \
                 WHERE pattern_id = ?2",
                params![ts, pattern_id],
            )?;
        }
        let prev: std::collections::BTreeSet<String> =
            serde_json::from_str(&prev_evidence_json).unwrap_or_default();
        let now_set: std::collections::BTreeSet<String> =
            raw.evidence_rids.iter().cloned().collect();

        // The comparison runs on the TRUE observation count, not on the capped
        // sample. Rids beyond the cap never enter the list, so a pattern with
        // 200 mentions would look frozen at 64; and losing one of the sampled
        // rids used to pull the next one in, which read as new evidence.
        let prev_ctx: serde_json::Value =
            serde_json::from_str(&prev_context_json).unwrap_or_default();
        let prev_mentions = prev_ctx.get("mentions").and_then(|v| v.as_u64());
        let now_mentions = raw.context.get("mentions").and_then(|v| v.as_u64());
        let added = now_set.difference(&prev).count();

        // A pattern written before `mentions` existed has no comparable count.
        // It is re-scored, not confirmed: the first time any miner finds it
        // again, the measurement of THAT run replaces the legacy value. If the
        // miner also reports a count, the row gains it here; if it does not
        // (a miner whose evidence is the full sample anyway), no count is
        // invented — writing 0 would claim "no observations".
        //
        // The stored evidence is left alone. A re-score is not an observation,
        // and rewriting the sample here would file a different evidence set
        // under the same pattern id — the defect that
        // `test_remine_refreshes_an_existing_mislabelled_pattern_in_place`
        // (#328) guards against.
        if prev_mentions.is_none() {
            match now_mentions {
                Some(now_n) => conn.execute(
                    "UPDATE patterns SET description = ?5, confidence = ?1, last_confirmed = ?2, \
                     context = json_set(context, '$.last_seen', ?2, '$.mentions', ?3, \
                       '$.rescore_count', \
                       COALESCE(json_extract(context, '$.rescore_count'), 0) + 1) \
                     WHERE pattern_id = ?4",
                    params![
                        raw.confidence.min(0.99),
                        ts,
                        now_n as i64,
                        pattern_id,
                        raw.description
                    ],
                )?,
                None => conn.execute(
                    "UPDATE patterns SET description = ?4, confidence = ?1, last_confirmed = ?2, \
                     context = json_set(context, '$.last_seen', ?2, '$.rescore_count', \
                       COALESCE(json_extract(context, '$.rescore_count'), 0) + 1) \
                     WHERE pattern_id = ?3",
                    params![raw.confidence.min(0.99), ts, pattern_id, raw.description],
                )?,
            };
            return Ok(false);
        }

        let grew = match (prev_mentions, now_mentions) {
            (Some(prev_n), Some(now_n)) => now_n > prev_n,
            // No count recorded yet (a pattern written by an older version):
            // fall back to the sample, but never infer loss from it.
            _ => added > 0,
        };
        let shrank = match (prev_mentions, now_mentions) {
            (Some(prev_n), Some(now_n)) => now_n < prev_n,
            _ => false,
        };

        if grew {
            let new_share = match (prev_mentions, now_mentions) {
                (Some(prev_n), Some(now_n)) => {
                    (now_n.saturating_sub(prev_n)) as f64 / now_n.max(1) as f64
                }
                _ => added as f64 / now_set.len().max(1) as f64,
            };
            let gain = 0.05 * new_share.clamp(0.1, 1.0);
            let next_conf = (prev_conf + (1.0 - prev_conf) * gain).min(0.99);
            conn.execute(
                "UPDATE patterns SET description = ?6, confidence = ?1, last_confirmed = ?2, \
                 occurrence_count = ?3, context = json_set(context, '$.last_seen', ?2, \
                   '$.confirmation_count', \
                   COALESCE(json_extract(context, '$.confirmation_count'), 0) + 1, \
                   '$.mentions', ?4) \
                 WHERE pattern_id = ?5",
                params![
                    next_conf,
                    ts,
                    count + 1,
                    now_mentions.unwrap_or(0) as i64,
                    pattern_id,
                    raw.description
                ],
            )?;
            // Store THIS run's sample, not the union with the previous one.
            // The union grew past the cap with every confirmation and kept
            // rids that had since been forgotten, consolidated, or belonged to
            // an earlier dominant namespace; `sync_evidence` then wrote the
            // whole union back, so the table grew without bound as well.
            sync_evidence(
                &conn,
                &pattern_id,
                &now_set.iter().cloned().collect::<Vec<_>>(),
            )?;
        } else if shrank {
            // Fewer observations than before, and NOTHING was observed that
            // contradicts the pattern: consolidation retires sources, memories
            // are forgotten. That is a thinner basis, so it gets its own
            // counter and a decay — it is not a contradiction, and counting it
            // as one made every consolidation pass "disagree" with the store.
            let next_conf = (prev_conf * 0.95).max(0.0);
            conn.execute(
                "UPDATE patterns SET description = ?5, confidence = ?1, context = json_set(context, \
                   '$.last_seen', ?2, '$.mentions', ?3, \
                   '$.evidence_lost_count', \
                   COALESCE(json_extract(context, '$.evidence_lost_count'), 0) + 1) \
                 WHERE pattern_id = ?4",
                params![
                    next_conf,
                    ts,
                    now_mentions.unwrap_or(0) as i64,
                    pattern_id,
                    raw.description
                ],
            )?;
            sync_evidence(
                &conn,
                &pattern_id,
                &now_set.iter().cloned().collect::<Vec<_>>(),
            )?;
        } else {
            // Same evidence, same count: record that it was seen, nothing else.
            conn.execute(
                "UPDATE patterns SET description = ?3, \
                 context = json_set(context, '$.last_seen', ?1) \
                 WHERE pattern_id = ?2",
                params![ts, pattern_id, raw.description],
            )?;
            if added > 0 {
                // Same bound as the growth branch: the stored list is this
                // run's sample, never a union with what was stored before.
                sync_evidence(
                    &conn,
                    &pattern_id,
                    &now_set.iter().cloned().collect::<Vec<_>>(),
                )?;
            }
        }
        Ok(false)
    } else {
        let pattern_id = crate::id::new_id();
        let hlc = db.tick_hlc();
        let hlc_bytes = hlc.to_bytes().to_vec();
        let actor_id = db.actor_id().to_string();
        let evidence_json = serde_json::to_string(&raw.evidence_rids)?;
        let entity_json = serde_json::to_string(&raw.entity_names)?;
        let mut context = raw.context.clone();
        if let serde_json::Value::Object(ref mut map) = context {
            map.insert("dedup_key".to_string(), serde_json::json!(raw.dedup_key));
            // `strength` is the statistical score of THIS observation; the
            // `confidence` column is the epistemic value that may only move when
            // independent evidence arrives. Keeping both makes the difference
            // inspectable instead of collapsing it into one number.
            map.insert("strength".to_string(), serde_json::json!(raw.confidence));
            map.insert("confirmation_count".to_string(), serde_json::json!(0));
            map.insert("contradiction_count".to_string(), serde_json::json!(0));
            map.insert("last_seen".to_string(), serde_json::json!(ts));
        }
        let context_json = serde_json::to_string(&context)?;

        conn.execute(
            "INSERT INTO patterns \
             (pattern_id, pattern_type, status, confidence, description, \
              evidence_rids, entity_names, context, first_seen, last_confirmed, \
              occurrence_count, hlc, origin_actor) \
             VALUES (?1, ?2, 'active', ?3, ?4, ?5, ?6, ?7, ?8, ?8, 1, ?9, ?10)",
            params![
                pattern_id,
                raw.pattern_type,
                raw.confidence,
                raw.description,
                evidence_json,
                entity_json,
                context_json,
                ts,
                hlc_bytes,
                actor_id,
            ],
        )?;

        // Dual-write to join tables
        for rid in &raw.evidence_rids {
            conn.execute(
                "INSERT OR IGNORE INTO pattern_evidence (pattern_id, rid) VALUES (?1, ?2)",
                params![pattern_id, rid],
            )?;
        }
        for entity_name in &raw.entity_names {
            conn.execute(
                "INSERT OR IGNORE INTO pattern_entities (pattern_id, entity_name) VALUES (?1, ?2)",
                params![pattern_id, entity_name],
            )?;
        }

        // Drop conn before log_op (which also acquires the conn lock)
        drop(conn);

        // Log to oplog for replication
        db.log_op(
            "pattern_upsert",
            Some(&pattern_id),
            &serde_json::json!({
                "pattern_id": pattern_id,
                "pattern_type": raw.pattern_type,
                "status": "active",
                "confidence": raw.confidence,
                "description": raw.description,
                "evidence_rids": raw.evidence_rids,
                "entity_names": raw.entity_names,
                "context": context,
                "first_seen": ts,
                "last_confirmed": ts,
                "occurrence_count": 1,
            }),
            None,
        )?;

        Ok(true) // new pattern
    }
}

/// Mark patterns not confirmed in `max_age_secs` as stale.
pub fn expire_stale_patterns(db: &YantrikDB, ts: f64, max_age_secs: f64) -> Result<usize> {
    let conn = db.conn();
    // Staleness is "not even observed for max_age_secs", not "no new evidence
    // for max_age_secs". Confirmation and observation are different events and
    // the expiry has to name the one it means — otherwise a stable corpus ages
    // out every pattern it can still see.
    let changes = conn.execute(
        "UPDATE patterns SET status = 'stale' \
         WHERE status = 'active' \
           AND COALESCE(json_extract(context, '$.last_seen'), last_confirmed) < ?1",
        params![ts - max_age_secs],
    )?;
    Ok(changes)
}

/// Run all pattern mining algorithms.
pub fn mine_patterns(db: &YantrikDB, config: &PatternConfig) -> Result<PatternMiningResult> {
    let ts = now();

    // Rows written by the old formula sit at exactly 1.0 and outrank every
    // measured pattern. They carry no `mentions`, so their score cannot be
    // recomputed without the observation behind it — the honest first step is
    // to put them under the same ceiling as everything else. A row that is
    // still found by a miner is re-scored properly in `upsert_pattern`.
    db.conn().execute(
        "UPDATE patterns SET confidence = MIN(confidence, 0.99) \
         WHERE status = 'active' AND json_extract(context, '$.mentions') IS NULL \
           AND confidence > 0.99",
        [],
    )?;

    // Before any miner runs, so the bridge miner's `known` map no longer holds
    // the retired rows and they cannot take confirmation slots.
    let retired_count = retire_refused_entity_patterns(db, ts)?;

    let mut new_count = 0;
    let mut updated_count = 0;

    let co_occurrences = mine_co_occurrence(db, config)?;
    let temporal = mine_temporal_clusters(db, config)?;
    let valence = mine_valence_trends(db, config)?;
    let topics = mine_topic_clusters(db, config)?;
    let hubs = mine_entity_hubs(db, config)?;

    // Cross-domain mining (V13)
    let cross_domain = if config.run_cross_domain {
        mine_cross_domain_patterns(db, config)?
    } else {
        vec![]
    };
    let entity_bridges = if config.run_cross_domain {
        mine_entity_bridges(db, config)?
    } else {
        vec![]
    };

    let all_raw: Vec<&RawPattern> = co_occurrences
        .iter()
        .chain(temporal.iter())
        .chain(valence.iter())
        .chain(topics.iter())
        .chain(hubs.iter())
        .chain(cross_domain.iter())
        .chain(entity_bridges.iter())
        .collect();

    for raw in all_raw.into_iter().take(config.max_patterns) {
        let is_new = upsert_pattern(db, raw, ts)?;
        if is_new {
            new_count += 1;
        } else {
            updated_count += 1;
        }
    }

    let stale_count = expire_stale_patterns(db, ts, 30.0 * 86400.0)?;

    Ok(PatternMiningResult {
        new_patterns: new_count,
        updated_patterns: updated_count,
        // "Became stale in this run": expiry and retirement both.
        stale_patterns: stale_count + retired_count,
    })
}

/// Query patterns from the database.
pub fn get_patterns(
    db: &YantrikDB,
    pattern_type: Option<&str>,
    status: Option<&str>,
    limit: usize,
) -> Result<Vec<Pattern>> {
    let conn = db.conn();

    let mut sql = String::from(
        "SELECT pattern_id, pattern_type, status, confidence, description, \
         evidence_rids, entity_names, context, first_seen, last_confirmed, occurrence_count \
         FROM patterns WHERE 1=1",
    );
    let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();

    if let Some(pt) = pattern_type {
        sql.push_str(&format!(" AND pattern_type = ?{}", param_values.len() + 1));
        param_values.push(Box::new(pt.to_string()));
    }
    if let Some(s) = status {
        sql.push_str(&format!(" AND status = ?{}", param_values.len() + 1));
        param_values.push(Box::new(s.to_string()));
    }
    sql.push_str(&format!(
        " ORDER BY confidence DESC LIMIT ?{}",
        param_values.len() + 1
    ));
    param_values.push(Box::new(limit as i64));

    let mut stmt = conn.prepare(&sql)?;
    let params_ref: Vec<&dyn rusqlite::types::ToSql> =
        param_values.iter().map(|p| p.as_ref()).collect();
    let rows = stmt
        .query_map(params_ref.as_slice(), |row| {
            let evidence_str: String = row.get("evidence_rids")?;
            let entity_str: String = row.get("entity_names")?;
            let context_str: String = row.get("context")?;
            Ok(Pattern {
                pattern_id: row.get("pattern_id")?,
                pattern_type: row.get("pattern_type")?,
                status: row.get("status")?,
                confidence: row.get("confidence")?,
                description: row.get("description")?,
                evidence_rids: serde_json::from_str(&evidence_str).unwrap_or_default(),
                entity_names: serde_json::from_str(&entity_str).unwrap_or_default(),
                context: serde_json::from_str(&context_str)
                    .unwrap_or(serde_json::Value::Object(Default::default())),
                first_seen: row.get("first_seen")?,
                last_confirmed: row.get("last_confirmed")?,
                occurrence_count: row.get("occurrence_count")?,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok(rows)
}

/// Does this pattern type record per-record evidence?
///
/// Four miners derive a pattern from aggregates and write no `pattern_evidence`
/// rows at all (`co_occurrence`, `valence_trend`, `entity_hub`, `entity_bridge`).
/// For them the count is *unknown*, not zero — reporting `0` would claim "we
/// looked and found none", which is a different and false statement.
pub fn evidence_is_tracked(pattern_type: &str) -> bool {
    !matches!(
        pattern_type,
        "co_occurrence" | "valence_trend" | "entity_hub" | "entity_bridge"
    )
}

/// `(total, tombstoned)` evidence rows for one pattern, counted at read time.
///
/// `pattern_evidence` is append-only: `forget` tombstones the memory and leaves
/// the join row behind, so counting the join alone would report dead support as
/// live. The LEFT JOIN keeps a row whose memory is gone countable as *total*
/// (the support was genuinely recorded) while counting it as tombstoned.
///
/// No stored increments and no migration: a replica that tombstones a record
/// is reflected the next time anyone reads, which is the whole point.
pub fn pattern_evidence_counts(db: &YantrikDB, pattern_id: &str) -> Result<(i64, i64)> {
    let conn = db.conn();
    conn.query_row(
        "SELECT COUNT(pe.rid), \
                COALESCE(SUM(CASE WHEN m.rid IS NULL
                                   OR m.consolidation_status = 'tombstoned'
                             THEN 1 ELSE 0 END), 0) \
           FROM pattern_evidence pe \
           LEFT JOIN memories m ON m.rid = pe.rid \
          WHERE pe.pattern_id = ?1",
        rusqlite::params![pattern_id],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )
    .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_seed(seed: f32, dim: usize) -> Vec<f32> {
        let raw: Vec<f32> = (0..dim)
            .map(|i| (seed * (i as f32 + 1.0) * 1.7).sin() + (seed * (i as f32 + 2.0) * 0.3).cos())
            .collect();
        let norm: f32 = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        raw.iter().map(|x| x / norm).collect()
    }

    #[test]
    fn test_evidence_is_tracked_marks_aggregate_miners_untracked() {
        // The four miners that derive a pattern from aggregates write no
        // pattern_evidence rows. Reporting 0 for them would claim "we looked
        // and found none"; the answer is "not tracked" (None in Python).
        for t in [
            "co_occurrence",
            "valence_trend",
            "entity_hub",
            "entity_bridge",
        ] {
            assert!(!evidence_is_tracked(t), "{t} should be untracked");
        }
        for t in ["temporal_cluster", "causal", "some_future_type"] {
            assert!(evidence_is_tracked(t), "{t} should be tracked");
        }
    }

    #[test]
    fn test_pattern_evidence_counts_splits_tombstoned_from_total() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let mut rids = Vec::new();
        for i in 0..3 {
            let rid = db
                .record(
                    &format!("support {i}"),
                    "episodic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &vec_seed(700.0 + i as f32, 8),
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            rids.push(rid);
        }
        db.conn()
            .execute(
                "INSERT INTO patterns (pattern_id, pattern_type, status, confidence, \
                 description, evidence_rids, entity_names, context, first_seen, \
                 last_confirmed, occurrence_count, hlc, origin_actor) \
                 VALUES ('p1', 'temporal_cluster', 'active', 0.5, 'd', '[]', '[]', '{}', 0.0, 0.0, 1, x'0000000000000000', 'test')",
                [],
            )
            .unwrap();
        for rid in &rids {
            db.conn()
                .execute(
                    "INSERT INTO pattern_evidence (pattern_id, rid) VALUES ('p1', ?1)",
                    params![rid],
                )
                .unwrap();
        }

        assert_eq!(pattern_evidence_counts(&db, "p1").unwrap(), (3, 0));

        // One support is forgotten: the join row stays, the memory does not.
        db.forget(&rids[0]).unwrap();
        assert_eq!(
            pattern_evidence_counts(&db, "p1").unwrap(),
            (3, 1),
            "total keeps the recorded support; exactly one is tombstoned"
        );

        // A pattern with no evidence rows at all is a 0 for a tracked type.
        assert_eq!(
            pattern_evidence_counts(&db, "no-such-pattern").unwrap(),
            (0, 0)
        );
    }

    #[test]
    fn test_uuid_shaped_recognises_record_ids_and_spares_real_names() {
        assert!(crate::knowledge::graph::is_uuid_shaped(
            "01a21c67-9585-7268-ac2b-ed34ae58a8a8"
        ));
        assert!(crate::knowledge::graph::is_uuid_shaped(
            "01A21C67-9585-7268-AC2B-ED34AE58A8A8"
        ));
        assert!(crate::knowledge::graph::is_uuid_shaped(
            "01a21c6795857268ac2bed34ae58a8a8"
        ));
        // Real names that a naive hex rule would eat.
        assert!(!crate::knowledge::graph::is_uuid_shaped("ed25519"));
        assert!(!crate::knowledge::graph::is_uuid_shaped("face2face"));
        assert!(!crate::knowledge::graph::is_uuid_shaped("A380"));
        assert!(!crate::knowledge::graph::is_uuid_shaped("C0FFEE"));
        assert!(!crate::knowledge::graph::is_uuid_shaped(
            "01a21c67_9585_7268_ac2b_ed34ae58a8a8"
        ));
        assert!(!crate::knowledge::graph::is_uuid_shaped(
            "01a21c67-9585-7268-ac2b-ed34ae58a8"
        ));
    }

    #[test]
    fn test_entity_label_shows_a_snippet_for_a_record_and_the_name_otherwise() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rid = db
            .record(
                "Redis is the cache layer for the API gateway and it runs on port 6379.",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec_seed(900.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let conn = db.conn();
        let label = entity_label(&db, &conn, &rid);
        assert!(
            label.contains("Redis is the cache layer"),
            "a record id must render as readable text, got {label:?}"
        );
        assert!(
            !label.contains(&rid),
            "the description must not print the raw id"
        );
        drop(conn);
        let conn2 = db.conn();
        assert_eq!(entity_label(&db, &conn2, "API"), "API");
    }

    #[test]
    fn test_remine_refreshes_an_existing_mislabelled_pattern_in_place() {
        // The #326 defect left already-persisted rows with the old weekday
        // label, because dedup matched them and only the counters moved.
        // After the description refresh, a re-mine must correct the text of
        // the SAME row: same pattern id, one row, evidence untouched.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for i in 0..9 {
            let rid = db
                .record(
                    &format!("remine {i}"),
                    "episodic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &vec_seed(1100.0 + i as f32, 8),
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            db.conn()
                .execute(
                    "UPDATE memories SET created_at = ?1 WHERE rid = ?2",
                    params![1_795_651_200.0 + (i as f64) * 60.0, rid],
                )
                .unwrap();
        }

        let mined = mine_temporal_clusters(&db, &PatternConfig::default()).unwrap();
        assert_eq!(mined.len(), 1);
        let raw = &mined[0];
        let dedup = serde_json::json!({"dedup_key": raw.dedup_key}).to_string();

        // A row from before the fix: right dedup key, wrong text, fixed id.
        let conn = db.conn();
        conn.execute(
            "INSERT INTO patterns (pattern_id, pattern_type, status, confidence, \
             description, evidence_rids, entity_names, context, first_seen, \
             last_confirmed, occurrence_count, hlc, origin_actor) \
             VALUES ('stale-row', 'temporal_cluster', 'active', 0.1, \
                     'STALE LABEL from before the rendering fix (999 events)', '[]', '[]', \
                     ?1, 0.0, 0.0, 1, x'0000000000000000', 'test')",
            params![dedup],
        )
        .unwrap();
        // Seed REAL evidence rows. Without them the "unchanged" assertion
        // below compares 0 with 0 and passes even if the refresh deletes
        // evidence — a vacuous guard, found by review.
        let mut seeded_rids: Vec<String> = conn
            .prepare("SELECT rid FROM memories ORDER BY rid LIMIT 3")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        seeded_rids.truncate(2);
        for rid in &seeded_rids {
            conn.execute(
                "INSERT OR IGNORE INTO pattern_evidence (pattern_id, rid) VALUES ('stale-row', ?1)",
                params![rid],
            )
            .unwrap();
        }
        let before_evidence: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM pattern_evidence WHERE pattern_id = 'stale-row'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            before_evidence, 2,
            "fixture check: evidence must exist to be preserved"
        );
        drop(conn);

        let created = upsert_pattern(&db, raw, 1_800_000_000.0).unwrap();
        assert!(!created, "the existing row must be matched, not duplicated");

        let conn = db.conn();
        let rows: Vec<(String, String)> = conn
            .prepare(
                "SELECT pattern_id, description FROM patterns \
                 WHERE json_extract(context, '$.dedup_key') = json_extract(?1, '$.dedup_key')",
            )
            .unwrap()
            .query_map(params![dedup], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(rows.len(), 1, "a re-mine must not create a duplicate row");
        assert_eq!(rows[0].0, "stale-row", "the pattern id must survive");
        assert_ne!(
            raw.description, "STALE LABEL from before the rendering fix (999 events)",
            "fixture check: the seeded text must differ from what mining produces, otherwise this cannot fail"
        );
        assert_eq!(
            rows[0].1, raw.description,
            "the stale label must be replaced by the freshly mined one"
        );
        let after_evidence: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM pattern_evidence WHERE pattern_id = 'stale-row'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            before_evidence, after_evidence,
            "refreshing a description must not change evidence semantics"
        );
        assert_eq!(
            before_evidence, 2,
            "the seeded evidence must still be there"
        );
        // Read back every column the matched path writes, so a future
        // parameter-order mistake cannot go unnoticed.
        let (count, conf): (i64, f64) = conn
            .query_row(
                "SELECT occurrence_count, confidence FROM patterns WHERE pattern_id = 'stale-row'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        // v0.25 changes what this column means: `occurrence_count` moves only
        // when the observation count grows. Re-scoring a legacy row (this one
        // has no `mentions` yet) and re-observing unchanged evidence are not
        // confirmations — counting them was the defect #343 fixes. The row is
        // still refreshed in place, which is what this test guards.
        assert_eq!(
            count, 1,
            "a re-score is not a confirmation: the occurrence count must not move"
        );
        // A re-score takes the measured value (capped at 0.99, the same ceiling
        // every miner's confidence has) instead of `MAX(confidence, measured)`:
        // a legacy row's 1.0 was a formula artefact, and keeping it would let it
        // outrank every measured row forever.
        assert!(
            (conf - raw.confidence.min(0.99)).abs() < 1e-9,
            "the re-score takes the measured value, got {conf}"
        );
    }

    #[test]
    fn evidence_stays_inside_the_dominant_namespace() {
        // Review point 6: a trigger whose rids span two namespaces is dropped
        // by `drop_cross_namespace_triggers`, so evidence has to come from one.
        let rows = vec![
            ("r1".to_string(), "narrow".to_string()),
            ("r2".to_string(), "wide".to_string()),
            ("r3".to_string(), "wide".to_string()),
            ("r4".to_string(), "wide".to_string()),
        ];
        let (sample, count) = sample_from_dominant_namespace(rows, 10);
        assert_eq!(
            sample,
            vec!["r4".to_string(), "r3".to_string(), "r2".to_string()]
        );
        assert_eq!(count, 3, "the count belongs to the sampled namespace");
    }

    #[test]
    fn test_forgotten_text_never_reappears_in_a_label() {
        // forget() does not scrub `memories.text`; it only flips
        // consolidation_status to 'tombstoned'. An unfiltered read in
        // `entity_label` therefore printed forgotten content into a pattern
        // description, which defeats the forget.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let secret = "The api key rotates every ninety days.";
        let rid = db
            .record(
                secret,
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec_seed(1300.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        // Positive control: while active, the label really is the snippet.
        let conn = db.conn();
        let label = entity_label(&db, &conn, &rid);
        assert!(
            label.contains("api key rotates"),
            "positive control: an active record must render its text, got {label:?}"
        );
        drop(conn);

        db.forget(&rid).unwrap();

        let conn = db.conn();
        let label = entity_label(&db, &conn, &rid);
        assert!(
            !label.contains("api key rotates"),
            "the forgotten text must not reappear in a label, got {label:?}"
        );
        assert_eq!(label, rid, "an unresolvable record falls back to its name");
        drop(conn);

        // Re-mining must not resurrect it either.
        let _ = mine_patterns(&db, &PatternConfig::default()).unwrap();
        for p in get_patterns(&db, None, None, 200).unwrap() {
            assert!(
                !p.description.contains("api key rotates"),
                "a mined pattern must not quote a forgotten record: {:?}",
                p.description
            );
        }
    }

    #[test]
    fn test_encrypted_store_labels_show_plaintext_never_ciphertext() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("enc.db");
        let mut key = [0u8; 32];
        key[0] = 7;
        let db = YantrikDB::new_encrypted(path.to_str().unwrap(), 8, &key).unwrap();
        let secret = "Rotate the signing key before the quarter ends.";
        let rid = db
            .record(
                secret,
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec_seed(1400.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        let conn = db.conn();
        let stored: String = conn
            .query_row(
                "SELECT text FROM memories WHERE rid = ?1",
                params![rid],
                |r| r.get(0),
            )
            .unwrap();
        assert_ne!(
            stored, secret,
            "the fixture must actually be encrypted at rest"
        );

        let label = entity_label(&db, &conn, &rid);
        assert!(
            label.contains("signing key"),
            "positive control: the label must show the decrypted text, got {label:?}"
        );
        assert!(
            !label.contains(&stored[..8.min(stored.len())]),
            "the label must never print ciphertext, got {label:?}"
        );
    }

    #[test]
    fn test_persisted_description_is_corrected_after_forget_and_remine() {
        // A description that already quotes a
        // record, the record is forgotten, and the same row is re-mined.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let secret = "The api key rotates every ninety days.";
        let rid = db
            .record(
                secret,
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec_seed(1600.0, 8),
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        // Three shared neighbours so co_occurrence fires between the record
        // and a plain name.
        for t in ["Hub A", "Hub B", "Hub C"] {
            db.relate(&rid, t, "related_to", 1.0).unwrap();
            db.relate("Partner", t, "related_to", 1.0).unwrap();
        }

        let _ = mine_patterns(&db, &PatternConfig::default()).unwrap();
        let before = get_patterns(&db, Some("co_occurrence"), None, 50).unwrap();
        let row = before
            .iter()
            .find(|p| p.description.contains("api key rotates"))
            .expect("the first mine must quote the record's text");
        let pid = row.pattern_id.clone();

        db.forget(&rid).unwrap();
        let _ = mine_patterns(&db, &PatternConfig::default()).unwrap();

        let after = get_patterns(&db, Some("co_occurrence"), None, 50).unwrap();
        let same: Vec<_> = after.iter().filter(|p| p.pattern_id == pid).collect();
        assert_eq!(same.len(), 1, "the re-mine must not duplicate the row");
        assert!(
            !same[0].description.contains("api key rotates"),
            "the stale description must be corrected, got {:?}",
            same[0].description
        );
        assert!(
            same[0].description.contains(&rid),
            "the corrected label falls back to the rid, got {:?}",
            same[0].description
        );
    }

    #[test]
    fn evidence_cap_and_ties_are_deterministic() {
        // Equal mention counts must not alternate between runs: the tie breaks
        // on the namespace name, and the cap truncates the newest-first list.
        let rows = vec![
            ("b1".to_string(), "beta".to_string()),
            ("a1".to_string(), "alpha".to_string()),
            ("a2".to_string(), "alpha".to_string()),
            ("b2".to_string(), "beta".to_string()),
        ];
        let first = sample_from_dominant_namespace(rows.clone(), 1);
        let second = sample_from_dominant_namespace(rows, 1);
        assert_eq!(first, second, "same store must give the same sample");
        assert_eq!(first.0, vec!["a2".to_string()]);
        assert_eq!(
            first.1, 2,
            "the count is taken before the cap: capping the list must not cap \
             the number of observations a confirmation is decided on"
        );
    }

    #[test]
    fn test_mine_patterns_empty_db() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let result = mine_patterns(&db, &PatternConfig::default()).unwrap();
        assert_eq!(result.new_patterns, 0);
        assert_eq!(result.updated_patterns, 0);
        assert_eq!(result.stale_patterns, 0);
    }

    #[test]
    fn test_entity_hub_detection() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Create a hub with 6 edges
        for i in 0..6 {
            db.relate("Alice", &format!("target_{i}"), &format!("rel_{i}"), 1.0)
                .unwrap();
        }

        let config = PatternConfig {
            entity_hub_min_degree: 5,
            ..Default::default()
        };
        let hubs = mine_entity_hubs(&db, &config).unwrap();
        assert!(!hubs.is_empty());
        assert!(hubs[0].description.contains("Alice"));
    }

    #[test]
    fn test_co_occurrence_basic() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        // Create shared connections: Alice and Bob both connected to 3 memories
        for i in 0..3 {
            let target = format!("mem_{i}");
            db.relate("Alice", &target, "is_about", 1.0).unwrap();
            db.relate("Bob", &target, "is_about", 1.0).unwrap();
        }

        let config = PatternConfig {
            co_occurrence_min_count: 3,
            ..Default::default()
        };
        let co = mine_co_occurrence(&db, &config).unwrap();
        assert!(!co.is_empty());
        assert!(co[0].description.contains("Alice") || co[0].description.contains("Bob"));
    }

    #[test]
    fn test_pattern_upsert_updates_existing() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let raw = RawPattern {
            pattern_type: "entity_hub".to_string(),
            confidence: 0.7,
            description: "test pattern".to_string(),
            evidence_rids: vec![],
            entity_names: vec!["Alice".to_string()],
            context: serde_json::json!({}),
            dedup_key: "entity_hub:Alice".to_string(),
        };

        let ts = now();
        let is_new = upsert_pattern(&db, &raw, ts).unwrap();
        assert!(is_new);

        // Second upsert should update, not create
        let is_new2 = upsert_pattern(&db, &raw, ts + 1.0).unwrap();
        assert!(!is_new2);

        // …but with the SAME (here: empty) evidence it is a re-observation, not
        // a confirmation. The old contract incremented the count on every run,
        // which manufactured conviction from nothing. A miner that carries no
        // evidence has no independent observation to confirm on.
        let patterns = get_patterns(&db, Some("entity_hub"), None, 10).unwrap();
        assert_eq!(patterns.len(), 1);
        assert_eq!(patterns[0].occurrence_count, 1);
        // JSON round-trips the float with fewer digits, so compare within a
        // hundredth of a second instead of bit-exactly.
        let last_seen = patterns[0]
            .context
            .get("last_seen")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        assert!(
            (last_seen - (ts + 1.0)).abs() < 0.01,
            "re-observation is recorded as seen, not as confirmed (last_seen={last_seen})"
        );
    }

    #[test]
    fn test_stale_pattern_expiry() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let raw = RawPattern {
            pattern_type: "entity_hub".to_string(),
            confidence: 0.7,
            description: "old pattern".to_string(),
            evidence_rids: vec![],
            entity_names: vec!["OldEntity".to_string()],
            context: serde_json::json!({}),
            dedup_key: "entity_hub:OldEntity".to_string(),
        };

        let old_ts = now() - 86400.0 * 60.0; // 60 days ago
        upsert_pattern(&db, &raw, old_ts).unwrap();

        let stale = expire_stale_patterns(&db, now(), 30.0 * 86400.0).unwrap();
        assert_eq!(stale, 1);

        let patterns = get_patterns(&db, None, Some("stale"), 10).unwrap();
        assert_eq!(patterns.len(), 1);
    }

    // ── #324: dedup sees every status ──

    fn hub(name: &str) -> RawPattern {
        RawPattern {
            pattern_type: "entity_hub".to_string(),
            confidence: 0.7,
            description: format!("{name} hub"),
            evidence_rids: vec![],
            entity_names: vec![name.to_string()],
            context: serde_json::json!({}),
            dedup_key: format!("entity_hub:{name}"),
        }
    }

    /// `(pattern_id, status, last_seen, revived_count)` for every row under a key,
    /// ordered by id.
    fn rows_for(db: &YantrikDB, key: &str) -> Vec<(String, String, f64, i64)> {
        let conn = db.conn();
        let mut stmt = conn
            .prepare(
                "SELECT pattern_id, status, \
                   COALESCE(json_extract(context, '$.last_seen'), 0), \
                   COALESCE(json_extract(context, '$.revived_count'), 0) \
                 FROM patterns WHERE json_extract(context, '$.dedup_key') = ?1 \
                 ORDER BY pattern_id",
            )
            .unwrap();
        stmt.query_map(params![key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect()
    }

    /// Copy a row under a new id, as the pre-#324 code did when it re-inserted
    /// a pattern it could not see.
    fn seed_duplicate(db: &YantrikDB, of: &str, new_id: &str, status: &str, last_confirmed: f64) {
        db.conn()
            .execute(
                "INSERT INTO patterns (pattern_id, pattern_type, status, confidence, description, \
                   evidence_rids, entity_names, context, first_seen, last_confirmed, \
                   occurrence_count, hlc, origin_actor) \
                 SELECT ?2, pattern_type, ?3, confidence, description, evidence_rids, \
                   entity_names, json_set(context, '$.last_seen', ?4), first_seen, ?4, \
                   occurrence_count, hlc, origin_actor \
                 FROM patterns WHERE pattern_id = ?1",
                params![of, new_id, status, last_confirmed],
            )
            .unwrap();
    }

    fn set_status(db: &YantrikDB, id: &str, status: &str, last_confirmed: f64) {
        db.conn()
            .execute(
                "UPDATE patterns SET status = ?2, last_confirmed = ?3, \
                   context = json_set(context, '$.last_seen', ?3) WHERE pattern_id = ?1",
                params![id, status, last_confirmed],
            )
            .unwrap();
    }

    #[test]
    fn a_stale_pattern_found_again_is_revived_not_duplicated() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let old_ts = now() - 86400.0 * 60.0;
        assert!(upsert_pattern(&db, &hub("Alice"), old_ts).unwrap());
        assert_eq!(
            expire_stale_patterns(&db, now(), 30.0 * 86400.0).unwrap(),
            1
        );
        let before = rows_for(&db, "entity_hub:Alice");
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].1, "stale");

        let ts = now();
        assert!(
            !upsert_pattern(&db, &hub("Alice"), ts).unwrap(),
            "a stale pattern found again is not a new pattern"
        );

        let after = rows_for(&db, "entity_hub:Alice");
        assert_eq!(after.len(), 1, "no second row under the same key");
        assert_eq!(after[0].0, before[0].0, "the same row comes back");
        assert_eq!(after[0].1, "active");
        assert!(
            (after[0].2 - ts).abs() < 0.01,
            "revival records the sighting"
        );
        assert_eq!(after[0].3, 1);

        // A revival is not a confirmation: same (empty) evidence, count unchanged.
        let p = &get_patterns(&db, Some("entity_hub"), None, 10).unwrap()[0];
        assert_eq!(p.occurrence_count, 1);
    }

    #[test]
    fn a_status_set_deliberately_is_matched_but_never_undone() {
        // `stale` is the only status the engine sets on its own. Any other one
        // was set on purpose; finding the pattern again must neither undo it
        // nor insert a fresh active copy beside it.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        assert!(upsert_pattern(&db, &hub("Alice"), 1000.0).unwrap());
        let id = rows_for(&db, "entity_hub:Alice")[0].0.clone();
        set_status(&db, &id, "dismissed", 1000.0);

        assert!(!upsert_pattern(&db, &hub("Alice"), 2000.0).unwrap());

        let rows = rows_for(&db, "entity_hub:Alice");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1, "dismissed");
        assert_eq!(rows[0].3, 0, "nothing was revived");
    }

    #[test]
    fn existing_duplicates_resolve_to_the_active_row() {
        // A store written before #324 can hold one active row plus stale copies
        // under one key. The active one is in use; a newer stale copy must not
        // win, and nothing new is inserted.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        assert!(upsert_pattern(&db, &hub("Alice"), 1000.0).unwrap());
        let active = rows_for(&db, "entity_hub:Alice")[0].0.clone();
        seed_duplicate(&db, &active, "zz-stale-newer", "stale", 5000.0);

        assert!(!upsert_pattern(&db, &hub("Alice"), 9000.0).unwrap());

        let rows = rows_for(&db, "entity_hub:Alice");
        assert_eq!(rows.len(), 2, "no third row");
        let a = rows.iter().find(|r| r.0 == active).unwrap();
        let s = rows.iter().find(|r| r.0 == "zz-stale-newer").unwrap();
        assert_eq!(a.1, "active");
        assert!(
            (a.2 - 9000.0).abs() < 0.01,
            "the active row took the sighting"
        );
        assert_eq!(s.1, "stale", "the stale copy is left alone");
        assert!((s.2 - 5000.0).abs() < 0.01);
    }

    #[test]
    fn stale_only_duplicates_revive_the_most_recent_one() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        assert!(upsert_pattern(&db, &hub("Alice"), 1000.0).unwrap());
        let first = rows_for(&db, "entity_hub:Alice")[0].0.clone();
        set_status(&db, &first, "stale", 1000.0);
        seed_duplicate(&db, &first, "00-stale-newer", "stale", 2000.0);
        seed_duplicate(&db, &first, "zz-stale-oldest", "stale", 500.0);

        assert!(!upsert_pattern(&db, &hub("Alice"), 9000.0).unwrap());

        let rows = rows_for(&db, "entity_hub:Alice");
        assert_eq!(rows.len(), 3, "no fourth row");
        let active: Vec<_> = rows.iter().filter(|r| r.1 == "active").collect();
        assert_eq!(active.len(), 1, "exactly one row comes back");
        assert_eq!(
            active[0].0, "00-stale-newer",
            "the one with the most recent evidence"
        );
    }

    #[test]
    fn mining_after_expiry_revives_instead_of_duplicating() {
        // The use, not the unit: two mining runs with an expiry between them,
        // which is the cycle that grew one extra row per key every 30 days.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for i in 0..6 {
            db.relate("Alice", &format!("target_{i}"), &format!("rel_{i}"), 1.0)
                .unwrap();
        }
        let config = PatternConfig {
            entity_hub_min_degree: 5,
            ..Default::default()
        };

        let first = mine_patterns(&db, &config).unwrap();
        assert!(first.new_patterns > 0, "the hub is mined");
        let mined = db
            .conn()
            .query_row("SELECT COUNT(*) FROM patterns", [], |r| r.get::<_, i64>(0))
            .unwrap();

        let expired = expire_stale_patterns(&db, now() + 31.0 * 86400.0, 30.0 * 86400.0).unwrap();
        assert_eq!(expired as i64, mined, "every pattern aged out");

        let second = mine_patterns(&db, &config).unwrap();
        assert_eq!(second.new_patterns, 0, "nothing is new the second time");

        let (total, active, keys): (i64, i64, i64) = db
            .conn()
            .query_row(
                "SELECT COUNT(*), SUM(status = 'active'), \
                   COUNT(DISTINCT pattern_type || '|' || json_extract(context, '$.dedup_key')) \
                 FROM patterns",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(total, mined, "one row per pattern, as before the expiry");
        assert_eq!(keys, total, "one row per key");
        assert_eq!(active, total, "every re-mined pattern is active again");
    }

    #[test]
    fn test_valence_trend_detection() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let ts = now();

        // Create baseline memories (weeks 2-4) with neutral valence
        for i in 0..10 {
            let rid = db
                .record(
                    &format!("baseline {i}"),
                    "episodic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &vec_seed(i as f32, 8),
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            let age = 86400.0 * (14.0 + i as f64); // 14-24 days ago
            db.conn()
                .execute(
                    "UPDATE memories SET created_at = ?1 WHERE rid = ?2",
                    params![ts - age, rid],
                )
                .unwrap();
        }

        // Create recent memories (last 7 days) with strongly negative valence
        for i in 0..5 {
            let rid = db
                .record(
                    &format!("recent negative {i}"),
                    "episodic",
                    0.5,
                    -0.8,
                    604800.0,
                    &serde_json::json!({}),
                    &vec_seed(100.0 + i as f32, 8),
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            let age = 86400.0 * (1.0 + i as f64); // 1-5 days ago
            db.conn()
                .execute(
                    "UPDATE memories SET created_at = ?1 WHERE rid = ?2",
                    params![ts - age, rid],
                )
                .unwrap();
        }

        let config = PatternConfig::default();
        let trends = mine_valence_trends(&db, &config).unwrap();
        assert!(!trends.is_empty());
        assert_eq!(trends[0].pattern_type, "valence_trend");
    }

    #[test]
    fn test_temporal_cluster_label_matches_known_weekdays() {
        // Expectations are hardcoded from independently verified UTC dates, not
        // derived from the implementation: 2026-11-26 is a Thursday,
        // 2026-11-28 Saturday, 2026-11-29 Sunday, 2026-12-02 Wednesday.
        let cases = [
            (1_795_651_200.0_f64, "Thursday 0:00"),
            (1_795_824_000.0, "Saturday 0:00"),
            (1_795_910_400.0, "Sunday 0:00"),
            (1_796_169_600.0, "Wednesday 0:00"),
        ];

        for (midnight, expected) in cases {
            let db = YantrikDB::new(":memory:", 8).unwrap();
            for i in 0..9 {
                let rid = db
                    .record(
                        &format!("cluster {expected} {i}"),
                        "episodic",
                        0.5,
                        0.0,
                        604800.0,
                        &serde_json::json!({}),
                        &vec_seed(300.0 + i as f32, 8),
                        "default",
                        0.8,
                        "general",
                        "user",
                        None,
                    )
                    .unwrap();
                db.conn()
                    .execute(
                        "UPDATE memories SET created_at = ?1 WHERE rid = ?2",
                        params![midnight + (i as f64) * 60.0, rid],
                    )
                    .unwrap();
            }

            let clusters = mine_temporal_clusters(&db, &PatternConfig::default()).unwrap();
            assert_eq!(
                clusters.len(),
                1,
                "one hour-of-week bucket must produce exactly one cluster"
            );
            assert_eq!(
                clusters[0].context["label"], expected,
                "bucket label must name the weekday of its own instant"
            );
        }
    }

    #[test]
    fn test_temporal_cluster_ignores_invalid_timestamps() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for i in 0..9 {
            let rid = db
                .record(
                    &format!("invalid ts {i}"),
                    "episodic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &vec_seed(500.0 + i as f32, 8),
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            // A negative instant saturates to 0 on an `as u64` cast and would
            // otherwise be reported as "Thursday 0:00".
            db.conn()
                .execute(
                    "UPDATE memories SET created_at = -1.0 WHERE rid = ?1",
                    params![rid],
                )
                .unwrap();
        }

        let clusters = mine_temporal_clusters(&db, &PatternConfig::default()).unwrap();
        assert!(
            clusters.is_empty(),
            "an invalid created_at must not be labelled as a weekday"
        );
    }
}

#[cfg(test)]
mod evidence_history_tests {
    use super::*;
    use crate::engine::YantrikDB;

    fn bridge(rids: &[&str], mentions: u64, strength: f64) -> RawPattern {
        RawPattern {
            pattern_type: "entity_bridge".to_string(),
            confidence: strength,
            description: "'X' bridges 2 domains".to_string(),
            evidence_rids: rids.iter().map(|s| s.to_string()).collect(),
            entity_names: vec!["X".to_string()],
            context: serde_json::json!({ "mentions": mentions }),
            dedup_key: "entity_bridge:X".to_string(),
        }
    }

    fn row(db: &YantrikDB) -> (f64, i64, f64, String) {
        db.conn()
            .query_row(
                "SELECT confidence, occurrence_count, last_confirmed, context \
                 FROM patterns WHERE pattern_type = 'entity_bridge'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap()
    }

    fn ctx_u64(context: &str, key: &str) -> u64 {
        let v: serde_json::Value = serde_json::from_str(context).unwrap();
        v.get(key).and_then(|x| x.as_u64()).unwrap_or(0)
    }

    /// The distinction this test pins: re-observing the SAME evidence is not a
    /// confirmation. Only a new belegstelle raises epistemic confidence; a lost
    /// one lowers it. Without this, every mining run manufactured conviction.
    #[test]
    fn reobservation_is_not_confirmation_new_evidence_is() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        assert!(upsert_pattern(&db, &bridge(&["a", "b"], 2, 0.80), 1000.0).unwrap());

        let (c0, occ0, lc0, ctx0) = row(&db);
        assert!(
            (c0 - 0.80).abs() < 1e-9,
            "first observation = measured strength"
        );
        assert_eq!(occ0, 1);
        assert_eq!(ctx_u64(&ctx0, "confirmation_count"), 0);

        // Same two belegstellen again: nothing may move except `last_seen`.
        assert!(!upsert_pattern(&db, &bridge(&["a", "b"], 2, 0.80), 2000.0).unwrap());
        let (c1, occ1, lc1, ctx1) = row(&db);
        assert!(
            (c1 - c0).abs() < 1e-9,
            "re-observation must not raise confidence"
        );
        assert_eq!(occ1, occ0, "re-observation must not count as an occurrence");
        assert!((lc1 - lc0).abs() < 1e-9, "last_confirmed must not move");
        let v1: serde_json::Value = serde_json::from_str(&ctx1).unwrap();
        assert_eq!(v1.get("last_seen").and_then(|x| x.as_f64()), Some(2000.0));

        // One genuinely new rid: this IS a confirmation.
        assert!(!upsert_pattern(&db, &bridge(&["a", "b", "c"], 3, 0.80), 3000.0).unwrap());
        let (c2, occ2, lc2, ctx2) = row(&db);
        assert!(c2 > c1, "new evidence must raise confidence: {c2} > {c1}");
        assert!(c2 < 0.99);
        assert_eq!(occ2, 2, "one independent confirmation");
        assert!((lc2 - 3000.0).abs() < 1e-9);
        assert_eq!(ctx_u64(&ctx2, "confirmation_count"), 1);

        // Observations fall: a thinner basis, not a contradiction. Nothing was
        // observed against the pattern, so the contradicting counter stays at
        // zero and the loss gets its own counter.
        assert!(!upsert_pattern(&db, &bridge(&["a"], 1, 0.80), 4000.0).unwrap());
        let (c3, occ3, lc3, ctx3) = row(&db);
        assert!(
            c3 < c2,
            "fewer observations must lower confidence: {c3} < {c2}"
        );
        assert_eq!(occ3, occ2, "a thinner basis is not an occurrence");
        assert!((lc3 - lc2).abs() < 1e-9, "it does not confirm either");
        assert_eq!(
            ctx_u64(&ctx3, "contradiction_count"),
            0,
            "nothing contradicted the pattern"
        );
        assert_eq!(ctx_u64(&ctx3, "evidence_lost_count"), 1);
    }

    /// The two representations of one fact must agree: the JSON column and the
    /// join table. A divergence would let one reader see evidence the other
    /// does not.
    #[test]
    fn evidence_column_and_join_table_agree() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        upsert_pattern(&db, &bridge(&["a", "b"], 2, 0.80), 1000.0).unwrap();
        upsert_pattern(&db, &bridge(&["a", "b", "c"], 3, 0.80), 2000.0).unwrap();

        let (json_len, rows): (i64, i64) = db
            .conn()
            .query_row(
                "SELECT json_array_length(p.evidence_rids), \
                        (SELECT COUNT(*) FROM pattern_evidence e WHERE e.pattern_id = p.pattern_id) \
                 FROM patterns p WHERE p.pattern_type = 'entity_bridge'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(json_len, 3, "merged JSON column");
        assert_eq!(rows, 3, "and the join table must have the same three rids");
    }
}

#[cfg(test)]
mod miner_evidence_tests {
    use super::*;
    use crate::engine::YantrikDB;

    fn rec(db: &YantrikDB, text: &str, domain: &str, seed: f32) -> String {
        db.record(
            text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &[seed, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "default",
            0.8,
            domain,
            "user",
            None,
        )
        .unwrap()
    }

    fn attach(db: &YantrikDB, rid: &str, entity: &str) {
        db.conn()
            .execute(
                "INSERT OR IGNORE INTO memory_entities (memory_rid, entity_name, entity_name_norm) \
                 VALUES (?1, ?2, ?3)",
                params![rid, entity, entity.to_lowercase()],
            )
            .unwrap();
    }

    /// The corpus gives these miners nothing (no fresh edges, no recent
    /// valence), so a zero there proves nothing about the evidence path. This
    /// builds the data they need and checks that a hub names its memories.
    #[test]
    fn entity_hub_carries_the_memories_that_mention_it() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for i in 0..6 {
            let rid = rec(
                &db,
                &format!("note {i} about Alice"),
                "work",
                i as f32 + 1.0,
            );
            attach(&db, &rid, "Alice");
            db.relate("Alice", &format!("target_{i}"), "rel", 1.0)
                .unwrap();
        }
        let config = PatternConfig::default();
        let hubs = mine_entity_hubs(&db, &config).unwrap();
        let alice = hubs
            .iter()
            .find(|h| h.entity_names[0] == "Alice")
            .expect("hub");
        assert!(
            !alice.evidence_rids.is_empty(),
            "a hub must name the memories behind it"
        );
        assert_eq!(alice.evidence_rids.len(), 6);
        // absolute, saturating: 6 links -> 1 - e^-0.6
        assert!((alice.confidence - (1.0 - (-0.6f64).exp())).abs() < 1e-9);
        assert!(alice.confidence < 1.0, "no hub is a certainty");
    }

    #[test]
    fn co_occurrence_carries_the_memories_that_mention_both() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for i in 0..4 {
            let rid = rec(&db, &format!("shared {i}"), "work", i as f32 + 1.0);
            attach(&db, &rid, "Alice");
            attach(&db, &rid, "Bob");
            db.relate("Alice", &format!("mem_{i}"), "about", 1.0)
                .unwrap();
            db.relate("Bob", &format!("mem_{i}"), "about", 1.0).unwrap();
        }
        let co = mine_co_occurrence(&db, &PatternConfig::default()).unwrap();
        assert!(!co.is_empty());
        let pair = &co[0];
        assert_eq!(pair.evidence_rids.len(), 4);
        assert!(pair.confidence > 0.0 && pair.confidence < 1.0);
    }

    /// Review point A: the cap is a display limit, not the observation count.
    /// A hub with more mentions than the cap must report the true number or a
    /// later run can never see it grow.
    #[test]
    fn entity_hub_reports_the_true_count_beyond_the_cap() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let cap = ENTITY_BRIDGE_EVIDENCE_CAP as usize;
        for i in 0..cap + 6 {
            let rid = rec(
                &db,
                &format!("note {i} about Alice"),
                "work",
                i as f32 + 1.0,
            );
            attach(&db, &rid, "Alice");
        }
        // Six edges, seventy mentions: degree and mention count must not be
        // the same number, or the test cannot tell which one was recorded.
        for i in 0..6 {
            db.relate("Alice", &format!("target_{i}"), "rel", 1.0)
                .unwrap();
        }
        let hubs = mine_entity_hubs(&db, &PatternConfig::default()).unwrap();
        let alice = hubs
            .iter()
            .find(|h| h.entity_names[0] == "Alice")
            .expect("hub");
        assert_eq!(alice.evidence_rids.len(), cap, "the list stays capped");
        assert_eq!(alice.context["degree"].as_u64(), Some(6));
        assert_eq!(
            alice.context["mentions"].as_u64(),
            Some((cap + 6) as u64),
            "the count is the number of observations, not the number of listed rids"
        );
    }

    /// The same for a pair: `shared_count` counts edge overlap, `mentions`
    /// counts the memories that actually mention both.
    #[test]
    fn co_occurrence_reports_the_true_count_beyond_the_cap() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let cap = ENTITY_BRIDGE_EVIDENCE_CAP as usize;
        for i in 0..cap + 4 {
            let rid = rec(&db, &format!("shared {i}"), "work", i as f32 + 1.0);
            attach(&db, &rid, "Alice");
            attach(&db, &rid, "Bob");
        }
        // Six shared edge targets, sixty-eight shared memories: the two numbers
        // have to differ, or the test cannot tell which one was recorded.
        for i in 0..6 {
            db.relate("Alice", &format!("mem_{i}"), "about", 1.0)
                .unwrap();
            db.relate("Bob", &format!("mem_{i}"), "about", 1.0).unwrap();
        }
        let co = mine_co_occurrence(&db, &PatternConfig::default()).unwrap();
        let pair = co
            .iter()
            .find(|p| p.entity_names == vec!["Alice".to_string(), "Bob".to_string()])
            .expect("pair");
        assert_eq!(pair.evidence_rids.len(), cap);
        assert_eq!(pair.context["shared_count"].as_u64(), Some(6));
        assert_eq!(
            pair.context["mentions"].as_u64(),
            Some((cap + 4) as u64),
            "mentions is the true number of memories, shared_count is not"
        );
    }

    /// Review point A, the case that motivated it: forgetting one of the
    /// sampled rids pulls the next one into the list. That must be read as
    /// loss, never as a confirmation.
    #[test]
    fn losing_a_sampled_rid_is_not_a_confirmation() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let cap = ENTITY_BRIDGE_EVIDENCE_CAP as usize;
        for i in 0..cap + 1 {
            let rid = rec(
                &db,
                &format!("note {i} about Alice"),
                "work",
                i as f32 + 1.0,
            );
            attach(&db, &rid, "Alice");
        }
        let raw = |db: &YantrikDB| -> RawPattern {
            let conn = db.conn();
            let (evidence_rids, mentions) =
                evidence_for_entity(&conn, "Alice", ENTITY_BRIDGE_EVIDENCE_CAP).unwrap();
            RawPattern {
                pattern_type: "entity_hub".to_string(),
                confidence: 0.5,
                description: "'Alice' is a central entity".to_string(),
                evidence_rids,
                entity_names: vec!["Alice".to_string()],
                context: serde_json::json!({ "entity": "Alice", "mentions": mentions }),
                dedup_key: "entity_hub:Alice".to_string(),
            }
        };
        assert!(upsert_pattern(&db, &raw(&db), 1000.0).unwrap());

        let stored: Vec<String> = {
            let ev: String = db
                .conn()
                .query_row(
                    "SELECT evidence_rids FROM patterns WHERE pattern_type='entity_hub'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            serde_json::from_str(&ev).unwrap()
        };
        assert_eq!(stored.len(), cap);

        db.forget(&stored[0]).unwrap();
        upsert_pattern(&db, &raw(&db), 2000.0).unwrap();

        let (occ, ctx): (i64, String) = db
            .conn()
            .query_row(
                "SELECT occurrence_count, context FROM patterns WHERE pattern_type='entity_hub'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        let ctx: serde_json::Value = serde_json::from_str(&ctx).unwrap();
        assert_eq!(
            occ, 1,
            "pulling the 65th rid into the list is not a new observation"
        );
        assert_eq!(
            ctx.get("evidence_lost_count").and_then(|v| v.as_u64()),
            Some(1),
            "it is loss, and loss has its own counter"
        );
        assert_eq!(
            ctx.get("confirmation_count").and_then(|v| v.as_u64()),
            Some(0),
            "nothing was confirmed: the counter must not have moved"
        );
    }

    /// Review point E: a read error must not read as "no evidence".
    #[test]
    fn a_read_error_is_not_an_empty_evidence_list() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let rid = rec(&db, "note about Alice", "work", 1.0);
        attach(&db, &rid, "Alice");
        // A row that cannot be read as the declared type. The join still
        // matches, so the error happens while the rows are walked — dropping
        // it with `filter_map` would turn this into "Alice has no evidence".
        db.conn()
            .execute(
                "UPDATE memories SET namespace = x'0000' WHERE rid = ?1",
                params![rid],
            )
            .unwrap();
        let result = evidence_for_entity(&db.conn(), "Alice", ENTITY_BRIDGE_EVIDENCE_CAP);
        assert!(
            result.is_err(),
            "an unreadable row must propagate, not look like an entity with no memories"
        );
    }

    /// Review point B: rotation by slot alone cannot keep up — with K known
    /// bridges and five slots, a pattern is re-observed every K/5 runs, which
    /// outruns the staleness window. Every candidate re-derived in this run is
    /// an observation, so all of them get a fresh `last_seen`.
    #[test]
    fn every_known_bridge_above_threshold_gets_a_fresh_last_seen() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let entities: Vec<String> = (0..12).map(|i| format!("Bridge{i}")).collect();
        for entity in &entities {
            for domain in ["alpha", "beta", "gamma"] {
                for k in 0..3 {
                    let rid = rec(
                        &db,
                        &format!("{entity} in {domain} {k}"),
                        domain,
                        k as f32 + 1.0,
                    );
                    attach(&db, &rid, entity);
                }
            }
            db.conn()
                .execute(
                    "INSERT INTO patterns (pattern_id, pattern_type, status, confidence, \
                     description, evidence_rids, entity_names, context, first_seen, \
                     last_confirmed, occurrence_count, hlc, origin_actor) \
                     VALUES (?1, 'entity_bridge', 'active', 0.5, 'known', '[]', \
                             json_array(?2), json_object('dedup_key', ?3, 'last_seen', 1.0, \
                             'mentions', 9), 1.0, 1.0, 1, x'00', 'test')",
                    params![
                        format!("p-{entity}"),
                        entity,
                        format!("entity_bridge:{entity}")
                    ],
                )
                .unwrap();
        }

        let config = PatternConfig {
            entity_bridge_min_mentions_per_domain: 2,
            entity_bridge_min_domains: 2,
            entity_bridge_min_confidence: 0.0,
            entity_bridge_max: 5,
            ..Default::default()
        };
        mine_entity_bridges(&db, &config).unwrap();

        let refreshed: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM patterns WHERE pattern_type = 'entity_bridge' \
                 AND json_extract(context, '$.last_seen') > 1.0",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            refreshed, 12,
            "all twelve above-threshold bridges were observed, not only the five with a slot"
        );
    }
}

#[cfg(test)]
mod evidence_lifecycle_tests {
    use super::*;
    use crate::engine::YantrikDB;

    fn bridge(rids: &[&str], mentions: u64, strength: f64) -> RawPattern {
        RawPattern {
            pattern_type: "entity_bridge".to_string(),
            confidence: strength,
            description: "'X' bridges 2 domains".to_string(),
            evidence_rids: rids.iter().map(|s| s.to_string()).collect(),
            entity_names: vec!["X".to_string()],
            context: serde_json::json!({ "mentions": mentions }),
            dedup_key: "entity_bridge:X".to_string(),
        }
    }

    fn state(db: &YantrikDB) -> (f64, i64, String, String) {
        db.conn()
            .query_row(
                "SELECT confidence, occurrence_count, evidence_rids, context FROM patterns \
                 WHERE pattern_type = 'entity_bridge'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap()
    }

    fn ctx_u32(context: &str, key: &str) -> u32 {
        let v: serde_json::Value = serde_json::from_str(context).unwrap();
        v.get(key).and_then(|x| x.as_u64()).unwrap_or(0) as u32
    }

    /// Point 1: growth is decided on the TRUE count, not on the capped sample.
    /// The rids here never change — only the number of observations does.
    #[test]
    fn a_pattern_confirms_on_the_true_count_not_the_sample() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        assert!(upsert_pattern(&db, &bridge(&["a", "b"], 200, 0.80), 1000.0).unwrap());
        let (c0, occ0, _, _) = state(&db);

        // Same 64 sampled rids, 201 mentions: the sample would say "nothing",
        // the count says "one more observation".
        upsert_pattern(&db, &bridge(&["a", "b"], 201, 0.80), 2000.0);
        let (c1, occ1, _, _) = state(&db);
        assert!(
            c1 > c0,
            "a higher observation count must confirm: {c1} > {c0}"
        );
        assert_eq!(occ1, occ0 + 1);

        // Unchanged count: nothing moves.
        upsert_pattern(&db, &bridge(&["a", "b"], 201, 0.80), 3000.0);
        let (c2, occ2, _, _) = state(&db);
        assert!((c2 - c1).abs() < 1e-12);
        assert_eq!(occ2, occ1);
    }

    /// Point 2: fewer observations is a thinner basis, not a contradiction —
    /// and the evidence table must stay equal to the JSON column.
    #[test]
    fn lost_evidence_decays_without_contradicting_and_stays_in_sync() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        upsert_pattern(&db, &bridge(&["a", "b", "c"], 200, 0.80), 1000.0).unwrap();
        let (c0, _, _, _) = state(&db);

        upsert_pattern(&db, &bridge(&["a", "b"], 199, 0.80), 2000.0);
        let (c1, _, ev_json, context) = state(&db);

        assert!(c1 < c0, "fewer observations decay the confidence");
        assert_eq!(
            ctx_u32(&context, "contradiction_count"),
            0,
            "nothing was observed against the pattern"
        );
        assert_eq!(ctx_u32(&context, "evidence_lost_count"), 1);

        let json: Vec<String> = serde_json::from_str(&ev_json).unwrap();
        let rows: Vec<String> = db
            .conn()
            .prepare(
                "SELECT rid FROM pattern_evidence WHERE pattern_id = \
                      (SELECT pattern_id FROM patterns WHERE pattern_type='entity_bridge')",
            )
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();
        assert_eq!(json, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(rows, json, "the dropped rid must leave the join table too");
    }

    /// Review point C: the stored list is this run's sample. The union with the
    /// previous list grew past the cap with every confirmation, kept rids that
    /// had since been retired, and `sync_evidence` wrote the whole union back.
    #[test]
    fn confirmation_keeps_the_stored_evidence_at_the_cap() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let sample = |prefix: &str| -> Vec<String> {
            (0..ENTITY_BRIDGE_EVIDENCE_CAP)
                .map(|i| format!("{prefix}{i}"))
                .collect()
        };
        let raw = |rids: Vec<String>, mentions: u64| RawPattern {
            pattern_type: "entity_bridge".to_string(),
            confidence: 0.80,
            description: "'X' bridges 2 domains".to_string(),
            evidence_rids: rids,
            entity_names: vec!["X".to_string()],
            context: serde_json::json!({ "mentions": mentions }),
            dedup_key: "entity_bridge:X".to_string(),
        };

        upsert_pattern(&db, &raw(sample("old"), 200), 1000.0).unwrap();
        assert!(!upsert_pattern(&db, &raw(sample("new"), 260), 2000.0).unwrap());

        let (_, occ, ev_json, _) = state(&db);
        assert_eq!(occ, 2, "the higher count is a confirmation");
        let stored: Vec<String> = serde_json::from_str(&ev_json).unwrap();
        assert_eq!(
            stored.len(),
            ENTITY_BRIDGE_EVIDENCE_CAP as usize,
            "the stored list must not grow past the cap with each confirmation"
        );
        let mut expected = sample("new");
        expected.sort();
        assert_eq!(stored, expected, "this run's sample, not the union");

        let rows: Vec<String> = db
            .conn()
            .prepare(
                "SELECT rid FROM pattern_evidence WHERE pattern_id = \
                 (SELECT pattern_id FROM patterns WHERE pattern_type='entity_bridge') \
                 ORDER BY rid",
            )
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        let mut expected = sample("new");
        expected.sort();
        assert_eq!(rows, expected, "the table carries the same bounded set");
    }
}

#[cfg(test)]
mod legacy_migration_tests {
    use super::*;
    use crate::engine::YantrikDB;

    fn seed_legacy(db: &YantrikDB, confidence: f64) {
        // A production row is recent: `expire_stale_patterns` would otherwise
        // retire it before any miner can see it again, which is correct
        // behaviour but not what this test is about.
        let now = crate::time::now_secs();
        db.conn()
            .execute(
                "INSERT INTO patterns
                 (pattern_id, pattern_type, status, confidence, description, evidence_rids,
                  entity_names, context, first_seen, last_confirmed, occurrence_count, hlc,
                  origin_actor)
                 VALUES ('legacy1', 'entity_bridge', 'active', ?1, 'old formula', '[]',
                         '[\"X\"]',
                         json_object('dedup_key', 'entity_bridge:X', 'last_seen', ?2),
                         ?2, ?2, 1, x'00', 'test')",
                rusqlite::params![confidence, now],
            )
            .unwrap();
    }

    /// Point 4: a row from the old formula is re-scored, not damped, the first
    /// time a miner finds it again — and loses its 1.0 ceiling immediately.
    #[test]
    fn legacy_rows_are_capped_then_rescored() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        seed_legacy(&db, 1.0);

        // The cap runs with every mining pass, even if nothing is found.
        let config = PatternConfig {
            run_cross_domain: false,
            ..Default::default()
        };
        mine_patterns(&db, &config).unwrap();
        let capped: f64 = db
            .conn()
            .query_row(
                "SELECT confidence FROM patterns WHERE pattern_id='legacy1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            capped <= 0.99,
            "a legacy row must not outrank measured ones"
        );

        // Now the miner finds it again: the measured strength replaces the old value.
        let measured = RawPattern {
            pattern_type: "entity_bridge".to_string(),
            confidence: 0.70,
            description: "'X' bridges 2 domains".to_string(),
            evidence_rids: vec!["r1".to_string(), "r2".to_string()],
            entity_names: vec!["X".to_string()],
            context: serde_json::json!({"mentions": 120}),
            dedup_key: "entity_bridge:X".to_string(),
        };
        upsert_pattern(&db, &measured, 50.0).unwrap();

        let (conf, ctx): (f64, String) = db
            .conn()
            .query_row(
                "SELECT confidence, context FROM patterns WHERE pattern_id='legacy1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert!(
            (conf - 0.70).abs() < 1e-9,
            "re-scored to the measurement, got {conf}"
        );
        let v: serde_json::Value = serde_json::from_str(&ctx).unwrap();
        assert_eq!(v.get("mentions").and_then(|x| x.as_u64()), Some(120));
        assert_eq!(v.get("rescore_count").and_then(|x| x.as_u64()), Some(1));
    }
}

#[cfg(test)]
mod rescore_regression_tests {
    use super::*;
    use crate::engine::YantrikDB;

    const EMB: [f32; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    fn event(db: &YantrikDB, i: usize, base: f64) {
        let rid = db
            .record(
                &format!("cluster event {i}"),
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &EMB,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        db.conn()
            .execute(
                "UPDATE memories SET created_at = ?1 WHERE rid = ?2",
                params![base + (i as f64) * 60.0, rid],
            )
            .unwrap();
    }

    fn state(db: &YantrikDB) -> (i64, Option<u64>, Option<u64>) {
        let (occ, ctx): (i64, String) = db
            .conn()
            .query_row(
                "SELECT occurrence_count, context FROM patterns \
                 WHERE pattern_type = 'temporal_cluster'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        let ctx: serde_json::Value = serde_json::from_str(&ctx).unwrap();
        let n = |k: &str| ctx.get(k).and_then(|v| v.as_u64());
        (occ, n("mentions"), n("rescore_count"))
    }

    /// Review round of #343: the legacy branch fires on `prev_mentions.is_none()`
    /// alone. A miner that never reports `mentions` therefore re-scores on
    /// **every** rediscovery — `occurrence_count` frozen, `rescore_count`
    /// climbing, `last_confirmed` advancing without new evidence.
    /// `temporal_cluster`, `topic_cluster` and `cross_domain` were that shape;
    /// they now report their true count, so a grown bucket confirms and the
    /// re-score stays a one-time migration.
    #[test]
    fn a_grown_temporal_cluster_confirms_instead_of_rescoring() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let base = 1_795_651_200.0_f64; // 2026-11-26, inside the mining window
        for i in 0..9 {
            event(&db, i, base);
        }

        let config = PatternConfig::default();
        let first = mine_temporal_clusters(&db, &config).unwrap();
        assert_eq!(first.len(), 1, "fixture must produce exactly one bucket");
        upsert_pattern(&db, &first[0], 1000.0).unwrap();
        let (occ1, mentions1, rescore1) = state(&db);
        assert_eq!(occ1, 1, "a new pattern is not a confirmation");
        assert_eq!(mentions1, Some(9), "the bucket size is the true count");
        assert_eq!(rescore1, None, "nothing legacy here, so no re-score");

        // One more event in the same hour-of-week bucket: the same row is
        // matched (the dedup key is the hour), and the count grows.
        event(&db, 9, base);
        let second = mine_temporal_clusters(&db, &config).unwrap();
        assert_eq!(
            second[0].dedup_key, first[0].dedup_key,
            "fixture check: the added event must stay in the same bucket"
        );
        upsert_pattern(&db, &second[0], 2000.0).unwrap();

        let (occ2, mentions2, rescore2) = state(&db);
        assert_eq!(occ2, 2, "a grown cluster is a confirmation");
        assert_eq!(mentions2, Some(10));
        assert_eq!(
            rescore2, rescore1,
            "the re-score is a one-time migration, not a per-run counter"
        );
    }
}

#[cfg(test)]
mod entity_stopword_tests {
    //! #324 defect 1: generic tokens (`JSON`, `API`) never carry a bridge or
    //! hub pattern, while staying entities; the store list extends and exempts.
    use super::*;
    use crate::engine::YantrikDB;

    fn rec(db: &YantrikDB, text: &str, domain: &str, seed: f32) -> String {
        db.record(
            text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &[seed, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "default",
            0.8,
            domain,
            "user",
            None,
        )
        .unwrap()
    }

    fn attach(db: &YantrikDB, rid: &str, entity: &str) {
        db.conn()
            .execute(
                "INSERT OR IGNORE INTO memory_entities (memory_rid, entity_name, entity_name_norm) \
                 VALUES (?1, ?2, ?3)",
                params![rid, entity, entity.to_lowercase()],
            )
            .unwrap();
    }

    /// `per_domain` mentions of `entity` in each of three domains.
    fn spread(db: &YantrikDB, entity: &str, per_domain: usize) {
        for domain in ["alpha", "beta", "gamma"] {
            for k in 0..per_domain {
                let rid = rec(
                    db,
                    &format!("{entity} in {domain} {k}"),
                    domain,
                    k as f32 + 1.0,
                );
                attach(db, &rid, entity);
            }
        }
    }

    fn hub(db: &YantrikDB, entity: &str, degree: usize) {
        for i in 0..degree {
            db.relate(entity, &format!("{entity}_target_{i}"), "rel", 1.0)
                .unwrap();
        }
    }

    fn bridge_config(max: usize) -> PatternConfig {
        PatternConfig {
            entity_bridge_min_mentions_per_domain: 2,
            entity_bridge_min_domains: 2,
            entity_bridge_min_confidence: 0.0,
            entity_bridge_max: max,
            ..Default::default()
        }
    }

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// `(pattern_id, status, retired_reason)` for the one row under `key`.
    fn row(db: &YantrikDB, key: &str) -> Vec<(String, String, Option<String>)> {
        let conn = db.conn();
        let mut stmt = conn
            .prepare(
                "SELECT pattern_id, status, json_extract(context, '$.retired_reason') \
                 FROM patterns WHERE json_extract(context, '$.dedup_key') = ?1",
            )
            .unwrap();
        stmt.query_map(params![key], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    }

    #[test]
    fn a_generic_token_gets_no_bridge_but_stays_an_entity() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        spread(&db, "JSON", 3);
        spread(&db, "Alice", 3);
        db.relate("JSON", "Schema", "describes", 1.0).unwrap();

        let bridges = mine_entity_bridges(&db, &bridge_config(25)).unwrap();
        let names: Vec<&str> = bridges.iter().map(|b| b.entity_names[0].as_str()).collect();
        assert!(
            names.contains(&"Alice"),
            "a real bridge is mined: {names:?}"
        );
        assert!(!names.contains(&"JSON"), "no bridge on JSON: {names:?}");

        // Only the pattern is refused: the entity, its links and its edge stay.
        let links: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM memory_entities WHERE entity_name = 'JSON'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(links, 9);
        let edges: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM edges WHERE src = 'JSON' AND tombstoned = 0",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(edges, 1);
    }

    #[test]
    fn refused_tokens_never_take_a_bridge_slot() {
        // Junk with the strongest support would win both slots if the refusal
        // ran after selection.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for junk in ["JSON", "API", "URL"] {
            spread(&db, junk, 5);
        }
        spread(&db, "Alice", 2);
        spread(&db, "Bob", 2);

        // `entity_bridge_max = 3` leaves two new-pattern slots, fewer than the
        // three junk candidates that outscore the real ones.
        let bridges = mine_entity_bridges(&db, &bridge_config(3)).unwrap();
        let mut names: Vec<&str> = bridges.iter().map(|b| b.entity_names[0].as_str()).collect();
        names.sort();
        assert_eq!(names, vec!["Alice", "Bob"]);
    }

    #[test]
    fn refused_hubs_do_not_use_up_the_ten_hub_slots() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for junk in ["JSON", "API", "URL"] {
            hub(&db, junk, 8);
        }
        for i in 0..10 {
            hub(&db, &format!("Person{i}"), 6);
        }
        let hubs = mine_entity_hubs(&db, &PatternConfig::default()).unwrap();
        let names: Vec<&str> = hubs.iter().map(|h| h.entity_names[0].as_str()).collect();
        assert_eq!(hubs.len(), 10, "ten real hubs: {names:?}");
        assert!(names.iter().all(|n| n.starts_with("Person")), "{names:?}");
    }

    #[test]
    fn matching_is_whole_name_and_case_insensitive() {
        let stop = effective_stopwords(&[], &[]);
        for refused in ["url", "Url", "URL", " URL ", "json", "Json"] {
            assert_eq!(
                pattern_entity_refusal(refused, &stop),
                Some("stopword"),
                "{refused:?}"
            );
        }
        for kept in ["URLSession", "JSON Schema", "REST API", "APIs", "Alice"] {
            assert_eq!(pattern_entity_refusal(kept, &stop), None, "{kept:?}");
        }
        // The other two legs, in their order.
        assert_eq!(
            pattern_entity_refusal("7c9e6679-7425-40de-944b-e07fc1f90ae7", &stop),
            Some("record_id")
        );
        assert_eq!(
            pattern_entity_refusal("PROCEDURE", &stop),
            Some("inadmissible")
        );
        assert_eq!(pattern_entity_refusal("2026", &stop), Some("inadmissible"));
    }

    #[test]
    fn add_extends_the_default_and_keep_exempts_from_it() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        hub(&db, "JSON", 6);
        hub(&db, "Python", 6);
        db.set_pattern_entity_stopwords(&strings(&["Python"]), &strings(&["JSON"]))
            .unwrap();

        let hubs = mine_entity_hubs(&db, &PatternConfig::default()).unwrap();
        let names: Vec<&str> = hubs.iter().map(|h| h.entity_names[0].as_str()).collect();
        assert_eq!(
            names,
            vec!["JSON"],
            "keep restores JSON, add refuses Python"
        );

        let s = db.pattern_entity_stopwords().unwrap();
        assert_eq!(s.add, strings(&["python"]));
        assert_eq!(s.keep, strings(&["json"]));
        assert!(s.effective.contains(&"python".to_string()));
        assert!(!s.effective.contains(&"json".to_string()));
        assert!(s.effective.contains(&"api".to_string()));
        assert_eq!(s.builtin.len(), BUILTIN_PATTERN_ENTITY_STOPWORDS.len());
    }

    #[test]
    fn mining_retires_a_refused_pattern_and_restores_the_same_row() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        hub(&db, "Python", 6);
        hub(&db, "Alice", 6);
        let config = PatternConfig::default();
        mine_patterns(&db, &config).unwrap();
        let before = row(&db, "entity_hub:Python");
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].1, "active");

        // Refuse it: the next run retires the row in place.
        db.set_pattern_entity_stopwords(&strings(&["python"]), &[])
            .unwrap();
        let run = mine_patterns(&db, &config).unwrap();
        let retired = row(&db, "entity_hub:Python");
        assert_eq!(retired.len(), 1, "nothing is deleted or duplicated");
        assert_eq!(retired[0].0, before[0].0);
        assert_eq!(retired[0].1, "stale");
        assert_eq!(retired[0].2.as_deref(), Some("stopword"));
        assert!(run.stale_patterns >= 1, "retirement is counted as stale");
        assert_eq!(
            row(&db, "entity_hub:Alice")[0].1,
            "active",
            "others untouched"
        );

        // Idempotent: a second run retires nothing more.
        let again = retire_refused_entity_patterns(&db, now()).unwrap();
        assert_eq!(again, 0);

        // Lift it: the same row comes back, without the retirement note.
        db.set_pattern_entity_stopwords(&[], &[]).unwrap();
        mine_patterns(&db, &config).unwrap();
        let back = row(&db, "entity_hub:Python");
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].0, before[0].0, "same id, same history");
        assert_eq!(back[0].1, "active");
        assert_eq!(back[0].2, None, "the retirement reason is gone");
    }

    #[test]
    fn a_refused_row_from_elsewhere_is_retired_too() {
        // A pattern written by an older engine or replicated in from a peer
        // is active whatever the local list says; the next run retires it.
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for (id, entity, kind) in [
            ("p-json", "JSON", "entity_bridge"),
            ("p-proc", "PROCEDURE", "entity_hub"),
            ("p-alice", "Alice", "entity_bridge"),
        ] {
            db.conn()
                .execute(
                    "INSERT INTO patterns (pattern_id, pattern_type, status, confidence, \
                     description, evidence_rids, entity_names, context, first_seen, \
                     last_confirmed, occurrence_count, hlc, origin_actor) \
                     VALUES (?1, ?2, 'active', 0.5, 'seeded', '[]', json_array(?3), \
                             json_object('dedup_key', ?2 || ':' || ?3, 'last_seen', ?4), \
                             ?4, ?4, 1, x'00', 'peer')",
                    params![id, kind, entity, now()],
                )
                .unwrap();
        }
        mine_patterns(&db, &PatternConfig::default()).unwrap();
        assert_eq!(
            row(&db, "entity_bridge:JSON")[0].2.as_deref(),
            Some("stopword")
        );
        assert_eq!(
            row(&db, "entity_hub:PROCEDURE")[0].2.as_deref(),
            Some("inadmissible")
        );
        assert_eq!(row(&db, "entity_bridge:Alice")[0].1, "active");
    }

    #[test]
    fn a_bad_list_is_refused_and_the_stored_one_kept() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        db.set_pattern_entity_stopwords(&strings(&["skill"]), &strings(&["pdf"]))
            .unwrap();
        let good = db.pattern_entity_stopwords().unwrap();

        let too_long = "x".repeat(STOPWORD_MAX_CHARS + 1);
        let too_many: Vec<String> = (0..=STOPWORD_MAX_ENTRIES)
            .map(|i| format!("t{i}"))
            .collect();
        let bad: Vec<(Vec<String>, Vec<String>)> = vec![
            (strings(&["  "]), vec![]),
            (strings(&["2026"]), vec![]),
            (vec![too_long], vec![]),
            (too_many, vec![]),
            (strings(&["json"]), strings(&["JSON"])),
        ];
        for (add, keep) in bad {
            let err = db.set_pattern_entity_stopwords(&add, &keep).unwrap_err();
            assert!(
                matches!(err, crate::error::YantrikDbError::InvalidInput(_)),
                "{err:?}"
            );
            assert_eq!(db.pattern_entity_stopwords().unwrap(), good);
        }

        // Normalised and deduplicated; setting the same lists again is a no-op.
        db.set_pattern_entity_stopwords(&strings(&[" Skill ", "SKILL", "my  Tool"]), &[])
            .unwrap();
        let s = db.pattern_entity_stopwords().unwrap();
        assert_eq!(s.add, strings(&["my tool", "skill"]));
        db.set_pattern_entity_stopwords(&s.add, &s.keep).unwrap();
        assert_eq!(db.pattern_entity_stopwords().unwrap(), s);
    }

    #[test]
    fn a_malformed_stored_list_is_an_error_not_the_default() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        db.conn()
            .execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, 'not json')",
                params![PATTERN_ENTITY_STOPWORDS_META],
            )
            .unwrap();
        assert!(db.pattern_entity_stopwords().is_err());
        assert!(mine_patterns(&db, &PatternConfig::default()).is_err());
    }

    #[test]
    fn the_store_list_persists_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stop.db");
        let path = path.to_str().unwrap();
        {
            let db = YantrikDB::new(path, 8).unwrap();
            db.set_pattern_entity_stopwords(&strings(&["skill"]), &strings(&["url"]))
                .unwrap();
        }
        let db = YantrikDB::new(path, 8).unwrap();
        let s = db.pattern_entity_stopwords().unwrap();
        assert_eq!(s.add, strings(&["skill"]));
        assert_eq!(s.keep, strings(&["url"]));
    }

    #[test]
    fn the_builtin_list_meets_its_own_bar() {
        let list = BUILTIN_PATTERN_ENTITY_STOPWORDS;
        let mut sorted = list.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted, list.to_vec(), "sorted and unique");
        assert!(list.len() <= 48, "growing past 48 is a decision for review");
        for t in list {
            assert_eq!(*t, normalize_stopword(t), "{t} is stored normalised");
            assert!(!t.contains(' '), "{t} is a single token");
            // Some casing must get past admission, or the list entry could
            // never be the reason a name is refused.
            let first_upper = format!("{}{}", t[..1].to_uppercase(), &t[1..]);
            assert!(
                [t.to_string(), first_upper, t.to_uppercase()]
                    .iter()
                    .any(|form| crate::graph::admit_entity(form)),
                "{t}: admission refuses every casing, so it does not belong here"
            );
        }
        // Real names that must never be refused by the default.
        let stop = effective_stopwords(&[], &[]);
        for name in [
            "NASA",
            "CUDA",
            "GLM",
            "SM120",
            "ACE2",
            "KV",
            "V4",
            "MLA",
            "RBD",
            "TTFT",
            "PDF",
            "Python",
            "Redis",
            "Claude",
            "YantrikDB",
            "Ubuntu",
        ] {
            assert_eq!(pattern_entity_refusal(name, &stop), None, "{name}");
        }
    }
}
