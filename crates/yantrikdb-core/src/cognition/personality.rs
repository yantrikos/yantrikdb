use rusqlite::params;

use crate::engine::YantrikDB;
use crate::error::Result;
use crate::types::{PersonalityProfile, PersonalityTrait};

/// EMA blending factor — personality shifts gradually.
const EMA_ALPHA: f64 = 0.15;

/// One per-trait reading: score, the evidence count of the rows the trait's
/// own aggregate read, and whether the raw value sits at its ceiling.
#[derive(Debug, Clone, Copy)]
struct TraitReading {
    score: f64,
    evidence_count: i64,
    saturated: bool,
}

fn at_ceiling(raw: f64, ceiling: f64) -> bool {
    raw >= ceiling - 1e-12
}

/// Derive personality traits from memory signals and update the DB via EMA blending.
///
/// `sample_count` remains the number of derivation runs (decision #358 a).
/// `evidence_count` is additive beside it and is the per-trait count of the
/// evidence rows that trait's aggregate actually read; `confidence` is derived
/// from that count, so a repeat call over an unchanged store does not raise
/// confidence. A trait pinned at its formula ceiling reports `saturated`.
pub fn derive_personality(db: &YantrikDB) -> Result<PersonalityProfile> {
    let ts = crate::engine::now();

    let warmth = read_warmth(db)?;
    let depth = read_depth(db)?;
    let energy = read_energy(db)?;
    let attentiveness = read_attentiveness(db)?;

    let raw_traits = [
        ("warmth", warmth),
        ("depth", depth),
        ("energy", energy),
        ("attentiveness", attentiveness),
    ];

    let mut profile_traits = Vec::with_capacity(4);

    let conn = db.conn();
    for (name, reading) in &raw_traits {
        // Read existing trait
        let (old_score, old_count): (f64, i64) = conn.query_row(
            "SELECT score, sample_count FROM personality_traits WHERE trait_name = ?1",
            params![name],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;

        let new_count = old_count + 1;
        // EMA blend: gradually shift toward raw signal
        // First derivation stores the raw value; when the raw signal equals
        // the stored score (unchanged store), do not let floating-point EMA
        // rounding drift the trait on every repeated derivation.
        let blended = if old_count == 0 || (old_score - reading.score).abs() <= 1e-12 {
            reading.score
        } else {
            EMA_ALPHA * reading.score + (1.0 - EMA_ALPHA) * old_score
        };
        let blended = blended.clamp(0.0, 1.0);

        // Decision #358 (c): a trait pinned at its ceiling reports as
        // saturated, not confident; confidence is 0.0 then.
        let confidence = if reading.saturated {
            0.0
        } else {
            (reading.evidence_count as f64 / 20.0).clamp(0.0, 1.0)
        };

        conn.execute(
            "UPDATE personality_traits SET score = ?1, confidence = ?2, sample_count = ?3, updated_at = ?4 \
             WHERE trait_name = ?5",
            params![blended, confidence, new_count, ts, name],
        )?;

        profile_traits.push(PersonalityTrait {
            trait_name: name.to_string(),
            score: blended,
            confidence,
            sample_count: new_count,
            evidence_count: reading.evidence_count,
            saturated: reading.saturated,
            updated_at: ts,
        });
    }

    Ok(PersonalityProfile {
        traits: profile_traits,
        updated_at: ts,
    })
}

/// Read the current personality profile from the DB without rewriting it.
///
/// The additive `evidence_count` / `saturated` fields describe the current
/// store evidence just as a derivation would see it; they are computed, not
/// persisted (no migration, decision #358 a).
pub fn get_personality(db: &YantrikDB) -> Result<PersonalityProfile> {
    let readings = [
        ("warmth", read_warmth(db)?),
        ("depth", read_depth(db)?),
        ("energy", read_energy(db)?),
        ("attentiveness", read_attentiveness(db)?),
    ];
    let conn = db.conn();
    let mut stmt = conn.prepare_cached(
        "SELECT trait_name, score, sample_count, updated_at \
         FROM personality_traits ORDER BY trait_name",
    )?;

    let traits: Vec<PersonalityTrait> = stmt
        .query_map([], |row| {
            let name: String = row.get(0)?;
            let sample_count: i64 = row.get(2)?;
            let reading = readings
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, r)| *r)
                .unwrap_or(TraitReading {
                    score: 0.0,
                    evidence_count: 0,
                    saturated: false,
                });
            // Decision #358: confidence, evidence_count and saturated are one
            // live reading; saturated is only for a derived score (sample_count > 0).
            let saturated = sample_count > 0 && reading.saturated;
            let confidence = if saturated {
                0.0
            } else {
                (reading.evidence_count as f64 / 20.0).clamp(0.0, 1.0)
            };
            Ok(PersonalityTrait {
                trait_name: name,
                score: row.get(1)?,
                confidence,
                sample_count,
                evidence_count: reading.evidence_count,
                saturated,
                updated_at: row.get(3)?,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let updated_at = traits.iter().map(|t| t.updated_at).fold(0.0_f64, f64::max);

    Ok(PersonalityProfile { traits, updated_at })
}

/// Manually set a personality trait score (for testing/override).
pub fn set_personality_trait(db: &YantrikDB, name: &str, score: f64) -> Result<bool> {
    let ts = crate::engine::now();
    let score = score.clamp(0.0, 1.0);
    let changes = db.conn().execute(
        "UPDATE personality_traits SET score = ?1, updated_at = ?2 WHERE trait_name = ?3",
        params![score, ts, name],
    )?;
    Ok(changes > 0)
}

// ── Trait derivation functions ──
//
// Each function reads its own evidence and returns the score plus the count of
// evidence observations it read. Ceilings are the formula's clamp points.

/// Warmth: average valence of recent memories mapped from [-1,1] to [0,1].
fn read_warmth(db: &YantrikDB) -> Result<TraitReading> {
    let (avg, rows): (f64, i64) = db.conn().query_row(
        "SELECT COALESCE(AVG(valence), 0.0), COUNT(*) FROM (
            SELECT valence FROM memories
            WHERE consolidation_status = 'active'
            ORDER BY created_at DESC LIMIT 100
        )",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    let raw = (avg + 1.0) / 2.0;
    Ok(TraitReading {
        score: raw.clamp(0.0, 1.0),
        evidence_count: rows,
        saturated: at_ceiling(raw, 1.0),
    })
}

/// Depth: distinct domain count + entity relationship complexity.
fn read_depth(db: &YantrikDB) -> Result<TraitReading> {
    let (domain_count, window_rows): (i64, i64) = db.conn().query_row(
        "SELECT COUNT(DISTINCT domain), COUNT(*) FROM (
            SELECT domain FROM memories
            WHERE consolidation_status = 'active'
            ORDER BY created_at DESC LIMIT 100
        )",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;

    let entity_count: i64 = db
        .conn()
        .query_row("SELECT COUNT(*) FROM entities", [], |row| row.get(0))?;

    // Map: 1 domain -> 0.2, 5+ -> 0.9
    let domain_score = ((domain_count as f64 - 1.0) / 4.0 * 0.7 + 0.2).clamp(0.1, 0.9);
    // Entity factor: 0-50 entities scales 0.0-0.3 bonus
    let entity_factor = (entity_count as f64 / 50.0 * 0.3).min(0.3);
    let raw = domain_score + entity_factor;
    Ok(TraitReading {
        score: raw.clamp(0.0, 1.0),
        evidence_count: window_rows + entity_count,
        saturated: at_ceiling(raw, 1.0),
    })
}

/// Energy: interaction frequency (memories per day over last 7 days).
fn read_energy(db: &YantrikDB) -> Result<TraitReading> {
    let ts = crate::engine::now();
    let seven_days_ago = ts - 7.0 * 86400.0;

    let count: i64 = db.conn().query_row(
        "SELECT COUNT(*) FROM memories WHERE created_at > ?1 AND consolidation_status = 'active'",
        params![seven_days_ago],
        |row| row.get(0),
    )?;

    let per_day = count as f64 / 7.0;
    // Map: 0 msgs/day -> 0.1, 10+ -> 0.9
    let raw = per_day / 10.0 * 0.8 + 0.1;
    Ok(TraitReading {
        score: raw.clamp(0.1, 0.9),
        evidence_count: count,
        saturated: at_ceiling(raw, 0.9),
    })
}

/// Attentiveness: active pattern count + conflict resolution rate.
fn read_attentiveness(db: &YantrikDB) -> Result<TraitReading> {
    // Count active patterns with confidence > 0.5
    let pattern_count: i64 = db.conn().query_row(
        "SELECT COUNT(*) FROM patterns WHERE status = 'active' AND confidence > 0.5",
        [],
        |row| row.get(0),
    )?;

    // Conflict resolution rate
    let total_conflicts: i64 =
        db.conn()
            .query_row("SELECT COUNT(*) FROM conflicts", [], |row| row.get(0))?;
    let resolved_conflicts: i64 = db.conn().query_row(
        "SELECT COUNT(*) FROM conflicts WHERE status = 'resolved'",
        [],
        |row| row.get(0),
    )?;

    // Map: 0 patterns -> 0.2, 5+ -> 0.9
    let pattern_score = ((pattern_count as f64) / 5.0 * 0.7 + 0.2).clamp(0.2, 0.9);
    let resolution_factor = if total_conflicts > 0 {
        (resolved_conflicts as f64 / total_conflicts as f64) * 0.2
    } else {
        0.0
    };
    let raw = pattern_score + resolution_factor;
    Ok(TraitReading {
        score: raw.clamp(0.0, 1.0),
        evidence_count: pattern_count + total_conflicts,
        saturated: at_ceiling(raw, 1.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::YantrikDB;

    fn db() -> YantrikDB {
        YantrikDB::new(":memory:", 8).unwrap()
    }

    fn trait_map(db: &YantrikDB) -> std::collections::BTreeMap<String, PersonalityTrait> {
        get_personality(db)
            .unwrap()
            .traits
            .into_iter()
            .map(|t| (t.trait_name.clone(), t))
            .collect()
    }

    #[test]
    fn sample_count_is_runs_but_confidence_does_not_inflate_on_unchanged_store() {
        let db = db();
        db.record(
            "Alex lives in Berlin.",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec![0.1f32; 8],
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        let first = derive_personality(&db).unwrap();
        for _ in 0..5 {
            derive_personality(&db).unwrap();
        }
        let after = trait_map(&db);
        for t in &first.traits {
            let a = &after[&t.trait_name];
            assert_eq!(a.sample_count, 6, "sample_count is the run counter");
            assert_eq!(
                a.confidence, t.confidence,
                "confidence must not rise without evidence"
            );
            assert_eq!(a.evidence_count, t.evidence_count);
            assert_eq!(a.score, t.score);
            assert_eq!(a.saturated, t.saturated);
        }
        assert_eq!(first.traits.len(), 4);
    }

    #[test]
    fn evidence_counts_are_per_trait() {
        let db = db();
        let mut rids = Vec::new();
        for i in 0..5 {
            let rid = db
                .record(
                    &format!("Sample{i} lives in Berlin and works on project {i}."),
                    "semantic",
                    0.5,
                    0.0,
                    604800.0,
                    &serde_json::json!({}),
                    &vec![0.1f32; 8],
                    "default",
                    0.8,
                    "general",
                    "user",
                    None,
                )
                .unwrap();
            rids.push(rid);
        }
        // Three records older than the 7-day energy window.
        for rid in &rids[..3] {
            db.conn()
                .execute(
                    "UPDATE memories SET created_at = ?1 WHERE rid = ?2",
                    rusqlite::params![crate::engine::now() - 30.0 * 86400.0, rid],
                )
                .unwrap();
        }
        // 3 entity rows for depth's store component.
        for i in 0..3 {
            db.conn().execute(
                "INSERT OR IGNORE INTO entities (name, entity_type, first_seen, last_seen, mention_count) \
                 VALUES (?1, 'tech', 1.0, 1.0, 1)",
                rusqlite::params![format!("EntityCount{i}")],
            ).unwrap();
        }
        // One conflict for attentiveness (0 patterns + 1 conflict = 1).
        db.conn().execute(
            "INSERT INTO conflicts (conflict_id, conflict_type, priority, status, \
             memory_a, memory_b, detected_at, detected_by, detection_reason, hlc, origin_actor) \
             VALUES ('c-ev', 'identity_fact', 'medium', 'open', ?1, ?2, 1.0, 'test', 'probe', X'00', 'test')",
            rusqlite::params![rids[0], rids[1]],
        ).unwrap();
        let profile = derive_personality(&db).unwrap();
        let m: std::collections::BTreeMap<_, _> = profile
            .traits
            .iter()
            .map(|t| (t.trait_name.as_str(), t))
            .collect();
        // warmth: 5 window rows; energy: 2 recent rows; depth: 5 rows + 3 entities;
        // attentiveness: 0 patterns + 1 conflict.
        assert_eq!(m["warmth"].evidence_count, 5);
        assert_eq!(m["energy"].evidence_count, 2);
        assert_eq!(m["depth"].evidence_count, 8);
        assert_eq!(m["attentiveness"].evidence_count, 1);
    }

    #[test]
    fn never_derived_store_is_not_saturated_and_reports_live_fields() {
        let db = db();
        let before = get_personality(&db).unwrap();
        let depth = before
            .traits
            .iter()
            .find(|t| t.trait_name == "depth")
            .unwrap();
        assert_eq!(depth.score, 0.5);
        assert_eq!(depth.sample_count, 0);
        assert!(
            !depth.saturated,
            "0.5 default must not be reported as saturated"
        );
        assert_eq!(depth.confidence, 0.0);
        // After evidence is written (but before any derivation), confidence and
        // evidence_count still follow the live reading; saturated stays false.
        for i in 0..70 {
            db.record(
                &format!("Default fact {i}"),
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec![0.1f32; 8],
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        }
        for i in 0..55 {
            db.conn().execute(
                "INSERT OR IGNORE INTO entities (name, entity_type, first_seen, last_seen, mention_count) \
                 VALUES (?1, 'tech', 1.0, 1.0, 1)",
                rusqlite::params![format!("NeverDerivedEntity{i}")],
            ).unwrap();
        }
        let never = get_personality(&db).unwrap();
        let depth = never
            .traits
            .iter()
            .find(|t| t.trait_name == "depth")
            .unwrap();
        assert_eq!(depth.sample_count, 0);
        assert!(!depth.saturated);
        // 70 recent records + 55 entity rows = 125 evidence observations.
        assert_eq!(depth.evidence_count, 125);
        assert!((depth.confidence - 1.0).abs() < 1e-9);
        assert!(set_personality_trait(&db, "depth", 0.2).unwrap());
        let after = trait_map(&db);
        assert_eq!(after["depth"].score, 0.2);
        assert!(!after["depth"].saturated);
    }

    #[test]
    fn saturated_depth_and_energy_on_a_large_store() {
        let db = db();
        let domains = ["general", "work", "health", "home", "finance"];
        for i in 0..70 {
            let text = format!("Entity{i} marker fact in domain {}.", i % 5);
            db.record(
                &text,
                "semantic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &vec![0.1f32; 8],
                "default",
                0.8,
                domains[i % 5],
                "user",
                None,
            )
            .unwrap();
        }
        // Direct entity rows give the fixture the store-depth component it needs
        // (store has >= 50 entities).
        for i in 0..55 {
            db.conn()
                .execute(
                    "INSERT OR IGNORE INTO entities (name, entity_type, first_seen, last_seen, mention_count) \
                     VALUES (?1, 'tech', 1.0, 1.0, 1)",
                    rusqlite::params![format!("EntityName{i}")],
                )
                .unwrap();
        }
        let entities: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM entities", [], |r| r.get(0))
            .unwrap();
        assert!(
            entities >= 50,
            "fixture needs >=50 entities, got {entities}"
        );
        let profile = derive_personality(&db).unwrap();
        let m: std::collections::BTreeMap<_, _> = profile
            .traits
            .iter()
            .map(|t| (t.trait_name.as_str(), t))
            .collect();
        assert!(
            m["depth"].saturated,
            "depth at ceiling must be saturated: {:?}",
            m["depth"]
        );
        assert!((m["depth"].score - 1.0).abs() < 1e-9);
        assert_eq!(
            m["depth"].confidence, 0.0,
            "saturated reports not confident"
        );
        assert_eq!(m["depth"].evidence_count, 125);
        assert!(
            m["energy"].saturated,
            "energy at ceiling must be saturated: {:?}",
            m["energy"]
        );
        assert!((m["energy"].score - 0.9).abs() < 1e-9);
        assert_eq!(
            m["energy"].confidence, 0.0,
            "saturated reports not confident"
        );
    }
    #[test]
    fn maintenance_cycle_personality_is_opt_in_and_defaults_off() {
        let db = db();
        db.record(
            "Alex lives in Berlin.",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &vec![0.1f32; 8],
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
        let cfg = crate::MaintenanceCycleConfig {
            run_think: true,
            burn_down_conflicts: false,
            prune_triggers: false,
            recalibrate_importance: false,
            backfill_entities: false,
            auto_relate: false,
            split_oversized: false,
            repair_artifacts: false,
            dry_run: false,
            ..Default::default()
        };
        assert!(
            !cfg.run_personality,
            "maintenance cycle default must be off"
        );
        let report = db.run_maintenance_cycle(&cfg).unwrap();
        assert_eq!(report.personality_updated, Some(false));
        assert_eq!(trait_map(&db)["warmth"].sample_count, 0);

        let mut opt_in = cfg.clone();
        opt_in.run_personality = true;
        let report = db.run_maintenance_cycle(&opt_in).unwrap();
        assert_eq!(report.personality_updated, Some(true));
        assert_eq!(trait_map(&db)["warmth"].sample_count, 1);
    }
}
