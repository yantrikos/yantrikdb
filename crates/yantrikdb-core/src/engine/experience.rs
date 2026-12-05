//! Native experience capture.
//!
//! What was tried, what happened, and where the lesson stops being valid.
//! Stored as an ordinary memory with structured metadata so the **native**
//! readers see it (recall, mining, beliefs) — there is no second store.
//!
//! The archived XR runtime is a *source* for historical records, not a
//! dependency: nothing here reads or writes it.
//!
//! The four epistemic levels are deliberately separate:
//!   frequency (how often) ≠ habit (what follows what) ≠ observed success ≠
//!   justified insight (held across independent contexts, verified, revisable).

use serde::{Deserialize, Serialize};

use super::{now, YantrikDB};
use crate::error::Result;
use crate::error::YantrikDbError;
use crate::flywheel::{form_beliefs_from_experience, ExperienceObservation, FormationResult};

/// One captured experience.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LessonRecord {
    /// What was tried and what happened, in one readable statement.
    pub text: String,
    /// `success` | `failure` | `refuted_hypothesis`
    pub kind: String,
    /// The terms that make this experience applicable. They form the context
    /// key, and two records with the same key in the same situation count as
    /// ONE context.
    #[serde(default)]
    pub context_terms: Vec<String>,
    /// The method or approach itself.
    #[serde(default)]
    pub method: String,
    /// Where the lesson stops holding.
    #[serde(default)]
    pub limits: String,
    /// How the outcome was established (`test_run`, `observation`, …).
    pub verification: String,
    /// Only a verified outcome may become an insight.
    pub verified: bool,
    /// Event time in epoch seconds. `None` stamps now(); `Some` allows a
    /// historical import (and tests) to place the lesson on its real day —
    /// which is what the independence rule counts.
    #[serde(default)]
    pub created_at: Option<f64>,
    /// Optional pre-computed embedding. The Python layer owns its embedder and
    /// the core instance does not necessarily share it, so the caller may pass
    /// the vector here; empty means "embed it with the engine's embedder".
    #[serde(default)]
    pub embedding: Vec<f32>,
}

fn normalise_context(terms: &[String]) -> (Vec<String>, String) {
    let mut v: Vec<String> = terms
        .iter()
        .map(|t| t.trim().to_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    v.sort();
    v.dedup();
    let key = v.join("|");
    (v, key)
}

impl YantrikDB {
    /// Store one lesson (a method that held, failed, or was refuted). Returns the rid of the memory that carries it.
    ///
    /// Validation is deliberately strict about the two fields the belief layer
    /// depends on: an unknown `kind` cannot be interpreted, and a record whose
    /// context is empty cannot be separated from any other record.
    pub fn record_lesson(&self, rec: &LessonRecord, namespace: &str) -> Result<String> {
        let kind = rec.kind.trim().to_lowercase();
        if !matches!(kind.as_str(), "success" | "failure" | "refuted_hypothesis") {
            return Err(YantrikDbError::NotFound(format!(
                "experience kind must be success|failure|refuted_hypothesis, got {kind:?}"
            )));
        }
        let (terms, context_key) = normalise_context(&rec.context_terms);
        if context_key.is_empty() {
            return Err(YantrikDbError::NotFound(
                "experience needs at least one context term".to_string(),
            ));
        }

        let metadata = serde_json::json!({
            "exp_kind": kind,
            "context_terms": terms,
            "context_key": context_key,
            "method": rec.method,
            "limits": rec.limits,
            "verification": rec.verification,
            "verified": rec.verified,
        });

        let embedding = if rec.embedding.is_empty() {
            self.embed(&rec.text)?
        } else {
            rec.embedding.clone()
        };
        self.record_with_idempotency(
            &rec.text,
            "semantic",
            0.75,
            0.0,
            86400.0 * 365.0,
            &metadata,
            &embedding,
            namespace,
            0.85,
            "experience",
            "experience",
            None,
            None,
            rec.created_at,
        )
    }

    /// Turn captured experiences into beliefs (independent contexts only).
    pub fn form_beliefs_from_lessons(&self) -> Result<FormationResult> {
        let mut store = self.load_belief_store()?;
        let config = self.load_flywheel_config()?;
        let ts = now();

        let observations: Vec<ExperienceObservation> = {
            let conn = self.conn();
            let mut stmt = conn.prepare(
                "SELECT rid, text, created_at, metadata FROM memories \
                 WHERE domain = 'experience' AND consolidation_status = 'active'",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, f64>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?;
            let mut out = Vec::new();
            for row in rows.flatten() {
                let (rid, text, created_at, meta_str) = row;
                let Ok(meta) = serde_json::from_str::<serde_json::Value>(&meta_str) else {
                    continue;
                };
                let Some(kind) = meta.get("exp_kind").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(context_key) = meta.get("context_key").and_then(|v| v.as_str()) else {
                    continue;
                };
                let verified = meta
                    .get("verified")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let origin = meta
                    .get("verification")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                out.push(ExperienceObservation {
                    rid,
                    kind: kind.to_string(),
                    context_key: context_key.to_string(),
                    origin,
                    day: (created_at / 86_400.0) as i64,
                    verified,
                    description: text.chars().take(90).collect(),
                });
            }
            out
        };

        let result = form_beliefs_from_experience(&observations, &mut store, &config, ts);
        self.save_belief_store(&store)?;
        Ok(result)
    }
}

#[cfg(test)]
mod lesson_loop_tests {
    use super::*;
    use crate::flywheel::BeliefCategory;

    fn lesson(kind: &str, terms: &[&str], day: i64, verified: bool, text: &str) -> LessonRecord {
        LessonRecord {
            text: text.to_string(),
            kind: kind.to_string(),
            context_terms: terms.iter().map(|s| s.to_string()).collect(),
            method: "write to a file instead of a heredoc".to_string(),
            limits: "only the tool binding, not the data".to_string(),
            verification: "test_run".to_string(),
            verified,
            created_at: Some(day as f64 * 86_400.0 + 3_600.0),
            embedding: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Experience → evidence → belief → confirmation → revision, in one store.
    #[test]
    fn experience_becomes_a_belief_and_is_revised() {
        let db = YantrikDB::new(":memory:", 8).unwrap();

        // One day, two records: one context, no insight.
        db.record_lesson(
            &lesson(
                "failure",
                &["fts5", "umlaut"],
                100,
                true,
                "FTS5 misses umlauts",
            ),
            "default",
        )
        .unwrap();
        db.record_lesson(
            &lesson("failure", &["fts5", "umlaut"], 100, true, "same again"),
            "default",
        )
        .unwrap();
        let r = db.form_beliefs_from_lessons().unwrap();
        assert!(
            r.new_beliefs.is_empty(),
            "two records from one day are one context"
        );

        // A second independent day: the lesson held across contexts.
        db.record_lesson(
            &lesson(
                "failure",
                &["fts5", "umlaut"],
                101,
                true,
                "another day, same result",
            ),
            "default",
        )
        .unwrap();
        let r = db.form_beliefs_from_lessons().unwrap();
        assert_eq!(r.new_beliefs.len(), 1);
        let belief = &r.new_beliefs[0];
        assert_eq!(belief.category, BeliefCategory::Experience);
        assert!(belief.is_actionable());
        let when = belief
            .applies_when
            .as_deref()
            .expect("a situation is named");
        assert!(when.contains("fts5") && when.contains("umlaut"), "{when}");
        let created = belief.confidence;

        // Replay over unchanged evidence: nothing moves.
        let r = db.form_beliefs_from_lessons().unwrap();
        assert_eq!(
            (r.new_beliefs.len(), r.confirmed, r.contradicted),
            (0, 0, 0)
        );

        // A third day confirms.
        db.record_lesson(
            &lesson(
                "failure",
                &["fts5", "umlaut"],
                102,
                true,
                "third day, same result",
            ),
            "default",
        )
        .unwrap();
        let r = db.form_beliefs_from_lessons().unwrap();
        assert_eq!(r.confirmed, 1);
        assert!(r.new_beliefs.is_empty());
        let after_confirm = db
            .get_beliefs_above(0.0)
            .unwrap()
            .into_iter()
            .find(|b| b.dedup_key.starts_with("experience:"))
            .unwrap()
            .confidence;
        assert!(after_confirm > created);

        // Revision: losing the third day's record removes one independent
        // context, which is exactly the currency the belief is built on.
        // Direct lookup: recall needs an embedder, and this test is about the
        // belief rule, not about retrieval.
        let rid: String = db
            .conn()
            .query_row(
                "SELECT rid FROM memories WHERE domain = 'experience' \
                 AND text LIKE '%third day%' LIMIT 1",
                [],
                |r| r.get(0),
            )
            .expect("the third record is findable");
        let before_loss = db
            .get_beliefs_above(0.0)
            .unwrap()
            .into_iter()
            .find(|b| b.dedup_key.starts_with("experience:"))
            .unwrap()
            .confidence;
        assert!(
            db.forget(&rid).unwrap(),
            "the supporting record must actually be forgotten"
        );
        let r = db.form_beliefs_from_lessons().unwrap();
        assert_eq!(
            r.contradicted, 0,
            "losing support is a thinner basis, not a refutation"
        );
        let weakened = db
            .get_beliefs_above(0.0)
            .unwrap()
            .into_iter()
            .find(|b| b.dedup_key.starts_with("experience:"))
            .unwrap();
        assert!(
            weakened.confidence < before_loss,
            "before={before_loss} after={}",
            weakened.confidence
        );
        assert_eq!(weakened.contradicting_observations, 0);

        // Real counter-evidence: the same situation now succeeded.
        db.record_lesson(
            &lesson("success", &["fts5", "umlaut"], 103, true, "later it worked"),
            "default",
        )
        .unwrap();
        let r = db.form_beliefs_from_lessons().unwrap();
        assert_eq!(r.contradicted, 1, "an opposite outcome is counter-evidence");
    }
}
