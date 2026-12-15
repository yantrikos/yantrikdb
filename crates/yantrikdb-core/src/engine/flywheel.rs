//! Engine-level autonomous learning flywheel API.
//!
//! Wires the flywheel module into `YantrikDB` for persistence
//! and integration with the event observer and cognitive graph.

use crate::error::Result;
use crate::flywheel::{
    form_beliefs, AutonomousBelief, BeliefCategory, BeliefStore, FlywheelConfig, FormationResult,
};

use super::{now, YantrikDB};

/// Meta key for persisted belief store.
const BELIEF_STORE_META_KEY: &str = "autonomous_belief_store";
/// Meta key for persisted flywheel config.
const FLYWHEEL_CONFIG_META_KEY: &str = "flywheel_config";

impl YantrikDB {
    // ── Persistence ──

    /// Load the autonomous belief store from the database.
    pub fn load_belief_store(&self) -> Result<BeliefStore> {
        // Scope the conn guard to the get_meta call so it drops before
        // the match body runs. Without this, arms that call self.*
        // methods (which re-acquire conn) will self-deadlock.
        let meta = Self::get_meta(&self.conn(), BELIEF_STORE_META_KEY)?;
        match meta {
            Some(json) => serde_json::from_str(&json).map_err(|e| {
                crate::error::YantrikDbError::Database(rusqlite::Error::ToSqlConversionFailure(
                    Box::new(e),
                ))
            }),
            None => Ok(BeliefStore::new()),
        }
    }

    /// Persist the autonomous belief store.
    pub fn save_belief_store(&self, store: &BeliefStore) -> Result<()> {
        let json = serde_json::to_string(store).map_err(|e| {
            crate::error::YantrikDbError::Database(rusqlite::Error::ToSqlConversionFailure(
                Box::new(e),
            ))
        })?;
        self.conn().execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            rusqlite::params![BELIEF_STORE_META_KEY, json],
        )?;
        Ok(())
    }

    /// Load the flywheel configuration.
    pub fn load_flywheel_config(&self) -> Result<FlywheelConfig> {
        // Scope the conn guard to the get_meta call so it drops before
        // the match body runs. Without this, arms that call self.*
        // methods (which re-acquire conn) will self-deadlock.
        let meta = Self::get_meta(&self.conn(), FLYWHEEL_CONFIG_META_KEY)?;
        match meta {
            Some(json) => serde_json::from_str(&json).map_err(|e| {
                crate::error::YantrikDbError::Database(rusqlite::Error::ToSqlConversionFailure(
                    Box::new(e),
                ))
            }),
            None => Ok(FlywheelConfig::default()),
        }
    }

    /// Persist the flywheel configuration.
    pub fn save_flywheel_config(&self, config: &FlywheelConfig) -> Result<()> {
        let json = serde_json::to_string(config).map_err(|e| {
            crate::error::YantrikDbError::Database(rusqlite::Error::ToSqlConversionFailure(
                Box::new(e),
            ))
        })?;
        self.conn().execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            rusqlite::params![FLYWHEEL_CONFIG_META_KEY, json],
        )?;
        Ok(())
    }

    // ── Main API ──

    /// Run the autonomous belief formation pipeline.
    ///
    /// Loads the event buffer + observer state, runs pattern detection,
    /// updates the belief store, and persists everything.
    pub fn form_autonomous_beliefs(&self) -> Result<FormationResult> {
        let buffer = self.load_event_buffer()?;
        let state = self.load_observer_state()?;
        let mut store = self.load_belief_store()?;
        let config = self.load_flywheel_config()?;
        let ts = now();

        let result = form_beliefs(&buffer, &state, &mut store, &config, ts);

        self.save_belief_store(&store)?;
        Ok(result)
    }

    /// Get all established autonomous beliefs (confidence >= 0.7).
    pub fn get_established_beliefs(&self) -> Result<Vec<AutonomousBelief>> {
        let store = self.load_belief_store()?;
        Ok(store.established().into_iter().cloned().collect())
    }

    /// Established autonomous beliefs **in one namespace** (confidence >= 0.7).
    ///
    /// The store is a single JSON blob, so the namespace is a property of each
    /// belief, not of the key. A reader that ignored it would hand an agent
    /// beliefs formed in another scope — the same defect the lesson reader had
    /// when it selected `domain = 'experience'` across the whole store.
    pub fn get_established_autonomous_beliefs(
        &self,
        namespace: &str,
    ) -> Result<Vec<AutonomousBelief>> {
        // The engine rule at both ends of the reader: blank means `default`,
        // and a whitespace scope is not a scope of its own. Without this a
        // caller that passed "" got an empty list from a store that holds the
        // beliefs under `default`.
        let namespace = super::record::normalize_namespace(namespace);
        let store = self.load_belief_store()?;
        Ok(store
            .established()
            .into_iter()
            .filter(|b| b.namespace == namespace)
            .cloned()
            .collect())
    }

    /// The same reader for every stage, still scoped to one namespace.
    pub fn get_autonomous_beliefs(&self, namespace: &str) -> Result<Vec<AutonomousBelief>> {
        let namespace = super::record::normalize_namespace(namespace);
        let store = self.load_belief_store()?;
        Ok(store
            .iter()
            .filter(|b| b.namespace == namespace)
            .cloned()
            .collect())
    }

    /// Get all belief candidates (still learning).
    pub fn get_belief_candidates(&self) -> Result<Vec<AutonomousBelief>> {
        let store = self.load_belief_store()?;
        Ok(store.candidates().into_iter().cloned().collect())
    }

    /// Get autonomous beliefs by category.
    pub fn get_beliefs_by_category(
        &self,
        category: BeliefCategory,
    ) -> Result<Vec<AutonomousBelief>> {
        let store = self.load_belief_store()?;
        Ok(store.by_category(category).into_iter().cloned().collect())
    }

    /// Get all autonomous beliefs above a minimum confidence.
    pub fn get_beliefs_above(&self, min_confidence: f64) -> Result<Vec<AutonomousBelief>> {
        let store = self.load_belief_store()?;
        Ok(store
            .beliefs_above(min_confidence)
            .into_iter()
            .cloned()
            .collect())
    }

    /// Manually confirm an autonomous belief (e.g., user validates it).
    pub fn confirm_autonomous_belief(&self, dedup_key: &str) -> Result<bool> {
        let mut store = self.load_belief_store()?;
        let ts = now();
        if let Some(belief) = store.find_mut(dedup_key) {
            belief.confirm(ts);
            self.save_belief_store(&store)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Manually contradict an autonomous belief (e.g., user corrects it).
    pub fn contradict_autonomous_belief(&self, dedup_key: &str) -> Result<bool> {
        let mut store = self.load_belief_store()?;
        let ts = now();
        if let Some(belief) = store.find_mut(dedup_key) {
            belief.contradict(ts);
            self.save_belief_store(&store)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Get a count of autonomous beliefs by stage.
    pub fn belief_store_stats(&self) -> Result<(usize, usize, usize)> {
        let store = self.load_belief_store()?;
        let established = store.established().len();
        let candidates = store.candidates().len();
        let total = store.len();
        Ok((total, established, candidates))
    }

    /// Reset the belief store (clear all autonomous beliefs).
    pub fn reset_belief_store(&self) -> Result<()> {
        let store = BeliefStore::new();
        self.save_belief_store(&store)
    }
}

// ── Tests ──

#[cfg(test)]
mod tests {
    use crate::engine::YantrikDB;
    use crate::flywheel::BeliefCategory;
    use crate::observer::{SystemEvent, SystemEventData};

    fn test_db() -> YantrikDB {
        YantrikDB::new(":memory:", 8).unwrap()
    }

    fn ts(offset: f64) -> f64 {
        86400.0 * 100.0 + offset
    }

    #[test]
    fn test_belief_store_persistence_roundtrip() {
        let db = test_db();

        // Seed observer with data to form beliefs
        let events: Vec<SystemEvent> = (0..10)
            .map(|i| {
                SystemEvent::new(
                    ts(i as f64),
                    SystemEventData::AppSequence {
                        from_app: 14,
                        to_app: 20,
                        gap_ms: 3000,
                    },
                )
            })
            .collect();
        db.observe_batch(events).unwrap();

        // Run formation
        let result = db.form_autonomous_beliefs().unwrap();
        assert!(
            !result.new_beliefs.is_empty(),
            "Should form behavioral beliefs from app sequences",
        );

        // Verify persistence
        let (total, _, _) = db.belief_store_stats().unwrap();
        assert!(total > 0);
    }

    /// The engine rule is that blank means `default` (`normalize_namespace`).
    /// The reader compared the raw string, so a host that passed "" got an
    /// empty list from a store whose beliefs live under `default` — a scoped
    /// reader that answers "nothing here" for its own scope.
    #[test]
    fn a_blank_namespace_reads_the_default_scope() {
        let db = test_db();
        let events: Vec<SystemEvent> = (0..10)
            .map(|i| {
                SystemEvent::new(
                    ts(i as f64),
                    SystemEventData::AppSequence {
                        from_app: 14,
                        to_app: 20,
                        gap_ms: 3000,
                    },
                )
            })
            .collect();
        db.observe_batch(events).unwrap();
        db.form_autonomous_beliefs().unwrap();

        let default_hits = db.get_autonomous_beliefs("default").unwrap();
        assert!(!default_hits.is_empty(), "the fixture must form beliefs");
        assert_eq!(
            db.get_autonomous_beliefs("").unwrap().len(),
            default_hits.len()
        );
        assert_eq!(
            db.get_autonomous_beliefs("   ").unwrap().len(),
            default_hits.len(),
            "whitespace is not a namespace of its own"
        );
    }

    #[test]
    fn test_confirm_and_contradict() {
        let db = test_db();

        // Seed and form
        let events: Vec<SystemEvent> = (0..10)
            .map(|i| {
                SystemEvent::new(
                    ts(i as f64),
                    SystemEventData::AppSequence {
                        from_app: 1,
                        to_app: 2,
                        gap_ms: 1000,
                    },
                )
            })
            .collect();
        db.observe_batch(events).unwrap();
        db.form_autonomous_beliefs().unwrap();

        let dedup_key = "behavioral:app_seq:1→2";

        // Confirm
        assert!(db.confirm_autonomous_belief(dedup_key).unwrap());
        let beliefs = db.get_beliefs_above(0.0).unwrap();
        let belief = beliefs.iter().find(|b| b.dedup_key == dedup_key).unwrap();
        let c1 = belief.confidence;

        // Contradict
        assert!(db.contradict_autonomous_belief(dedup_key).unwrap());
        let beliefs = db.get_beliefs_above(0.0).unwrap();
        let belief = beliefs.iter().find(|b| b.dedup_key == dedup_key).unwrap();
        assert!(belief.confidence < c1);
    }

    #[test]
    fn test_beliefs_by_category() {
        let db = test_db();

        // Seed behavioral data
        let events: Vec<SystemEvent> = (0..6)
            .map(|i| {
                SystemEvent::new(
                    ts(i as f64),
                    SystemEventData::AppSequence {
                        from_app: 5,
                        to_app: 10,
                        gap_ms: 2000,
                    },
                )
            })
            .collect();
        db.observe_batch(events).unwrap();
        db.form_autonomous_beliefs().unwrap();

        let behavioral = db
            .get_beliefs_by_category(BeliefCategory::Behavioral)
            .unwrap();
        assert!(!behavioral.is_empty());

        let temporal = db
            .get_beliefs_by_category(BeliefCategory::Temporal)
            .unwrap();
        // May or may not have temporal beliefs depending on histogram —
        // the call not panicking is the assertion.
        let _ = temporal.len();
    }

    #[test]
    fn test_reset_belief_store() {
        let db = test_db();

        let events: Vec<SystemEvent> = (0..5)
            .map(|i| {
                SystemEvent::new(
                    ts(i as f64),
                    SystemEventData::AppSequence {
                        from_app: 3,
                        to_app: 7,
                        gap_ms: 1500,
                    },
                )
            })
            .collect();
        db.observe_batch(events).unwrap();
        db.form_autonomous_beliefs().unwrap();

        db.reset_belief_store().unwrap();
        let (total, _, _) = db.belief_store_stats().unwrap();
        assert_eq!(total, 0);
    }

    #[test]
    fn test_empty_formation() {
        let db = test_db();
        let result = db.form_autonomous_beliefs().unwrap();
        assert!(result.new_beliefs.is_empty());
        assert_eq!(result.confirmed, 0);
    }
}

#[cfg(test)]
mod namespace_reader_tests {
    use super::*;
    use crate::flywheel::{AutonomousBelief, BeliefCategory, BeliefEvidence};

    fn belief(namespace: &str, key: &str, confidence: f64) -> AutonomousBelief {
        let mut b = AutonomousBelief::new(
            format!("belief {key}"),
            BeliefCategory::System,
            key.to_string(),
            BeliefEvidence::System {
                component: key.to_string(),
                success_rate: confidence,
                sample_size: 20,
            },
            1000.0,
        )
        .in_namespace(namespace);
        // Through the setter: assigning `confidence` alone leaves the stage at
        // `Hypothesis`, and a test on such a belief asserts on a state the
        // engine itself would not produce.
        b.set_confidence(confidence);
        b
    }

    /// The reader the flywheel was missing: a belief nothing can read is a row,
    /// not knowledge — and a reader without a namespace hands an agent beliefs
    /// formed in someone else's scope.
    #[test]
    fn established_reader_is_namespace_scoped() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let mut store = db.load_belief_store().unwrap();
        store.upsert(belief("alpha", "p:bridge", 0.83));
        store.upsert(belief("beta", "p:bridge", 0.83));
        store.upsert(belief("alpha", "p:weak", 0.30));
        db.save_belief_store(&store).unwrap();

        let alpha = db.get_established_autonomous_beliefs("alpha").unwrap();
        assert_eq!(alpha.len(), 1, "only the established one: {alpha:?}");
        assert_eq!(alpha[0].namespace, "alpha");
        assert_eq!(alpha[0].dedup_key, "alpha:p:bridge");
        assert_eq!(alpha[0].confirming_observations, 1);

        assert_eq!(
            db.get_established_autonomous_beliefs("beta").unwrap().len(),
            1,
            "the same pattern in another scope is its own belief"
        );
        assert!(db
            .get_established_autonomous_beliefs("gamma")
            .unwrap()
            .is_empty());

        // Every stage, still scoped: the candidate stays out of the
        // established reader but is visible here.
        assert_eq!(db.get_autonomous_beliefs("alpha").unwrap().len(), 2);
    }

    /// A blob written before the field existed must stay readable, and its
    /// beliefs belong to one scope — not to none.
    #[test]
    fn store_without_namespace_loads_into_default() {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let mut store = db.load_belief_store().unwrap();
        store.upsert(belief("default", "p:old", 0.83));
        db.save_belief_store(&store).unwrap();

        // Strip the field from the persisted JSON, the way an older build
        // wrote it.
        fn strip(v: &mut serde_json::Value) {
            match v {
                serde_json::Value::Object(map) => {
                    map.remove("namespace");
                    for (_, child) in map.iter_mut() {
                        strip(child);
                    }
                }
                serde_json::Value::Array(items) => {
                    for child in items {
                        strip(child);
                    }
                }
                _ => {}
            }
        }
        let raw: String = {
            let conn = db.conn();
            let mut raw: String = conn
                .query_row(
                    "SELECT value FROM meta WHERE key = ?1",
                    rusqlite::params![BELIEF_STORE_META_KEY],
                    |r| r.get(0),
                )
                .unwrap();
            let mut v: serde_json::Value = serde_json::from_str(&raw).unwrap();
            strip(&mut v);
            raw = v.to_string();
            raw
        };
        db.conn()
            .execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                rusqlite::params![BELIEF_STORE_META_KEY, raw],
            )
            .unwrap();

        let loaded = db.load_belief_store().unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(
            loaded.iter().all(|b| b.namespace == "default"),
            "a missing namespace defaults, it does not become empty"
        );
        assert_eq!(
            db.get_established_autonomous_beliefs("default")
                .unwrap()
                .len(),
            1
        );
    }

    /// The intake half: events fed in from a host are what the observer's
    /// summary reads. Without it the buffer stays empty and every detector
    /// downstream reads nothing.
    #[test]
    fn observe_batch_moves_the_observer_summary() {
        use crate::observer::{SystemEvent, SystemEventData};

        let db = YantrikDB::new(":memory:", 8).unwrap();
        let events = vec![
            SystemEvent {
                event_id: None,
                timestamp: 10.0,
                data: SystemEventData::AppOpened { app_id: 1 },
            },
            SystemEvent {
                event_id: None,
                timestamp: 11.0,
                data: SystemEventData::AppClosed {
                    app_id: 1,
                    duration_ms: 500,
                },
            },
        ];
        let accepted = db.observe_batch(events).unwrap();
        assert_eq!(accepted, 2, "both events accepted");

        let summary = db.observer_summary().unwrap();
        assert_eq!(summary.total_events, 2);
        assert!(summary.buffer_size <= 2);
    }
}
