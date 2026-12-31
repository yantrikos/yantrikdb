//! Bitemporal recall — `recall_as_of(query, t)`: what did this database
//! believe at time `t`?
//!
//! The engine never silently loses state: `correct()` mutates in place
//! but archives the prior text/metadata/importance/valence in
//! `record_revisions` (with `applied_at`), and supersession is an edge
//! in `record_links` (with `created_at`). Those two ledgers are enough
//! to answer an as-of query WITHOUT a new storage model:
//!
//!   1. a record that did not exist at `t` is excluded
//!      (`memories.created_at > t`);
//!   2. a record superseded at `t` is excluded — but only by edges that
//!      already existed at `t` (`record_links.created_at <= t`); a later
//!      supersession does not rewrite what was believed then;
//!   3. a record corrected after `t` is rolled back to its `t`-state by
//!      walking `record_revisions` for the earliest revision applied
//!      after `t` — its `prior_*` columns ARE the state at `t`.
//!
//! HONEST LIMITS, documented rather than hidden:
//!
//! - **Ranking is present-day.** Similarity is computed against today's
//!   vectors (a corrected record's embedding cannot be un-embedded;
//!   `prior_embedding_hash` lets history explain the drift, not undo
//!   it), and decay/importance components are today's. `recall_as_of`
//!   reconstructs CONTENT and CURRENCY at `t`, not the exact ranking a
//!   query would have produced at `t`.
//! - **Candidate search remains bounded.** A creation-time filter uses
//!   the same vector search limits as other time-window queries.
//! - **Links must still be active and selected.** The creation cutoff
//!   cannot reconstruct a link retracted since the requested time.
//! - **Forgotten records stay forgotten.** A tombstoned record is
//!   physically out of the recall path (cache and index), so an as-of
//!   query cannot resurface something forgotten since `t`. The oplog
//!   holds that history for explicit forensics; recall does not.
//! - **Access stats are untouched.** The pool query runs with
//!   `skip_reinforce` — archaeology must not masquerade as usage.
//!
//! Results keep their present-day `current_status`: a hit can honestly
//! read "this was current at `t`; today it is superseded", which is
//! exactly what an audit wants to see.

use rusqlite::{params, OptionalExtension};

use crate::error::Result;
use crate::types::RecallResult;

use super::recall::SupersessionView;
use super::YantrikDB;

/// Keep the existing ranking depth. Eligibility is decided before selection.
const AS_OF_POOL_FACTOR: usize = 4;
/// Upper bound on the pool a single as-of query may hydrate.
const AS_OF_POOL_CAP: usize = 100;

impl YantrikDB {
    /// Recall against the state of belief at `as_of` (epoch seconds).
    ///
    /// Positive infinity means now. NaN and negative infinity are invalid.
    /// See the module docs for exact semantics and honest limits.
    pub fn recall_as_of(
        &self,
        query_embedding: &[f32],
        top_k: usize,
        as_of: f64,
        namespace: Option<&str>,
        memory_type: Option<&str>,
    ) -> Result<Vec<RecallResult>> {
        let as_of = if as_of == f64::INFINITY {
            super::now()
        } else {
            as_of
        };
        if !as_of.is_finite() {
            return Err(crate::error::YantrikDbError::InvalidInput(
                "recall_as_of requires a finite timestamp or positive infinity".into(),
            ));
        }
        let fetch_k = top_k
            .saturating_mul(AS_OF_POOL_FACTOR)
            .clamp(top_k, AS_OF_POOL_CAP.max(top_k));
        // A later decision or an already replaced one must not occupy a
        // result slot. Apply both cutoffs before diversity selection.
        let search = |widen| {
            self.recall_with_limits(
                query_embedding,
                fetch_k,
                Some((f64::MIN, as_of)),
                memory_type,
                false, // include_consolidated
                // Aligned 2026-08-15: graph expansion measured −0.24 MRR and is
                // off by default on every other surface; this pre-decision
                // hardcode was never revisited (no comment defended it), and
                // as_of passes query_text=None — the weakest seeding mode.
                false, // expand_entities
                None,  // query_text
                true,  // skip_reinforce: archaeology is not usage
                namespace,
                None, // domain
                None, // source
                None, // certainty_min
                None, // order
                SupersessionView::AsOf {
                    cutoff: as_of,
                    widen,
                },
                None,  // event_after (#149)
                None,  // event_before (#149)
                false, // stamp only after the final pass
                None,  // no seen IDs for historical reads
            )
        };
        let (mut pool, limits) = search(false)?;
        if pool.len() < fetch_k && limits.fetch_k < limits.index_len.min(limits.candidate_cap) {
            pool = search(true)?.0;
        }

        // Only roll back records the caller will actually see.
        pool.truncate(top_k);
        self.stamp_recall_results(&mut pool)?;
        for result in pool.iter_mut() {
            self.rollback_result_to(result, as_of)?;
        }

        Ok(pool)
    }

    /// If `result`'s record was corrected after `as_of`, swap in the
    /// state it had at `as_of`. The earliest revision applied AFTER
    /// `as_of` archived exactly the pre-correction state we want.
    fn rollback_result_to(&self, result: &mut RecallResult, as_of: f64) -> Result<()> {
        let conn = self.read_conn();
        let prior = conn
            .query_row(
                "SELECT prior_text, prior_metadata, prior_importance, \
                        prior_valence \
                 FROM record_revisions \
                 WHERE rid = ?1 AND applied_at > ?2 \
                 ORDER BY revision_num ASC LIMIT 1",
                params![result.rid, as_of],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, f64>(2)?,
                        row.get::<_, f64>(3)?,
                    ))
                },
            )
            .optional()?;
        if let Some((text, metadata, importance, valence)) = prior {
            // Revisions are archived in STORED (encrypted-or-plain) form by
            // design (see the correct() revision insert). Every other read
            // path decrypts on hydration; this one assigned the stored form
            // straight into the result — on encrypted DBs the caller got
            // ciphertext text and Null metadata (serde on ciphertext),
            // silently. 2026-08-15 surface audit.
            result.text = self.decrypt_text(&text)?;
            let metadata_plain = self.decrypt_text(&metadata)?;
            result.metadata =
                serde_json::from_str(&metadata_plain).unwrap_or(serde_json::Value::Null);
            result.importance = importance;
            result.valence = valence;
            // #181: recall stamped the bounds from the live row, and
            // correct() re-derives event time — so without this the result
            // pairs yesterday's metadata with today's dates. The revision's
            // own JSON is the only record of the bounds as of `as_of`.
            let (event_time_min, event_time_max) =
                crate::base::datetext::event_time_bounds(&result.metadata);
            result.event_time_min = event_time_min;
            result.event_time_max = event_time_max;
            result
                .why_retrieved
                .push("as_of: rolled back to pre-correction state".to_string());
        }
        Ok(())
    }
}
