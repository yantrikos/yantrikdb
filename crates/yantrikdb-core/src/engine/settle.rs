//! What a lost conflict means for the memories around the loser (#472).
//!
//! A consolidated summary stands for the memories hidden behind it, so a
//! conflict it loses is about one thing it says, not about all of them:
//!
//! - the sources that state the losing claim lose with it;
//! - those the winner was made from too stay behind the winner;
//! - the others come back to recall.
//!
//! And a summary made from the loser repeats it, so it is undone the same way.
//! Texts are kept: nobody asked to erase anything.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use rusqlite::{params, Transaction};
use serde_json::{json, Value};

use super::{now, YantrikDB};
use crate::error::Result;
use crate::types::Conflict;

/// The reason given to a memory that lost a conflict, and to what went with it.
pub(crate) const CONFLICT_LOST: &str = "conflict_lost";

/// A settled conflict, seen from the side that lost.
pub(crate) struct Lost {
    winner: String,
    /// What the winner was made from, at any depth.
    behind_winner: HashSet<String>,
    rel_type: String,
    /// (subject, value) of the losing claims. Empty when the conflict is not
    /// about a claim, or the loser does not state one that is known.
    claims: Vec<(String, String)>,
    /// Settled before this was handled, so the loser is a tombstone already.
    earlier: bool,
}

impl Lost {
    pub(crate) fn is_due(&self, newly_tombstoned: bool, first: bool) -> bool {
        newly_tombstoned || (self.earlier && first)
    }
}

fn holds(text: &[String], phrase: &str) -> bool {
    let phrase = crate::graph::tokenize(phrase);
    !phrase.is_empty() && text.windows(phrase.len()).any(|run| run == &phrase[..])
}

impl YantrikDB {
    /// Take the loser of a conflict out of recall, and settle what it was
    /// made from and what was made from it.
    pub(crate) fn forget_loser(
        &self,
        conflict: &Conflict,
        winner: &str,
        loser: &str,
    ) -> Result<bool> {
        let lost = self.lost(conflict, winner, loser, false)?;
        self.tombstone_loser(loser, &lost)
    }

    fn lost(&self, conflict: &Conflict, winner: &str, loser: &str, earlier: bool) -> Result<Lost> {
        let rel_type = conflict.rel_type.clone().unwrap_or_default();
        let mut claims: Vec<(String, String)> = Vec::new();
        if let (Some(entity), Some(m)) = (&conflict.entity, self.get_untracked(loser)?) {
            let known: Vec<(String, String)> = {
                let conn = self.conn();
                let mut stmt = conn.prepare_cached(
                    "SELECT src, dst FROM claims \
                     WHERE rel_type = ?1 AND namespace = ?2 AND tombstoned = 0 \
                     GROUP BY src, dst \
                     HAVING SUM(COALESCE(source_memory_rid, '') = ?3) = 0",
                )?;
                let rows = stmt.query_map([&rel_type[..], &m.namespace, winner], |r| {
                    Ok((r.get(0)?, r.get(1)?))
                })?;
                rows.collect::<std::result::Result<_, _>>()?
            };
            let says = crate::graph::tokenize(&m.text);
            claims = known
                .into_iter()
                .filter(|(src, dst)| {
                    holds(&says, src)
                        && holds(&says, dst)
                        && (src == entity || self.resolve_alias(src, &m.namespace) == *entity)
                })
                .collect();
        }
        let conn = self.conn();
        let mut stmt = conn.prepare_cached(
            "WITH RECURSIVE behind(rid) AS ( \
                 SELECT source_rid FROM consolidation_members WHERE consolidation_rid = ?1 \
                 UNION SELECT c.source_rid FROM behind b \
                 JOIN consolidation_members c ON c.consolidation_rid = b.rid) \
             SELECT rid FROM behind",
        )?;
        let rows = stmt.query_map([winner], |r| r.get(0))?;
        let behind_winner = rows.collect::<std::result::Result<_, _>>()?;
        Ok(Lost {
            winner: winner.to_string(),
            behind_winner,
            rel_type,
            claims,
            earlier,
        })
    }

    /// `rid` has just been tombstoned because of `lost`. Bring back what need
    /// not go with it, and return what must, with what came back.
    pub(crate) fn settle_around(
        &self,
        tx: &Transaction<'_>,
        rid: &str,
        lost: &Lost,
    ) -> Result<(Vec<String>, Vec<String>)> {
        // An earlier loser has no reason yet, and `bring_back_sources` goes by it.
        tx.execute(
            "UPDATE memories SET tombstone_reason = ?2 \
             WHERE rid = ?1 AND tombstone_reason IS NULL",
            [rid, CONFLICT_LOST],
        )?;
        let hidden: Vec<(String, String)> = {
            let mut stmt = tx.prepare_cached(
                "SELECT rid, text FROM memories \
                 WHERE consolidated_into = ?1 AND consolidation_status = 'consolidated'",
            )?;
            let rows = stmt.query_map([rid], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        let sources: Vec<(String, Vec<String>)> = hidden
            .into_iter()
            .filter(|(source, _)| *source != lost.winner && !lost.behind_winner.contains(source))
            .map(|(source, text)| {
                let text = self.decrypt_text(&text).unwrap_or_default();
                (source, crate::graph::tokenize(&text))
            })
            .collect();
        let mut gone = self.that_state(tx, &sources, lost)?;
        let stay: HashSet<String> = gone
            .iter()
            .chain(&lost.behind_winner)
            .filter(|source| **source != lost.winner)
            .cloned()
            .collect();
        let back = self.bring_back_sources(tx, rid, &stay)?;

        // Upwards: a live summary made from it.
        let said: Vec<Vec<String>> = {
            let text: String = tx
                .prepare_cached("SELECT text FROM memories WHERE rid = ?1")?
                .query_row([rid], |r| r.get(0))?;
            vec![crate::graph::tokenize(
                &self.decrypt_text(&text).unwrap_or_default(),
            )]
        };
        let summaries: Vec<(String, String, bool)> = {
            let mut stmt = tx.prepare_cached(
                "SELECT s.rid, s.text, \
                        EXISTS (SELECT 1 FROM record_revisions r WHERE r.rid = s.rid) \
                 FROM consolidation_members c JOIN memories s ON s.rid = c.consolidation_rid \
                 WHERE c.source_rid = ?1 AND s.rid != ?2 \
                   AND s.consolidation_status != 'tombstoned'",
            )?;
            let rows = stmt.query_map([rid, &lost.winner], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        for (summary, text, corrected) in summaries {
            let text = crate::graph::tokenize(&self.decrypt_text(&text).unwrap_or_default());
            // What someone wrote into it is in none of its sources.
            if !corrected
                || self.repeats(tx, &summary, &text, &said)?
                || lost
                    .claims
                    .iter()
                    .any(|(src, dst)| holds(&text, src) && holds(&text, dst))
            {
                gone.push(summary);
            }
        }
        Ok((gone, back))
    }

    /// Which of these memories state the losing claim. Only one memory can be
    /// recorded as the origin of a claim, and none is when it was stated on
    /// the summary; then the words decide. In doubt, none: a memory that is
    /// wrongly kept can be contradicted again, one wrongly hidden is lost.
    fn that_state(
        &self,
        tx: &Transaction<'_>,
        sources: &[(String, Vec<String>)],
        lost: &Lost,
    ) -> Result<Vec<String>> {
        let mut origins = BTreeSet::new();
        let mut in_words = BTreeSet::new();
        let mut in_names = BTreeSet::new();
        let relation: Vec<&str> = lost.rel_type.split('_').filter(|w| w.len() > 3).collect();
        for (src, dst) in &lost.claims {
            for (rid, text) in sources {
                let origin = tx
                    .prepare_cached(
                        "SELECT 1 FROM claims WHERE source_memory_rid = ?1 AND src = ?2 \
                         AND dst = ?3 AND rel_type = ?4 AND tombstoned = 0",
                    )?
                    .exists(params![rid, src, dst, lost.rel_type])?;
                if origin {
                    origins.insert(rid.clone());
                }
                if holds(text, src) && holds(text, dst) {
                    in_names.insert(rid.clone());
                    if relation.iter().any(|word| holds(text, word)) {
                        in_words.insert(rid.clone());
                    }
                }
            }
        }
        origins.extend(in_words);
        if origins.is_empty() && in_names.len() == 1 {
            origins = in_names;
        }
        Ok(origins.into_iter().collect())
    }

    /// Put the sources a summary hides back into recall as they were, except
    /// `stay`, and log it for other stores. Also those hidden behind a summary
    /// it was made from or shares them with, when that one lost a conflict:
    /// they were left there only because this summary had them too.
    pub(crate) fn bring_back_sources(
        &self,
        tx: &Transaction<'_>,
        summary: &str,
        stay: &HashSet<String>,
    ) -> Result<Vec<String>> {
        let sources: Vec<(String, String, f64, &'static str)> = {
            let mut stmt = tx.prepare_cached(
                "WITH RECURSIVE of(rid) AS ( \
                     SELECT source_rid FROM consolidation_members WHERE consolidation_rid = ?1 \
                     UNION SELECT c.source_rid FROM of \
                     JOIN memories t ON t.rid = of.rid \
                      AND t.consolidation_status = 'tombstoned' AND t.tombstone_reason = ?2 \
                     JOIN consolidation_members c ON c.consolidation_rid = t.rid) \
                 SELECT m.rid, m.consolidated_into, m.importance, c.prior_importance \
                 FROM of JOIN memories m ON m.rid = of.rid \
                 JOIN consolidation_members c \
                   ON c.source_rid = m.rid AND c.consolidation_rid = m.consolidated_into \
                 JOIN memories t ON t.rid = m.consolidated_into \
                 WHERE m.consolidation_status = 'consolidated' \
                   AND (t.rid = ?1 OR (t.consolidation_status = 'tombstoned' \
                                       AND t.tombstone_reason = ?2))",
            )?;
            let rows = stmt.query_map([summary, CONFLICT_LOST], |r| {
                let (rid, into, now, prior): (_, _, f64, Option<f64>) =
                    (r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?);
                Ok(match prior {
                    Some(prior) => (rid, into, prior, "stored"),
                    // Consolidated before the value was kept (v55).
                    None => (rid, into, (now / 0.3).min(1.0), "inferred"),
                })
            })?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        // An op names one summary, and the rids it undoes for that summary.
        let mut by_summary: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        let mut back = Vec::new();
        for (rid, into, importance, basis) in sources {
            if stay.contains(&rid) {
                continue;
            }
            tx.execute(
                "UPDATE memories SET consolidation_status = 'active', \
                     consolidated_into = NULL, importance = ?2, updated_at = ?3 \
                 WHERE rid = ?1",
                params![rid, importance, now()],
            )?;
            by_summary
                .entry(into)
                .or_default()
                .push(json!({"rid": rid, "importance": importance, "basis": basis}));
            back.push(rid);
        }
        for (into, restored) in by_summary {
            self.log_op_in_tx(
                tx,
                "consolidation_restore",
                Some(&into),
                &json!({"summary_rid": into, "restored": restored}),
                None,
                None,
                self.search_state.load().generation as i64,
                None,
            )?;
        }
        Ok(back)
    }

    /// Once, with the upgrade that erases: bring back what is still hidden
    /// behind a summary that lost a conflict before this was handled.
    pub(crate) fn settle_lost_before_upgrade(&self) -> Result<usize> {
        let lost: Vec<(String, String)> = {
            let conn = self.conn();
            let mut stmt = conn.prepare(
                "SELECT DISTINCT x.conflict_id, s.rid FROM conflicts x \
                 JOIN memories s ON s.rid IN (x.memory_a, x.memory_b) \
                 WHERE x.status = 'resolved' AND x.strategy IN ('keep_a', 'keep_b') \
                   AND s.rid IS NOT x.winner_rid AND s.consolidation_status = 'tombstoned' \
                   AND s.erased_at IS NULL \
                   AND EXISTS (SELECT 1 FROM memories m WHERE m.consolidated_into = s.rid \
                               AND m.consolidation_status = 'consolidated')",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        for (conflict_id, loser) in &lost {
            let Some(conflict) = self.get_conflict(conflict_id)? else {
                continue;
            };
            let Some(winner) = conflict.winner_rid.clone() else {
                continue;
            };
            let lost = self.lost(&conflict, &winner, loser, true)?;
            self.tombstone_loser(loser, &lost)?;
        }
        Ok(lost.len())
    }
}
