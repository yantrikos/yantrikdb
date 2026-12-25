//! Forgetting a memory removes its content (#467).
//!
//! `forget()` used to hide the row and leave the text in it, in the search
//! index and in the operation log, from where it also went to every store that
//! synced later. Now the same transaction that tombstones a memory blanks
//! everything the engine can attribute to it. What stays is the skeleton that
//! tombstones and sync need: rids, times, scores, the reason, the op ids.
//!
//! Three rules keep it that way:
//!
//! - **Ops are rewritten, never deleted.** Their ids and order are what sync
//!   positions and "already have it" checks rest on. See [`without_content`].
//! - **It cannot come back.** `apply_ops` strips an op for an erased memory
//!   before storing it, whoever sends it; the materializer checks again after
//!   its work.
//! - **Freed bytes are zeroed.** `secure_delete` and the FTS option of the same
//!   name are on for the life of the store, and the WAL is truncated after an
//!   erase. Stores from before that get one rewrite, see
//!   [`YantrikDB::scrub_erased`].
//!
//! A summary made from a forgotten memory goes too, and its other sources come
//! back to recall: see [`YantrikDB::dissolve_summaries_of`].
//!
//! Kept on purpose, because no rid leads to them: recall query logs
//! (`recall_demand`), the conversation ring, session summaries.

use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};

use super::{now, YantrikDB};
use crate::error::Result;

const META_BACKFILL: &str = "erase_backfill_467";
const META_SCRUB: &str = "erase_scrub_467";
/// Set to `1` to leave the one-time file rewrite of an upgraded store to
/// [`YantrikDB::scrub_erased`].
const DEFER_ENV: &str = "YANTRIKDB_DEFER_ERASE_SCRUB";

/// The op type of an op whose content is gone. Engines that do not know it
/// store it, pass it on and do nothing.
pub(crate) const OP_ERASED: &str = "erased";

/// What the caller has to finish after its transaction commits.
#[derive(Debug, Default)]
pub(crate) struct Erased {
    /// Names no other memory holds; they are still in the graph index.
    names: Vec<String>,
    /// Extraction jobs closed without being run.
    closed_jobs: i64,
    /// What the memory said, to recognise it in a summary. Only between the
    /// erase and the end of its transaction; [`Erased::merge`] drops it.
    texts: Vec<String>,
}

impl Erased {
    pub(crate) fn merge(&mut self, other: Self) {
        self.names.extend(other.names);
        self.closed_jobs += other.closed_jobs;
    }
}

/// An op with the memory's content taken out: its new type and payload, or
/// `None` when it never held any.
///
/// Ops that shape other records keep their type, so consolidation membership,
/// conflict outcomes and trigger steps still replicate. The rest becomes
/// [`OP_ERASED`]: an emptied `record` or `correct` would still be applied, or
/// refused, by an older engine.
pub(crate) fn without_content(op_type: &str, payload: &Value) -> Option<(String, Value)> {
    let edit = |edits: &[(&str, Value)]| {
        let mut new = payload.clone();
        if let Some(fields) = new.as_object_mut() {
            for (key, value) in edits {
                if fields.contains_key(*key) {
                    fields.insert((*key).to_string(), value.clone());
                }
            }
        }
        Some((op_type.to_string(), new))
    };
    match op_type {
        "forget" | "link" | "unlink" | "consolidation_restore" | OP_ERASED => None,
        "consolidate" => edit(&[
            ("text", json!("")),
            ("metadata", json!({})),
            ("summary_preview", json!("")),
        ]),
        "conflict_detect" => edit(&[("detection_reason", json!("")), ("entity", Value::Null)]),
        "conflict_resolve" => edit(&[("new_text", Value::Null), ("resolution_note", Value::Null)]),
        "trigger_fire" => edit(&[
            ("reason", json!("")),
            ("suggested_action", json!("")),
            ("context", json!({})),
        ]),
        "pattern_upsert" => edit(&[
            ("status", json!("stale")),
            ("description", json!("")),
            ("entity_names", json!([])),
            ("context", json!({})),
        ]),
        "trigger_deliver" | "trigger_ack" | "trigger_act" | "trigger_dismiss" => None,
        local if local.starts_with("materialize_") => Some((
            op_type.to_string(),
            json!({"rid": payload["rid"], "erased": true}),
        )),
        _ => Some((
            OP_ERASED.to_string(),
            json!({
                "rid": payload["rid"].as_str().or(payload["source_memory_rid"].as_str()),
                "namespace": payload["namespace"],
                "was": op_type,
            }),
        )),
    }
}

/// The memories whose content an op carries.
fn content_rids<'a>(op_type: &str, payload: &'a Value) -> Vec<&'a str> {
    let one = |key: &str| payload[key].as_str().into_iter().collect::<Vec<_>>();
    let all = |key: &str| {
        let items = payload[key].as_array();
        items.into_iter().flatten().filter_map(Value::as_str)
    };
    match op_type {
        "claim" => one("source_memory_rid"),
        "consolidate" => one("consolidated_rid"),
        "trigger_fire" => all("source_rids").collect(),
        "pattern_upsert" => all("evidence_rids").collect(),
        "conflict_detect" => ["memory_a", "memory_b"]
            .iter()
            .flat_map(|k| one(k))
            .collect(),
        "conflict_resolve" => ["winner_rid", "loser_rid"]
            .iter()
            .flat_map(|k| one(k))
            .collect(),
        _ => one("rid"),
    }
}

fn is_erased(conn: &Connection, rid: &str) -> Result<bool> {
    Ok(conn
        .prepare_cached("SELECT 1 FROM memories WHERE rid = ?1 AND erased_at IS NOT NULL")?
        .exists([rid])?)
}

/// `op` as this store may keep it: without its content if it is about a memory
/// erased here. `None` when it can stay as it is.
pub(crate) fn guard_incoming(
    conn: &Connection,
    op_type: &str,
    payload: &Value,
) -> Result<Option<(String, Value)>> {
    for rid in content_rids(op_type, payload) {
        if is_erased(conn, rid)? {
            return Ok(without_content(op_type, payload));
        }
    }
    Ok(None)
}

fn strings(conn: &Connection, sql: &str, rid: &str) -> Result<Vec<String>> {
    let mut stmt = conn.prepare_cached(sql)?;
    let rows = stmt.query_map([rid], |r| r.get(0))?;
    Ok(rows.collect::<std::result::Result<_, _>>()?)
}

/// Remove every string that `goes` from a JSON value: out of an array, or with
/// its key out of an object. True when something was removed.
fn drop_strings(value: &mut Value, goes: &dyn Fn(&str) -> Result<bool>) -> Result<bool> {
    // The engine's own field names look like this; a name out of a memory does not.
    let is_field = |key: &str| key.chars().all(|c| c.is_ascii_lowercase() || c == '_');
    let mut dropped = false;
    match value {
        Value::Array(items) => {
            for mut item in std::mem::take(items) {
                if item.as_str().map(goes).transpose()?.unwrap_or(false) {
                    dropped = true;
                } else {
                    dropped |= drop_strings(&mut item, goes)?;
                    items.push(item);
                }
            }
        }
        Value::Object(fields) => {
            for (key, mut item) in std::mem::take(fields) {
                if item.as_str().map(goes).transpose()?.unwrap_or(false)
                    || (!is_field(&key) && goes(&key)?)
                {
                    dropped = true;
                } else {
                    dropped |= drop_strings(&mut item, goes)?;
                    fields.insert(key, item);
                }
            }
        }
        _ => {}
    }
    Ok(dropped)
}

impl YantrikDB {
    /// Remove the content of `rid` from every table. The row itself has to be
    /// tombstoned by the caller, in the same transaction. `None` when there is
    /// no such row or it is erased already.
    ///
    /// Call it while `memory_entities` still has the memory's names.
    pub(crate) fn erase_in_tx(
        &self,
        conn: &Connection,
        rid: &str,
        ts: f64,
    ) -> Result<Option<Erased>> {
        let stored: Option<String> = conn
            .query_row(
                "SELECT text FROM memories WHERE rid = ?1 AND erased_at IS NULL",
                [rid],
                |r| r.get(0),
            )
            .optional()?;
        let Some(stored) = stored else {
            return Ok(None);
        };
        // A row that cannot be decrypted still has to go.
        let text = self.decrypt_text(&stored).unwrap_or_default();
        let mut texts = vec![text];
        for prior in strings(
            conn,
            "SELECT prior_text FROM record_revisions WHERE rid = ?1",
            rid,
        )? {
            texts.push(self.decrypt_text(&prior).unwrap_or_default());
        }

        let mut done = Erased::default();
        self.erase_ops(conn, rid, &mut done)?;

        let marker = crate::engine::thread::marker_snapshot(conn)?;
        conn.execute(
            "UPDATE memories SET text = ?2, metadata = ?3, erased_at = ?4, \
                 embedding = NULL, embedding_model = NULL, \
                 embedding_new = NULL, embedding_new_model = NULL, \
                 fact_key = NULL, event_time_min = NULL, event_time_max = NULL, \
                 source_turn = NULL, dismissal_reason = NULL, emotional_state = NULL \
             WHERE rid = ?1",
            params![rid, self.encrypt_text("")?, self.encrypt_text("{}")?, ts],
        )?;
        crate::engine::thread::marker_restore(conn, &marker)?;
        for sql in [
            "DELETE FROM record_revisions WHERE rid = ?1",
            "DELETE FROM memory_chunks WHERE rid = ?1",
            "DELETE FROM recall_feedback WHERE rid = ?1",
            "DELETE FROM state_assertions WHERE source_memory_rid = ?1",
            // The row stays: without it a retry would write the memory again.
            // The digest is a plain hash of the text, enough to test a guess.
            "UPDATE idempotency_claims SET payload_digest = zeroblob(32) WHERE rid = ?1",
            "UPDATE trigger_log SET reason = '', suggested_action = '', context = '{}' \
             WHERE trigger_id IN (SELECT trigger_id FROM trigger_source_rids WHERE rid = ?1)",
            "UPDATE conflicts SET detection_reason = '', resolution_note = NULL, entity = NULL \
             WHERE ?1 IN (memory_a, memory_b, winner_rid)",
        ] {
            conn.execute(sql, [rid])?;
        }
        // Made by `repair_tool_call_artifacts` the first time it is used.
        let repaired: bool = conn
            .prepare_cached("SELECT 1 FROM sqlite_master WHERE name = 'artifact_repair_audit'")?
            .exists([])?;
        if repaired {
            conn.execute("DELETE FROM artifact_repair_audit WHERE rid = ?1", [rid])?;
        }
        self.erase_quoting_patterns(conn, rid, &texts)?;
        self.erase_extracted(conn, rid, &texts, &mut done)?;
        done.texts = texts;
        Ok(Some(done))
    }

    /// Take out of the patterns whatever repeats something of the memory. A
    /// pattern says what many memories have in common, so most say nothing
    /// that was only in this one, and stay as they are, with the rid in their
    /// evidence counted as forgotten.
    /// Mining writes a new description when it finds the pattern again.
    ///
    /// All patterns are looked at: the evidence they list is a sample, and one
    /// may repeat the memory through a summary of it.
    fn erase_quoting_patterns(&self, conn: &Connection, rid: &str, texts: &[String]) -> Result<()> {
        let linked: BTreeSet<String> = strings(
            conn,
            "SELECT pattern_id FROM pattern_evidence WHERE rid = ?1 \
             UNION SELECT pattern_id FROM pattern_entities WHERE entity_name = ?1",
            rid,
        )?
        .into_iter()
        .collect();
        let patterns: Vec<[String; 4]> = {
            let mut stmt = conn.prepare_cached(
                "SELECT pattern_id, description, context, entity_names FROM patterns",
            )?;
            let rows = stmt.query_map([], |r| Ok([r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?]))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        let texts: Vec<Vec<String>> = texts.iter().map(|t| crate::graph::tokenize(t)).collect();
        for [pattern_id, description, context, names] in patterns {
            // On an encrypted store it cannot be told which words only this
            // memory had, so what is linked to it goes whatever it says.
            let linked = self.is_encrypted() && linked.contains(&pattern_id);
            let quotes = |says: &str| {
                let says = crate::graph::tokenize(says);
                Ok((linked && !says.is_empty()) || self.repeats(conn, "", &says, &texts)?)
            };
            if quotes(&description)? {
                conn.execute(
                    "UPDATE patterns SET description = '' WHERE pattern_id = ?1",
                    [&pattern_id],
                )?;
            }
            for (column, stored) in [("context", context), ("entity_names", names)] {
                let mut value: Value = serde_json::from_str(&stored).unwrap_or(Value::Null);
                if !drop_strings(&mut value, &quotes)? {
                    continue;
                }
                conn.execute(
                    &format!("UPDATE patterns SET {column} = ?2 WHERE pattern_id = ?1"),
                    [&pattern_id, &value.to_string()],
                )?;
                conn.execute(
                    "DELETE FROM pattern_entities WHERE pattern_id = ?1 AND entity_name NOT IN \
                         (SELECT value FROM patterns, json_each(entity_names) \
                          WHERE pattern_id = ?1)",
                    [&pattern_id],
                )?;
            }
        }
        Ok(())
    }

    /// Undo the summaries made from `rid`, which was just erased: put their
    /// other sources back into recall and return the summaries, for the caller
    /// to erase, with the sources that came back.
    ///
    /// The sources hold all that a summary was made from, so nothing is lost.
    /// Not so when someone has corrected the summary: then it goes only if it
    /// repeats something of the forgotten memory.
    pub(crate) fn dissolve_summaries_of(
        &self,
        tx: &rusqlite::Transaction<'_>,
        rid: &str,
        erased: &Erased,
    ) -> Result<(Vec<String>, Vec<String>)> {
        let summaries: Vec<(String, String, bool)> = {
            let mut stmt = tx.prepare_cached(
                "SELECT s.rid, s.text, \
                        EXISTS (SELECT 1 FROM record_revisions r WHERE r.rid = s.rid) \
                 FROM consolidation_members c JOIN memories s ON s.rid = c.consolidation_rid \
                 WHERE c.source_rid = ?1 AND s.erased_at IS NULL",
            )?;
            let rows = stmt.query_map([rid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        let said: Vec<Vec<String>> = erased
            .texts
            .iter()
            .map(|text| crate::graph::tokenize(text))
            .collect();
        let (mut gone, mut back) = (Vec::new(), Vec::new());
        for (summary, stored, corrected) in summaries {
            let text = self.decrypt_text(&stored).unwrap_or_default();
            if corrected && !self.repeats(tx, &summary, &crate::graph::tokenize(&text), &said)? {
                continue;
            }
            let sources: Vec<(String, f64, &'static str)> = {
                let mut stmt = tx.prepare_cached(
                    "SELECT m.rid, m.importance, c.prior_importance \
                     FROM consolidation_members c JOIN memories m ON m.rid = c.source_rid \
                     WHERE c.consolidation_rid = ?1 AND m.consolidated_into = ?1 \
                       AND m.consolidation_status = 'consolidated'",
                )?;
                let rows = stmt.query_map([&summary], |r| {
                    let (rid, now, prior): (_, f64, Option<f64>) =
                        (r.get(0)?, r.get(1)?, r.get(2)?);
                    Ok(match prior {
                        Some(prior) => (rid, prior, "stored"),
                        // Consolidated before the value was kept (v55).
                        None => (rid, (now / 0.3).min(1.0), "inferred"),
                    })
                })?;
                rows.collect::<std::result::Result<_, _>>()?
            };
            for (source, importance, _) in &sources {
                tx.execute(
                    "UPDATE memories SET consolidation_status = 'active', \
                         consolidated_into = NULL, importance = ?2, updated_at = ?3 \
                     WHERE rid = ?1",
                    params![source, importance, now()],
                )?;
            }
            if !sources.is_empty() {
                let restored: Vec<Value> = sources
                    .iter()
                    .map(|(rid, importance, basis)| {
                        json!({"rid": rid, "importance": importance, "basis": basis})
                    })
                    .collect();
                self.log_op_in_tx(
                    tx,
                    "consolidation_restore",
                    Some(&summary),
                    &json!({"summary_rid": summary, "restored": restored}),
                    None,
                    None,
                    self.search_state.load().generation as i64,
                    None,
                )?;
            }
            back.extend(sources.into_iter().map(|(rid, _, _)| rid));
            gone.push(summary);
        }
        Ok((gone, back))
    }

    /// Whether `says` has four words in a row from one of `texts`, or a word of
    /// theirs that no memory has any more, not counting `except`. The second
    /// cannot be told on an encrypted store, whose index holds ciphertext.
    fn repeats(
        &self,
        conn: &Connection,
        except: &str,
        says: &[String],
        texts: &[Vec<String>],
    ) -> Result<bool> {
        for text in texts {
            if text.windows(4).any(|run| says.windows(4).any(|s| s == run)) {
                return Ok(true);
            }
            if self.is_encrypted() {
                continue;
            }
            let shared: BTreeSet<&String> = says.iter().filter(|w| text.contains(w)).collect();
            for word in shared {
                let elsewhere = conn
                    .prepare_cached(
                        "SELECT 1 FROM memories_fts f JOIN memories m ON m.rowid = f.rowid \
                         WHERE memories_fts MATCH ?1 AND m.rid != ?2",
                    )?
                    .exists([&format!("\"{word}\"")[..], except])?;
                if !elsewhere {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// What extraction took out of the memory: names, claims, the words it
    /// taught the store. Safe to repeat.
    fn erase_extracted(
        &self,
        conn: &Connection,
        rid: &str,
        texts: &[String],
        done: &mut Erased,
    ) -> Result<()> {
        let mut names: BTreeSet<String> = strings(
            conn,
            "SELECT entity_name FROM memory_entities WHERE memory_rid = ?1 \
             UNION SELECT src FROM claims WHERE source_memory_rid = ?1 \
             UNION SELECT dst FROM claims WHERE source_memory_rid = ?1",
            rid,
        )?
        .into_iter()
        .collect();
        let propositions = strings(
            conn,
            "SELECT DISTINCT proposition_id FROM claims \
             WHERE source_memory_rid = ?1 AND proposition_id IS NOT NULL",
            rid,
        )?;

        // Phrases learned from this memory's stated claims.
        let taught: Vec<(String, String, String, String)> = {
            let mut stmt = conn.prepare_cached(
                "SELECT DISTINCT namespace, rel_type, src, dst FROM claims \
                 WHERE source_memory_rid = ?1",
            )?;
            let rows =
                stmt.query_map([rid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        for (namespace, rel_type, src, dst) in &taught {
            conn.execute(
                "DELETE FROM learned_relation_pattern_support \
                 WHERE namespace = ?1 AND rel_type = ?2 AND src_norm = ?3 AND dst_norm = ?4",
                params![namespace, rel_type, src.to_lowercase(), dst.to_lowercase()],
            )?;
            Self::recount_relation_templates(conn, namespace, rel_type)?;
        }

        conn.execute("DELETE FROM claims WHERE source_memory_rid = ?1", [rid])?;
        for id in &propositions {
            let used: bool = conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM claims WHERE proposition_id = ?1)",
                [id],
                |r| r.get(0),
            )?;
            if !used {
                for sql in [
                    "DELETE FROM mobility_state WHERE proposition_id = ?1",
                    "DELETE FROM contest_state WHERE proposition_id = ?1",
                    "DELETE FROM propositions WHERE proposition_id = ?1",
                ] {
                    conn.execute(sql, [id])?;
                }
            }
        }
        conn.execute("DELETE FROM memory_entities WHERE memory_rid = ?1", [rid])?;
        conn.execute(
            "DELETE FROM extraction_refusals WHERE memory_rid = ?1",
            [rid],
        )?;

        // The links of a corrected memory follow its last text only.
        for text in texts {
            names.extend(crate::graph::extract_heuristic_entities_with(
                text,
                |token| Self::token_case_stats(conn, token),
            ));
        }
        // A name another memory holds, or that a caller stated in a relation
        // of its own, is known without this memory. Co-occurrence is not: the
        // engine derived it from the memories themselves.
        names.retain(|name| !name.is_empty());
        for name in names {
            let known: bool = conn
                .prepare_cached(
                    "SELECT EXISTS (SELECT 1 FROM memory_entities WHERE entity_name = ?1) \
                         OR EXISTS (SELECT 1 FROM claims WHERE (src = ?1 OR dst = ?1) \
                                    AND NOT (rel_type = 'co_occurs_with' \
                                             AND source_memory_rid IS NULL))",
                )?
                .query_row([&name], |r| r.get(0))?;
            if known || self.words_are_elsewhere(conn, &name)? {
                continue;
            }
            for sql in [
                "DELETE FROM claims WHERE src = ?1 OR dst = ?1",
                "DELETE FROM entity_aliases WHERE alias = ?1 OR canonical_name = ?1",
                "DELETE FROM pattern_entities WHERE entity_name = ?1",
                "DELETE FROM entities WHERE name = ?1",
            ] {
                conn.execute(sql, [&name])?;
            }
            done.names.push(name);
        }

        // One row per word the store has seen, how often and in which case.
        // The counts cannot be taken back exactly, so a word goes only when no
        // memory has it any more.
        if !self.is_encrypted() {
            let words: BTreeSet<String> = texts
                .iter()
                .flat_map(|text| crate::graph::token_case_observations(text))
                .map(|(word, _)| word)
                .collect();
            for word in words {
                if !self.words_are_elsewhere(conn, &word)? {
                    conn.prepare_cached("DELETE FROM token_case_stats WHERE token = ?1")?
                        .execute([&word])?;
                }
            }
        }
        Ok(())
    }

    /// Whether another memory still has this word or phrase. Always false on
    /// an encrypted store, whose index holds ciphertext.
    fn words_are_elsewhere(&self, conn: &Connection, words: &str) -> Result<bool> {
        if self.is_encrypted() || !words.chars().any(char::is_alphanumeric) {
            return Ok(false);
        }
        let phrase = format!("\"{}\"", words.replace('"', "\"\""));
        Ok(conn
            .prepare_cached("SELECT 1 FROM memories_fts WHERE memories_fts MATCH ?1")?
            .exists([&phrase])?)
    }

    /// Take the content out of every op that carries it.
    fn erase_ops(&self, conn: &Connection, rid: &str, done: &mut Erased) -> Result<()> {
        let ops: Vec<(String, String, String, bool)> = {
            let mut stmt = conn.prepare_cached(
                "SELECT op_id, op_type, payload, applied = 0 FROM oplog WHERE target_rid IN ( \
                     SELECT ?1 \
                     UNION SELECT trigger_id FROM trigger_source_rids WHERE rid = ?1 \
                     UNION SELECT pattern_id FROM pattern_evidence WHERE rid = ?1 \
                     UNION SELECT pattern_id FROM pattern_entities WHERE entity_name = ?1 \
                     UNION SELECT conflict_id FROM conflicts \
                           WHERE ?1 IN (memory_a, memory_b, winner_rid))",
            )?;
            let rows =
                stmt.query_map([rid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        for (op_id, op_type, stored, waiting) in ops {
            let payload: Value = self
                .decode_oplog_payload(&stored)
                .ok()
                .and_then(|p| serde_json::from_str(&p).ok())
                .unwrap_or_else(|| json!({"rid": rid}));
            let Some((new_type, new_payload)) = without_content(&op_type, &payload) else {
                continue;
            };
            // A write queued during a re-embed is the memory's only copy, but
            // then there is no row and nothing to forget.
            conn.execute(
                "UPDATE oplog SET op_type = ?2, payload = ?3, applied = 1, \
                     embedding = NULL, embedding_hash = NULL WHERE op_id = ?1",
                params![
                    op_id,
                    new_type,
                    self.encode_oplog_payload(&new_payload.to_string())?
                ],
            )?;
            done.closed_jobs += i64::from(waiting);
        }
        Ok(())
    }

    /// The steps of an erase that are not in the database, after its commit.
    pub(crate) fn finish_erase(&self, done: Erased) {
        self.finish_erase_in_memory(done);
        self.truncate_wal();
    }

    /// The same without emptying the WAL file, for a caller with more to
    /// erase. It has to call [`Self::truncate_wal`] when it is done.
    pub(crate) fn finish_erase_in_memory(&self, done: Erased) {
        self.erase_wal_pending.store(true, Ordering::Relaxed);
        if done.closed_jobs > 0 {
            self.pending_op_count
                .fetch_sub(done.closed_jobs, Ordering::Relaxed);
        }
        if !done.names.is_empty() {
            let mut graph = self.graph_index.write();
            for name in &done.names {
                graph.remove_entity(name);
            }
        }
    }

    /// Empty the WAL file, which still holds the pages as they were. Cannot
    /// finish while another connection is reading; then it is left for the
    /// next erase, maintenance cycle or open, and `stats` says so.
    pub(crate) fn truncate_wal(&self) -> bool {
        let conn = self.conn();
        let emptied = conn.is_autocommit()
            && conn
                .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
                    r.get::<_, i64>(0)
                })
                .is_ok_and(|busy| busy == 0);
        self.erase_wal_pending.store(!emptied, Ordering::Relaxed);
        emptied
    }

    /// Extraction runs on its own thread and may have read the text just
    /// before the memory was erased. Undo what it wrote after.
    pub(crate) fn drop_if_erased(&self, rid: &str, text: &str) -> Result<bool> {
        let done = {
            let conn = self.conn();
            if !is_erased(&conn, rid)? {
                return Ok(false);
            }
            let tx = conn.unchecked_transaction()?;
            let mut done = Erased::default();
            self.erase_ops(&tx, rid, &mut done)?;
            self.erase_extracted(&tx, rid, &[text.to_string()], &mut done)?;
            tx.commit()?;
            done
        };
        self.graph_index.write().unlink_memory(rid);
        self.finish_erase(done);
        Ok(true)
    }

    /// Rewrite the file so that nothing deleted or replaced before is left in
    /// its free space.
    ///
    /// A store created by this version never needs it. One from an older
    /// version gets it once, when first opened, unless
    /// `YANTRIKDB_DEFER_ERASE_SCRUB=1`; `stats` shows `erase_scrub_pending`
    /// until then. Takes time in proportion to the file, and as much free disk
    /// space again.
    pub fn scrub_erased(&self) -> Result<()> {
        #[cfg(windows)]
        {
            let mapped: i64 = self
                .conn()
                .query_row("PRAGMA mmap_size", [], |r| r.get(0))
                .optional()?
                .unwrap_or(0);
            if mapped > 0 {
                return Err(crate::error::YantrikDbError::InvalidInput(
                    "scrub_erased: a memory-mapped store file cannot be shrunk on \
                     Windows, so the old bytes would stay; open the store with \
                     memory mapping off"
                        .into(),
                ));
            }
        }
        {
            let conn = self.conn();
            conn.execute_batch(
                "INSERT INTO memories_fts(memories_fts) VALUES('optimize'); VACUUM;",
            )?;
        }
        if !self.truncate_wal() {
            return Err(crate::error::YantrikDbError::SyncError(
                "scrub_erased: another connection is reading the store, so the \
                 old bytes are still in the -wal file; try again"
                    .into(),
            ));
        }
        self.set_erase_marker(META_SCRUB, "done")
    }

    pub(crate) fn erase_scrub_pending(&self) -> Result<bool> {
        Ok(Self::get_meta(&self.conn(), META_SCRUB)?.as_deref() == Some("pending"))
    }

    fn set_erase_marker(&self, key: &str, value: &str) -> Result<()> {
        self.conn().execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            [key, value],
        )?;
        Ok(())
    }

    /// Once, on the first open after the upgrade: erase what was forgotten
    /// before it, then rewrite the file.
    pub(crate) fn erase_forgotten_before_upgrade(&self) -> Result<()> {
        if Self::get_meta(&self.conn(), META_BACKFILL)?.as_deref() == Some("pending") {
            let started = std::time::Instant::now();
            self.file_claim_ops_under_their_memory()?;
            let rids = self.forgotten_with_content()?;
            for batch in rids.chunks(200) {
                self.erase_forgotten(batch)?;
            }
            self.set_erase_marker(META_BACKFILL, "done")?;
            tracing::warn!(
                memories = rids.len(),
                elapsed_ms = started.elapsed().as_millis() as u64,
                "erased the content of memories forgotten before the upgrade (#467)"
            );
        }
        if self.erase_scrub_pending()? && std::env::var(DEFER_ENV).as_deref() != Ok("1") {
            tracing::warn!(
                "rewriting the store file once, so that no forgotten text is left in \
                 its free space (#467); set {DEFER_ENV}=1 to do it later with scrub_erased()"
            );
            let started = std::time::Instant::now();
            self.scrub_erased()?;
            tracing::warn!(
                elapsed_ms = started.elapsed().as_millis() as u64,
                "store file rewritten"
            );
        }
        Ok(())
    }

    /// Claim ops used to be filed under the claim's id, which nothing leads to
    /// once the claim is merged with another one or gone.
    fn file_claim_ops_under_their_memory(&self) -> Result<()> {
        let conn = self.conn();
        let tx = conn.unchecked_transaction()?;
        let ops: Vec<(String, String)> = {
            let mut stmt =
                tx.prepare("SELECT op_id, payload FROM oplog WHERE op_type = 'claim'")?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        for (op_id, stored) in ops {
            let payload: Value = serde_json::from_str(&self.decode_oplog_payload(&stored)?)?;
            if let Some(rid) = payload["source_memory_rid"].as_str() {
                tx.prepare_cached("UPDATE oplog SET target_rid = ?2 WHERE op_id = ?1")?
                    .execute([&op_id[..], rid])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Memories someone asked to forget that still have their content.
    ///
    /// Settling a conflict went through `forget()` too, with nothing in the op
    /// to tell it apart. The memory that lost was not something anyone asked
    /// to have erased, and this cannot be undone, so those are left alone.
    fn forgotten_with_content(&self) -> Result<Vec<String>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT DISTINCT o.target_rid, o.payload FROM oplog o \
             JOIN memories m ON m.rid = o.target_rid \
             WHERE o.op_type = 'forget' AND m.erased_at IS NULL \
               AND m.consolidation_status = 'tombstoned' \
               AND NOT EXISTS (SELECT 1 FROM conflicts c \
                               WHERE c.status = 'resolved' \
                                 AND c.strategy IN ('keep_a', 'keep_b', 'merge') \
                                 AND m.rid IN (c.memory_a, c.memory_b) \
                                 AND m.rid IS NOT c.winner_rid)",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        let mut rids = Vec::new();
        for row in rows {
            let (rid, stored) = row?;
            let payload: Value = serde_json::from_str(&self.decode_oplog_payload(&stored)?)?;
            if asks_to_erase(&payload) {
                rids.push(rid);
            }
        }
        Ok(rids)
    }
}

/// Whether a forget op means erase. Ops from before #467 do not say, and mean
/// it: that is what forgetting is.
pub(crate) fn asks_to_erase(forget: &Value) -> bool {
    forget["erase"].as_bool().unwrap_or(true)
}
